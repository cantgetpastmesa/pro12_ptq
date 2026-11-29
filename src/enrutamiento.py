"""
enrutamiento.py - tasa de cambio de expertos por capa (item E del plan de evaluación).

En un modelo MoE (mezcla de expertos) el enrutador (``mlp.gate``) de cada capa elige, para
cada token, los top-k expertos con mayor logit. Cuantizar los pesos cambia las activaciones
que llegan al enrutador (el enrutador mismo se deja en bf16), así que puede cambiar qué
expertos se eligen. Aquí se mide cuánto.

Procedimiento
  1. Un conjunto FIJO de tokens: las primeras ``n`` ventanas de ``seqlen`` tokens del mismo
     texto de C4 que se usa para la perplejidad (mismo protocolo que quantize_rtn.py).
  2. Ganchos (forward hooks) en cada ``mlp.gate`` que guardan los índices top-k por token.
  3. Se guarda un .npz por configuración; contra el de bf16 se calcula, por capa:
       - ``tasa_cambio``      fracción de tokens cuyo CONJUNTO top-k cambia
       - ``tasa_cambio_top1`` fracción de tokens cuyo experto de mayor logit cambia
       - ``jaccard``          media de |A∩B| / |A∪B| entre los conjuntos
       - ``solape``           media de |A∩B| / k
  Ruido de fondo: la misma referencia bf16 con otro tamaño de lote (los cambios que aparecen
  ahí vienen de la numérica de bf16, no de la cuantización).

Uso desde Python (evaluar.py lo hace en el pase de evaluación):
  rutas = capturar_rutas(model, ventanas)
  guardar_rutas("x.npz", rutas, meta)
  resumen = comparar_rutas(cargar_rutas("ref.npz")[0], rutas)
"""
import json
import re

import numpy as np
import torch

ROUTER = r"(^|\.)mlp\.gate$"   # router de OLMoE y Qwen3-MoE; NO coincide con mlp.gate_proj


def es_moe(model) -> bool:
    """Indica si el modelo tiene enrutadores MoE.

    Args:
        model: Modelo de transformers ya cargado.

    Returns:
        True si algún módulo coincide con ``ROUTER``.
    """
    return any(re.search(ROUTER, n) for n, _ in model.named_modules())


def _top_k(model) -> int:
    """Número de expertos por token (``num_experts_per_tok``) según la configuración."""
    k = getattr(model.config, "num_experts_per_tok", None)
    if not k:
        raise ValueError("el modelo no declara num_experts_per_tok en su configuración")
    return int(k)


@torch.no_grad()
def capturar_rutas(model, ventanas: torch.Tensor, batch_size: int = 2, top_k: int = None) -> dict:
    """Ejecuta el modelo sobre ``ventanas`` y guarda los top-k expertos de cada token y capa.

    Args:
        model: Modelo MoE de transformers 4.x (en cualquier dispositivo o repartido con
            ``device_map``).
        ventanas: Tensor entero ``[n, seqlen]`` con los ids de los tokens.
        batch_size: Ventanas por paso hacia adelante. Afecta la numérica de bf16, así que
            debe ser el mismo en todas las configuraciones que se comparan.
        top_k: Expertos por token; por defecto ``model.config.num_experts_per_tok``.

    Returns:
        ``{nombre_del_enrutador: np.ndarray [n*seqlen, top_k]}`` con los índices de los
        expertos ordenados de mayor a menor logit (uint8 si hay <= 256 expertos).

    Raises:
        ValueError: Si el modelo no tiene enrutadores o el número de tokens capturados no
            coincide con el esperado.
    """
    k = top_k or _top_k(model)
    nombres = [n for n, _ in model.named_modules() if re.search(ROUTER, n)]
    if not nombres:
        raise ValueError("el modelo no tiene enrutadores MoE (mlp.gate)")
    partes = {n: [] for n in nombres}
    ganchos = []
    for n in nombres:
        def gancho(mod, inp, out, n=n):
            """Guarda los índices top-k de los logits del enrutador de esta llamada.

            Args:
                mod: Módulo enrutador.
                inp: Entradas (no se usan).
                out: Logits del enrutador ``[tokens, expertos]``.
                n: Nombre del enrutador (fijado al crear el gancho).
            """
            logits = out[0] if isinstance(out, tuple) else out
            logits = logits.reshape(-1, logits.shape[-1]).float()
            partes[n].append(torch.topk(logits, k, dim=-1).indices.to(torch.int16).cpu())
        ganchos.append(model.get_submodule(n).register_forward_hook(gancho))
    dev = model.get_input_embeddings().weight.device
    try:
        for i in range(0, ventanas.shape[0], batch_size):
            model(input_ids=ventanas[i:i + batch_size].to(dev), use_cache=False)
    finally:
        for g in ganchos:
            g.remove()
    n_exp = None
    salida = {}
    for n in nombres:
        a = torch.cat(partes[n]).numpy()
        if a.shape[0] != ventanas.numel():
            raise ValueError(f"{n}: {a.shape[0]} tokens capturados, se esperaban {ventanas.numel()}")
        n_exp = max(n_exp or 0, int(a.max()) + 1)
        salida[n] = a
    dtype = np.uint8 if n_exp <= 256 else np.uint16
    return {n: a.astype(dtype) for n, a in salida.items()}


def guardar_rutas(path: str, rutas: dict, meta: dict) -> None:
    """Guarda las rutas en un .npz comprimido, con ``meta`` (JSON) en la clave ``__meta__``.

    Args:
        path: Archivo de salida (.npz).
        rutas: Salida de :func:`capturar_rutas`.
        meta: Metadatos serializables (configuración, texto, lote, ...).
    """
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta, default=str)), **rutas)


def cargar_rutas(path: str):
    """Lee un .npz escrito por :func:`guardar_rutas`.

    Args:
        path: Archivo .npz.

    Returns:
        Tupla ``(rutas, meta)``: el diccionario de arreglos por enrutador y los metadatos.
    """
    with np.load(path) as z:
        meta = json.loads(str(z["__meta__"])) if "__meta__" in z else {}
        rutas = {k: z[k] for k in z.files if k != "__meta__"}
    return rutas, meta


def _indice_capa(nombre: str) -> int:
    """Número de capa a partir de un nombre como ``model.layers.12.mlp.gate`` (-1 si no hay)."""
    m = re.search(r"layers\.(\d+)\.", nombre)
    return int(m.group(1)) if m else -1


def comparar_rutas(ref: dict, q: dict) -> dict:
    """Compara, capa por capa, las rutas de una configuración con las de la referencia.

    Args:
        ref: Rutas de la referencia (bf16), como las devuelve :func:`capturar_rutas`.
        q: Rutas de la configuración a comparar, sobre los MISMOS tokens.

    Returns:
        Diccionario con ``por_capa`` (lista de filas con capa, tasa_cambio,
        tasa_cambio_top1, jaccard y solape) y ``media`` (promedio sobre capas de cada métrica).

    Raises:
        ValueError: Si faltan enrutadores o las formas no coinciden (otros tokens u otro k).
    """
    if set(ref) != set(q):
        raise ValueError(f"enrutadores distintos: {sorted(set(ref) ^ set(q))[:3]}")
    filas = []
    for n in sorted(ref, key=_indice_capa):
        a, b = ref[n].astype(np.int32), q[n].astype(np.int32)
        if a.shape != b.shape:
            raise ValueError(f"{n}: formas distintas {a.shape} vs {b.shape}")
        k = a.shape[1]
        inter = (a[:, :, None] == b[:, None, :]).any(2).sum(1)          # |A ∩ B| por token
        filas.append({
            "capa": _indice_capa(n), "enrutador": n, "n_tokens": int(a.shape[0]), "k": int(k),
            "tasa_cambio": float((inter < k).mean()),
            "tasa_cambio_top1": float((a[:, 0] != b[:, 0]).mean()),
            "jaccard": float((inter / (2 * k - inter)).mean()),
            "solape": float((inter / k).mean()),
        })
    metricas = ["tasa_cambio", "tasa_cambio_top1", "jaccard", "solape"]
    return {"por_capa": filas, "media": {m: float(np.mean([f[m] for f in filas])) for m in metricas}}
