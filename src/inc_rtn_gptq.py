"""
Grilla RTN vs GPTQ con Intel Neural Compressor (INC 3.x) sobre modelos de Hugging Face.

Separa CUANTIZAR de EVALUAR: cada modelo cuantizado se guarda en disco y después se
puede evaluar con cualquier métrica (lm-eval, KL, enrutamiento, ...).

Subcomandos:
  grid       imprime los comandos de toda la grilla (5 modelos x 10 cuantizaciones)
  quantize   cuantiza un modelo y lo guarda en  <out>/<tag>/
  eval       (opcional) evalúa con lm-eval un modelo guardado o la referencia bf16

Ejemplos:
  python inc_rtn_gptq.py grid
  python inc_rtn_gptq.py quantize --model allenai/OLMoE-1B-7B-0125 --method gptq --bits 4 --seed 0
  python inc_rtn_gptq.py quantize --model Qwen/Qwen3-4B-Base --method gptq --bits 4 --calib c4-es --seed 0
  python inc_rtn_gptq.py eval --quantized modelos_cuantizados/OLMoE-1B-7B-0125_gptq_w4g64_s0 --tasks arc_easy --limit 50
  python inc_rtn_gptq.py eval --model allenai/OLMoE-1B-7B-0125 --tasks arc_easy          # referencia bf16
  CUDA_VISIBLE_DEVICES=2,3 python inc_rtn_gptq.py eval --model Qwen/Qwen3-30B-A3B-Base \\
      --tasks global_mmlu_full_en,global_mmlu_full_es --num-fewshot 5                    # 30B en 2 GPUs

CAMBIOS respecto a la versión anterior (revisión del 25/11):
  PARCHE 0   `import transformers` antes de INC: sin esto `quantize --method gptq` desde la
             terminal falla con NameError (el diagnóstico no lo veía)
  PARCHE 5   un experto sin tokens de calibración ya no queda en ceros (se cuantiza como RTN)
  BLOCK_SIZE 16384: la cuadrícula de GPTQ es la de RTN en todas las capas (antes no en las densas)
  --calib    pile | c4-en | c4-es  (componente de idioma; "pile" sigue siendo el default)
  eval       device_map="auto" (el 30B no cabe en una A40), lote fijo (va en el nombre: _bs8),
             log-softmax en fp32, guarda resultados por ítem (*_samples.jsonl.gz, para
             comparar.py) y acepta --include-path para tareas propias
  eval --rtn-bits B   RTN en memoria sobre el modelo base (idéntico bit a bit al RTN de INC
             guardado y cargado; T7 de pruebas_extra.py): sin cuantizar antes ni subir nada

Desde Python (para métricas propias):
  from inc_rtn_gptq import load_quantized
  model, tok, meta = load_quantized("modelos_cuantizados/<tag>", device="cuda")

FORMATO GUARDADO  (<out>/<tag>/)
  quant.safetensors   por cada capa cuantizada <nombre>:
                        <nombre>.qcodes  enteros q en [0, 2^b-1] empaquetados a b bits (uint8)
                        <nombre>.scales  escalas fp16, forma [out, in/g]
                        <nombre>.zp      zero-points uint8, forma [out, in/g]
  meta.json           modelo base + commit, método, bits, grupo, semilla, calibración,
                      versiones, diagnóstico de expertos y forma de cada capa
  Descuantización:    W[i, j] = (q[i, j] - zp[i, j // g]) * s[i, j // g]
  Lo que NO se cuantiza (router, lm_head, embeddings, normas) no se guarda: se toma del
  modelo base de Hugging Face, fijado al mismo commit.

Requisitos:
  - transformers 4.x (< 5). En v5 los expertos MoE son tensores 3D fusionados y INC (que
    solo busca nn.Linear) no los cuantiza, sin avisar. Cargar también requiere 4.x.
  - neural-compressor-pt, accelerate, datasets, safetensors; lm-eval solo para `eval`.

IMPORTANTE: se cuantiza en float32 (INC no empaqueta bf16 en CPU y re-cuantiza desde el
peso guardado). RAM de CPU aprox.: 1B ~6 GB, 4B ~16 GB, 7B ~28 GB, 30B-A3B ~125 GB.
"""
import argparse
import json
import os
import random
import re
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

# PARCHE 0. transformers DEBE importarse antes que neural_compressor: gptq.py/rtn.py de INC
# hacen `if is_transformers_imported(): import transformers` al cargarse y después usan
# `transformers.Conv1D`. Si transformers se importa más tarde (como hacía cmd_quantize),
# `python inc_rtn_gptq.py quantize --method gptq` falla con NameError al empezar a cuantizar.
# diagnostico_inc.py no lo veía porque importa transformers antes que este archivo.
import transformers  # noqa: F401

import neural_compressor.torch.algorithms.weight_only.gptq as inc_gptq
from neural_compressor.torch.algorithms.weight_only.modules import INCWeightOnlyLinear
from neural_compressor.torch.quantization import GPTQConfig, RTNConfig, convert, prepare

# ---------------------------------------------------------------------------
# PARCHE 1 (gptq.py:377). `len(regex.findall(...)) is not None` siempre es True,
# así que una capa sin config (p. ej. el router marcado fp32) recibe la config de
# la PRIMERA capa y se cuantiza igual. Con esto, sin config => no se cuantiza.
# ---------------------------------------------------------------------------
inc_gptq.RAWGPTQuantizer.get_layer_config = lambda self, name: self.weight_config.get(name)


# ---------------------------------------------------------------------------
# PARCHE 3 (gptq.py:112-117). trace_gptq_target_blocks NO se detiene en la primera
# nn.ModuleList: se queda con la ÚLTIMA. En un MoE de transformers 4.x los expertos
# también son una ModuleList, así que GPTQ tomaría como "bloques" los expertos de la
# última capa y no cuantizaría el resto del modelo. Aquí se usa la primera
# (model.layers) y se conserva la lógica original para embeddings / post.
# ---------------------------------------------------------------------------
def _trace_first_modulelist(module, module_types=[torch.nn.ModuleList, torch.nn.Sequential]):
    """Reemplazo de ``trace_gptq_target_blocks`` de INC que usa la PRIMERA ``nn.ModuleList`` (PARCHE 3).

    Args:
        module: Modelo completo de transformers.
        module_types: Tipos de contenedor que cuentan como lista de bloques.

    Returns:
        Diccionario con la misma estructura que el de INC: ``embeddings``,
        ``transformers_pre``, ``transformers_name``, ``transformers`` (los bloques, es decir
        ``model.layers``) y ``transformers_post``.
    """
    blocks = {"embeddings": {}, "transformers_pre": {}, "transformers_name": "",
              "transformers": [], "transformers_post": {}}
    found = False
    for n, m in module.named_modules():
        if not found and type(m) in module_types:
            blocks["transformers_name"], blocks["transformers"] = n, m
            found = True
        elif (inc_gptq.is_leaf(m) and not found) or "Embedding" in type(m).__name__:
            blocks["embeddings"][n] = m
        elif found and n.find(blocks["transformers_name"]) == -1:
            blocks["transformers_post"]["name"] = n
            blocks["transformers_post"]["layer"] = m
    return blocks


inc_gptq.trace_gptq_target_blocks = _trace_first_modulelist

# ---------------------------------------------------------------------------
# PARCHE 4 (gptq.py:277). RAWGPTQuantizer llama SIEMPRE a get_path(model_path),
# aunque no se use el modo layer-wise. Con model_path="" (el default) intenta
# descargar el repo "" de Hugging Face y falla. Sin layer-wise la ruta no se usa,
# así que una ruta vacía se deja pasar tal cual.
# ---------------------------------------------------------------------------
_orig_get_path = inc_gptq.get_path
inc_gptq.get_path = lambda p: p if not p else _orig_get_path(p)

# ---------------------------------------------------------------------------
# PARCHE 5 (gptq.py:fasterquant, `W[:, dead] = 0`). Si una columna de la Hessiana es
# 0, INC pone en cero esa columna del peso. Caso extremo en un MoE: un experto que no
# recibe ningún token de calibración tiene H = 0 y queda TODO en ceros (comprobado en
# CPU con un router forzado). Aquí esas columnas reciben 1·media(diag) en la diagonal:
# no se ponen en cero y se cuantizan como RTN (sin compensación). Si no hay columnas
# muertas no cambia nada. Las capas afectadas quedan en meta.json.
# ---------------------------------------------------------------------------
_orig_fasterquant = inc_gptq.GPTQ.fasterquant
COLUMNAS_MUERTAS = []  # (id del módulo, columnas muertas, columnas totales)


def _fasterquant_sin_ceros(self, W, *args, **kwargs):
    """``GPTQ.fasterquant`` de INC sin poner en cero las columnas muertas de la Hessiana (PARCHE 5).

    Una columna con ``H[j, j] == 0`` (entrada que nunca se activó en la calibración, p. ej.
    un experto sin tokens) recibe en la diagonal la media del resto; así esa columna se
    cuantiza como RTN en vez de quedar en ceros. Registra el caso en ``COLUMNAS_MUERTAS``.

    Args:
        self: Instancia ``GPTQ`` de INC (una capa).
        W: Peso de la capa.
        *args: Resto de argumentos posicionales de ``fasterquant``.
        **kwargs: Resto de argumentos con nombre de ``fasterquant``.

    Returns:
        Lo mismo que el ``fasterquant`` original.
    """
    d = torch.diag(self.H)
    dead = d == 0
    if dead.any():
        COLUMNAS_MUERTAS.append((id(self.layer), int(dead.sum()), int(dead.numel())))
        self.H[dead, dead] = d[~dead].mean() if (~dead).any() else 1.0
    return _orig_fasterquant(self, W, *args, **kwargs)


inc_gptq.GPTQ.fasterquant = _fasterquant_sin_ceros

# ---------------------------------------------------------------------------
# Configuración de la grilla
# ---------------------------------------------------------------------------
MODELS = [
    "allenai/OLMoE-1B-7B-0125",
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-2-1124-7B",
    "Qwen/Qwen3-30B-A3B-Base",
    "Qwen/Qwen3-4B-Base",
]
ROUTER = r".*mlp\.gate$"              # router de OLMoE y Qwen3-MoE; NO coincide con gate_proj
GROUP = {8: 128, 4: 64, 3: 64, 2: 32}  # tamaño de grupo por número de bits
GPTQ_SEEDS = {8: [0], 4: [0, 1, 2], 3: [0], 2: [0]}
BLOCK_SIZE = 16384                     # >= mayor in_features de la grilla (11008, OLMo-2-7B)

# Calibración. "pile" es la del documento. Para el componente de idioma: c4-en y c4-es
# vienen del mismo corpus (C4 / mC4, misma limpieza), así solo cambia el idioma.
CALIB_SETS = {
    "pile": dict(path="mit-han-lab/pile-val-backup", split="validation"),
    "c4-en": dict(path="allenai/c4", split="train",
                  data_files={"train": "en/c4-train.00000-of-01024.json.gz"}),
    "c4-es": dict(path="allenai/c4", split="train",
                  data_files={"train": "multilingual/c4-es.tfrecord-00000-of-02048.json.gz"}),
}

COMMON = dict(
    dtype="int",
    use_sym=False,           # asimétrico (zero-point). OJO: el default de INC es True
    use_mse_search=False,    # sin búsqueda de clipping: escala = (max-min)/maxq
    use_double_quant=False,  # escalas sin cuantizar
    quant_lm_head=False,     # lm_head en bf16
    use_layer_wise=False,    # en INC 3.10 el default de RTNConfig es True
)


def make_config(method: str, bits: int):
    """Configuración de INC para un método y número de bits de la grilla.

    Ambos métodos usan el mismo cuantizador asimétrico min-max por grupos (sin búsqueda de
    clipping) y dejan el router (``mlp.gate``) y el ``lm_head`` en precisión completa.

    Args:
        method: ``"rtn"`` o ``"gptq"``.
        bits: 8, 4, 3 o 2; el tamaño de grupo sale de ``GROUP``.

    Returns:
        ``RTNConfig`` o ``GPTQConfig`` listo para ``prepare`` / ``convert``.

    Raises:
        ValueError: Si el método no es ``rtn`` ni ``gptq``.
    """
    g = GROUP[bits]
    if method == "rtn":
        cfg = RTNConfig(bits=bits, group_size=g, group_dim=1, use_full_range=False, **COMMON)
        cfg.set_local(ROUTER, RTNConfig(dtype="fp32"))
    elif method == "gptq":
        cfg = GPTQConfig(
            bits=bits, group_size=g,
            act_order=False, hybrid_order=False, static_groups=False,  # mismo orden de columnas que RTN
            true_sequential=False,
            percdamp=0.01,
            # SÍ cambia el resultado: INC calcula la escala/zp de cada grupo sobre W, que
            # solo se actualiza al terminar cada bloque. Con un solo bloque por capa
            # (block_size >= in_features) la cuadrícula es exactamente la de RTN en TODAS
            # las capas. Con 2048, las capas con in_features > 2048 (todas las densas,
            # o_proj de Qwen3-30B) tenían otra cuadrícula y las de expertos no.
            # (static_groups=True sería lo natural, pero en INC 3.10 falla sin act_order.)
            block_size=BLOCK_SIZE,
            **COMMON,
        )
        cfg.set_local(ROUTER, GPTQConfig(dtype="fp32"))
    else:
        raise ValueError(method)
    return cfg


def run_tag(model_id: str, method: str, bits: int, seed: int, calib: str = "pile") -> str:
    """Nombre de la carpeta de una corrida, p. ej. ``Qwen3-4B-Base_gptq_w4g64_c4es_s1``.

    Args:
        model_id: Id de HF o ruta del modelo base (se usa la última parte).
        method: ``"rtn"`` o ``"gptq"``.
        bits: Bits de los pesos.
        seed: Semilla de calibración (solo GPTQ).
        calib: Conjunto de calibración; ``"pile"`` no se escribe en el nombre.

    Returns:
        El nombre de la carpeta.
    """
    tag = f"{model_id.split('/')[-1]}_{method}_w{bits}g{GROUP[bits]}"
    if method != "gptq":
        return tag
    return tag + ("" if calib == "pile" else f"_{calib.replace('-', '')}") + f"_s{seed}"


# ---------------------------------------------------------------------------
# Calibración: textos de Pile-val concatenados y cortados en trozos de seqlen.
# ---------------------------------------------------------------------------
def calib_batches(tok, n=128, seqlen=2048, seed=0, calib="pile"):
    """Secuencias de calibración para GPTQ: textos barajados, concatenados y cortados.

    Args:
        tok: Tokenizador del modelo.
        n: Número de secuencias.
        seqlen: Tokens por secuencia.
        seed: Semilla con la que se barajan los documentos (define qué textos entran).
        calib: Clave de ``CALIB_SETS`` (``pile``, ``c4-en`` o ``c4-es``).

    Returns:
        Lista de ``n`` tensores ``[1, seqlen]`` con ids de tokens.

    Raises:
        RuntimeError: Si el conjunto de datos no alcanza para ``n`` secuencias.
    """
    from datasets import load_dataset
    ds = load_dataset(**CALIB_SETS[calib])
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    buf, out = [], []
    for i in idx:
        buf += tok(ds[i]["text"]).input_ids + [tok.eos_token_id]
        while len(buf) >= seqlen and len(out) < n:
            out.append(torch.tensor(buf[:seqlen]).unsqueeze(0))
            buf = buf[seqlen:]
        if len(out) == n:
            return out
    raise RuntimeError("dataset insuficiente")


def add_expert_counters(model):
    """Cuenta los tokens que recibe cada experto durante la cuantización GPTQ.

    Args:
        model: Modelo MoE en el que se registran los ganchos.

    Returns:
        Tupla ``(counts, hooks)``: diccionario ``{nombre_del_experto: tokens}`` que se va
        llenando y la lista de ganchos, que hay que quitar con ``h.remove()`` al terminar.
    """
    counts, hooks = {}, []
    for name, m in model.named_modules():
        if re.search(r"\.mlp\.experts\.\d+$", name):
            counts[name] = 0

            def hook(mod, inp, out, name=name):
                """Suma al contador del experto ``name`` los tokens de esta llamada.

                Args:
                    mod: Módulo del experto.
                    inp: Entradas del módulo (la primera son los estados ocultos).
                    out: Salida del módulo (no se usa).
                    name: Nombre del experto (fijado al crear el gancho).
                """
                counts[name] += inp[0].reshape(-1, inp[0].shape[-1]).shape[0]

            hooks.append(m.register_forward_hook(hook))
    return counts, hooks


# ---------------------------------------------------------------------------
# PARCHE 2 (modules.py:recover). INC recupera el peso con (q - zp).to(torch.int8),
# que DESBORDA a 8 bits asimétrico (q - zp puede llegar a 255), y además
# lo deja en fp16. Aquí se trabaja con los enteros en int32.
# ---------------------------------------------------------------------------
@torch.no_grad()
def int_codes(m: INCWeightOnlyLinear):
    """Enteros, escalas y zero-points de una capa INC (PARCHE 2: en int32, sin desbordar).

    Args:
        m: Capa ``INCWeightOnlyLinear`` ya convertida.

    Returns:
        Tupla ``(q, scales, zp)``: ``q`` int32 ``[out, in]`` en ``[0, 2^b-1]``, ``scales``
        fp32 ``[out, in/g]`` y ``zp`` int32 ``[out, in/g]`` (None si es simétrico).
    """
    p = m.unpack()
    q = p["int_weight"].to(torch.int32)
    zp = p["zp"].to(torch.int32) if p["zp"] is not None else None
    return q, p["scales"].float(), zp


def dequant(q, scales, zp, group_size):
    """Descuantiza por grupos a lo largo de la entrada: ``W = (q - zp) * s``, en fp32.

    Args:
        q: Enteros ``[out, in]``.
        scales: Escalas ``[out, in/g]``.
        zp: Zero-points ``[out, in/g]``, o None.
        group_size: Columnas por grupo (g).

    Returns:
        Tensor fp32 ``[out, in]`` con el peso descuantizado.
    """
    g_idx = torch.arange(q.shape[1], device=q.device) // group_size
    q = q.to(torch.int32)
    if zp is not None:
        q = q - zp.to(torch.int32)[:, g_idx]
    return q.float() * scales.float()[:, g_idx]


@torch.no_grad()
def dequant_weight(m: INCWeightOnlyLinear) -> torch.Tensor:
    """Peso descuantizado (fp32) de una capa INC.

    Args:
        m: Capa ``INCWeightOnlyLinear``.

    Returns:
        Tensor ``[out, in]``.
    """
    q, s, zp = int_codes(m)
    return dequant(q, s, zp, m.group_size)


def _set_module(model, name, new):
    """Reemplaza el submódulo ``name`` de ``model`` por ``new``.

    Args:
        model: Modelo raíz.
        name: Nombre con puntos del submódulo (p. ej. ``model.layers.0.mlp.up_proj``).
        new: Módulo nuevo.
    """
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, new)


@torch.no_grad()
def inc_to_bf16_(model):
    """Reemplaza las capas INC por ``nn.Linear`` en bf16 con el peso descuantizado (en el lugar).

    Args:
        model: Modelo convertido por INC.

    Returns:
        Número de capas reemplazadas.
    """
    n = 0
    for name, m in list(model.named_modules()):
        if not isinstance(m, INCWeightOnlyLinear):
            continue
        W = dequant_weight(m).to(torch.bfloat16)
        lin = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None,
                        device=W.device, dtype=torch.bfloat16)
        lin.weight.copy_(W)
        if m.bias is not None:
            lin.bias.copy_(m.bias.to(torch.bfloat16))
        _set_module(model, name, lin)
        n += 1
    return n


def check_modules(model):
    """Verifica que el router quedó intacto y cuenta las capas cuantizadas.

    Args:
        model: Modelo convertido por INC.

    Returns:
        Tupla ``(capas cuantizadas, capas cuantizadas de expertos)``.

    Raises:
        AssertionError: Si algún router quedó cuantizado.
    """
    routers = [n for n, m in model.named_modules() if re.match(ROUTER, n)]
    bad = [n for n in routers if isinstance(model.get_submodule(n), INCWeightOnlyLinear)]
    n_q = sum(isinstance(m, INCWeightOnlyLinear) for m in model.modules())
    n_exp_q = sum(isinstance(m, INCWeightOnlyLinear) for n, m in model.named_modules() if ".experts." in n)
    print(f"capas cuantizadas: {n_q} | de expertos: {n_exp_q} | routers: {len(routers)} (cuantizados por error: {len(bad)})")
    assert not bad, "el router se cuantizó"
    return n_q, n_exp_q


# ---------------------------------------------------------------------------
# Guardar / cargar modelos cuantizados
# ---------------------------------------------------------------------------
def pack_codes(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Empaqueta enteros en ``[0, 2^bits-1]`` usando exactamente ``bits`` bits por valor.

    Args:
        q: Tensor de enteros (cualquier forma).
        bits: Bits por valor (2, 3, 4 u 8).

    Returns:
        Tensor uint8 1-D con los bits concatenados (MSB primero).
    """
    a = q.reshape(-1).to(torch.uint8).cpu().numpy()
    if bits == 8:
        return torch.from_numpy(a.copy())
    b = np.unpackbits(a[:, None], axis=1)[:, 8 - bits:]   # (n, bits), MSB primero
    return torch.from_numpy(np.packbits(b.reshape(-1)))


def unpack_codes(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverso de :func:`pack_codes`.

    Args:
        packed: Tensor uint8 empaquetado.
        bits: Bits por valor.
        n: Número de valores originales.

    Returns:
        Tensor uint8 1-D de longitud ``n``.
    """
    a = packed.cpu().numpy()
    if bits == 8:
        return torch.from_numpy(a[:n].copy())
    b = np.unpackbits(a)[: n * bits].reshape(n, bits)
    full = np.zeros((n, 8), dtype=np.uint8)
    full[:, 8 - bits:] = b
    return torch.from_numpy(np.packbits(full, axis=1).reshape(n))


def _pkg_version(name):
    """Versión instalada de un paquete, o None si no está.

    Args:
        name: Nombre de distribución (p. ej. ``"neural-compressor-pt"``).

    Returns:
        La versión como texto, o None.
    """
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@torch.no_grad()
def save_quantized(model, path: str, meta: dict):
    """Guarda las capas INC del modelo (antes de ``inc_to_bf16_``) en formato compacto.

    Escribe ``quant.safetensors`` (códigos empaquetados, escalas fp16, zero-points uint8) y
    ``meta.json`` (``meta`` + forma de cada capa + versiones de las librerías).

    Args:
        model: Modelo convertido por INC.
        path: Carpeta de salida (se crea si no existe).
        meta: Metadatos de la corrida.

    Raises:
        AssertionError: Si algún código queda fuera de ``[0, 2^b-1]``.
    """
    os.makedirs(path, exist_ok=True)
    tensors, layers = {}, {}
    for name, m in model.named_modules():
        if not isinstance(m, INCWeightOnlyLinear):
            continue
        q, s, zp = int_codes(m)
        bits = m.bits
        assert int(q.min()) >= 0 and int(q.max()) < 2 ** bits, f"códigos fuera de rango en {name}"
        tensors[f"{name}.qcodes"] = pack_codes(q, bits)
        tensors[f"{name}.scales"] = s.to(torch.float16).contiguous()
        if zp is not None:
            tensors[f"{name}.zp"] = zp.to(torch.uint8).contiguous()
        layers[name] = {"out": m.out_features, "in": m.in_features,
                        "bits": bits, "group_size": m.group_size, "zp": zp is not None}
    save_file(tensors, os.path.join(path, "quant.safetensors"))
    meta = dict(meta)
    meta["layers"] = layers
    meta["dequant"] = "W[i,j] = (q[i,j] - zp[i, j//g]) * s[i, j//g]"
    meta["versions"] = {p: _pkg_version(p) for p in
                        ["torch", "transformers", "neural-compressor-pt", "lm-eval"]}
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"guardado en {path}: {len(layers)} capas cuantizadas")


@torch.no_grad()
def apply_quantized_(model, path: str, dtype=torch.bfloat16):
    """Escribe en un modelo base (mismo modelo, mismo commit) los pesos descuantizados.

    Args:
        model: Modelo base de HF ya cargado (en cualquier dispositivo o repartido).
        path: Carpeta escrita por :func:`save_quantized`.
        dtype: Tipo de los pesos escritos.

    Returns:
        El ``meta.json`` de la carpeta, como diccionario.

    Raises:
        AssertionError: Si la forma de alguna capa no coincide con la guardada.
    """
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    t = load_file(os.path.join(path, "quant.safetensors"))
    for name, L in meta["layers"].items():
        n = L["out"] * L["in"]
        q = unpack_codes(t[f"{name}.qcodes"], L["bits"], n).reshape(L["out"], L["in"])
        zp = t.get(f"{name}.zp")
        W = dequant(q, t[f"{name}.scales"], zp, L["group_size"])
        mod = model.get_submodule(name)
        assert tuple(mod.weight.shape) == (L["out"], L["in"]), f"forma distinta en {name}"
        mod.weight.data = W.to(device=mod.weight.device, dtype=dtype)
    return meta


@torch.no_grad()
def rtn_en_memoria_(model, bits: int):
    """RTN directamente sobre el modelo bf16 ya cargado (en la GPU), sin pasar por disco.

    Mismos enteros q que el RTN de INC (min-max asimétrico por grupos, router y lm_head
    excluidos) y la misma descuantización que load_quantized (escalas redondeadas a fp16),
    así que el resultado es idéntico bit a bit a ``quantize --method rtn`` + cargar
    (comprobado en tests/pruebas_extra.py, T7).

    Args:
        model: Modelo base en bf16.
        bits: 8, 4, 3 o 2 (el tamaño de grupo sale de ``GROUP``).

    Returns:
        Tupla ``(capas cuantizadas, de expertos)``.
    """
    g, maxq = GROUP[bits], 2 ** bits - 1
    n = n_exp = 0
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear) or re.search(r"(^|\.)lm_head$", name) or re.match(ROUTER, name):
            continue
        W = m.weight.float()
        x = W.reshape(-1, g)
        xmin = x.amin(1, keepdim=True).clamp(max=0)
        xmax = x.amax(1, keepdim=True).clamp(min=0)
        vacio = (xmin == 0) & (xmax == 0)
        xmin = torch.where(vacio, torch.full_like(xmin, -1.0), xmin)
        xmax = torch.where(vacio, torch.full_like(xmax, 1.0), xmax)
        s = (xmax - xmin) / maxq
        zp = torch.round(-xmin / s)
        q = torch.clamp(torch.round(x / s) + zp, 0, maxq)
        m.weight.data = ((q - zp) * s.half().float()).reshape(W.shape).to(m.weight.dtype)
        n += 1
        n_exp += ".experts." in name
    return n, n_exp


def eval_basename(tasks, num_fewshot, batch_size, limit):
    """Nombre (sin extensión) de los archivos de resultados de lm-eval.

    Lo usan ``eval``, evaluar.py y cola_eval.py, así que el nombre identifica la evaluación.

    Args:
        tasks: Tareas separadas por comas.
        num_fewshot: k-shot (o None).
        batch_size: Tamaño de lote.
        limit: Límite de ítems por subtarea (o None).

    Returns:
        Por ejemplo ``eval_belebele_eng_Latn+belebele_spa_Latn_k5_bs8``.
    """
    return ("eval_" + tasks.replace(",", "+")[:80] + f"_k{num_fewshot}_bs{batch_size}"
            + (f"_limit{limit}" if limit else ""))


def _device_map(device):
    # "auto" reparte el modelo entre las GPUs visibles: Qwen3-30B en bf16 (61 GB) no cabe
    # en una A40 (46 GB). Con CUDA_VISIBLE_DEVICES=2,3 se usan esas dos.
    """``device_map`` para ``from_pretrained``.

    Args:
        device: ``"auto"`` (repartir entre las GPUs visibles) o un dispositivo concreto.

    Returns:
        ``"auto"`` o ``{"": device}``.
    """
    return "auto" if device == "auto" else {"": device}


def load_quantized(path: str, device="auto", dtype=torch.bfloat16):
    """Carga el modelo base de HF (mismo commit) y le aplica los pesos cuantizados.

    Args:
        path: Carpeta escrita por ``quantize``.
        device: ``"auto"`` o un dispositivo.
        dtype: Tipo de los pesos.

    Returns:
        Tupla ``(model, tok, meta)``.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    rev = meta.get("revision")
    tok = AutoTokenizer.from_pretrained(meta["model"], revision=rev)
    model = AutoModelForCausalLM.from_pretrained(meta["model"], revision=rev, torch_dtype=dtype,
                                                 device_map=_device_map(device))
    apply_quantized_(model, path, dtype=dtype)   # escribe cada peso en el dispositivo de su capa
    return model.eval(), tok, meta


# ---------------------------------------------------------------------------
# Subcomandos
# ---------------------------------------------------------------------------
def cmd_grid(args):
    """Subcomando ``grid``: imprime los comandos de toda la grilla de cuantización.

    Args:
        args: Argumentos de la línea de comandos (no usa ninguno).
    """
    n = 0
    for model_id in MODELS:
        for bits in [8, 4, 3, 2]:
            print(f"python inc_rtn_gptq.py quantize --model {model_id} --method rtn --bits {bits}")
            n += 1
        for bits in [8, 4, 3, 2]:
            for seed in GPTQ_SEEDS[bits]:
                print(f"python inc_rtn_gptq.py quantize --model {model_id} --method gptq --bits {bits} --seed {seed}")
                n += 1
    print(f"# {n} cuantizaciones + {len(MODELS)} referencias bf16 = {n + len(MODELS)} corridas")
    print("# Brazo de idioma (opcional, solo Qwen3: multilingüe). Calibración en/es del mismo corpus:")
    m = 0
    for model_id in [x for x in MODELS if x.startswith("Qwen/")]:
        for calib in ["c4-en", "c4-es"]:
            for seed in GPTQ_SEEDS[4]:
                print(f"python inc_rtn_gptq.py quantize --model {model_id} --method gptq --bits 4 "
                      f"--calib {calib} --seed {seed}")
                m += 1
    print(f"# {m} cuantizaciones GPTQ adicionales")


def cmd_quantize(args):
    """Subcomando ``quantize``: cuantiza un modelo con RTN o GPTQ y lo guarda.

    Carga el modelo en fp32 en la CPU, aplica INC con la configuración de la grilla, guarda
    el checkpoint con :func:`save_quantized` y verifica que ningún experto quedó en ceros.

    Args:
        args: Argumentos de la línea de comandos (``--model --method --bits --seed --calib
            --nsamples --seqlen --device --out --revision``).

    Raises:
        AssertionError: Si la cuadrícula de GPTQ no sería la de RTN, si el router quedó
            cuantizado o si alguna capa de experto quedó en ceros.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 torch_dtype=torch.float32)  # en CPU, fp32
    model.eval()
    tag = run_tag(args.model, args.method, args.bits, args.seed, args.calib)
    if args.method == "gptq":
        max_in = max(m.in_features for m in model.modules() if isinstance(m, nn.Linear))
        assert max_in <= BLOCK_SIZE, f"in_features={max_in} > BLOCK_SIZE={BLOCK_SIZE}: la cuadrícula no sería la de RTN"
    meta = {"model": args.model,
            "revision": args.revision or getattr(model.config, "_commit_hash", None),
            "method": args.method, "bits": args.bits, "group_size": GROUP[args.bits],
            "scheme": "asym, min-max por grupo, W{}A16".format(args.bits),
            "excluded": ["router (mlp.gate)", "lm_head", "embeddings"]}

    cfg = make_config(args.method, args.bits)
    if args.method == "rtn":
        model = convert(prepare(model, cfg))
    else:
        meta.update({"seed": args.seed, "calib": args.calib, "calib_dataset": CALIB_SETS[args.calib],
                     "nsamples": args.nsamples, "seqlen": args.seqlen, "percdamp": 0.01,
                     "block_size": BLOCK_SIZE})
        batches = calib_batches(tok, args.nsamples, args.seqlen, args.seed, args.calib)
        counts, hooks = add_expert_counters(model)
        model = prepare(model, cfg)
        names = {id(m): n for n, m in model.named_modules()}
        COLUMNAS_MUERTAS.clear()
        for b in batches:          # INC captura las entradas del primer bloque
            model(b.to(args.device))
        model = convert(model)
        for h in hooks:
            h.remove()
        meta["dead_column_layers"] = [{"layer": names.get(i, "?"), "dead": d, "of": t}
                                      for i, d, t in COLUMNAS_MUERTAS]
        if COLUMNAS_MUERTAS:
            print(f"capas con columnas muertas (cuantizadas como RTN, no en ceros): {len(COLUMNAS_MUERTAS)}")
        if counts:  # MoE: cada bloque se ejecuta 2 veces en GPTQ (recolección + propagación)
            meta["expert_tokens"] = {k: v // 2 for k, v in counts.items()}
            meta["expert_tokens_min"] = min(counts.values()) // 2
            meta["experts_with_0_tokens"] = sum(v == 0 for v in counts.values())
            print("tokens por experto: min", meta["expert_tokens_min"],
                  "| con 0 tokens:", meta["experts_with_0_tokens"])

    meta["n_quant_layers"], meta["n_expert_layers"] = check_modules(model)
    save_quantized(model, os.path.join(args.out, tag), meta)

    # Verificación: ninguna capa de experto quedó en ceros
    inc_to_bf16_(model)
    zeros = [n for n, m in model.named_modules()
             if ".experts." in n and isinstance(m, nn.Linear) and not m.weight.any()]
    assert not zeros, f"{len(zeros)} capas de expertos quedaron en ceros, p. ej. {zeros[:3]}"


def cmd_eval(args):
    """Subcomando ``eval``: evalúa con lm-eval una configuración (bf16, RTN en memoria o GPTQ).

    Versión de un grupo de tareas por llamada; el pase de evaluación usa evaluar.py, que
    escribe los mismos archivos cargando el modelo una sola vez.

    Args:
        args: Argumentos de la línea de comandos (``--model``/``--quantized``,
            ``--rtn-bits``, ``--tasks``, ``--num-fewshot``, ``--limit``, ``--batch-size``,
            ``--device``, ``--include-path``, ``--out``).
    """
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    if args.quantized:
        model, tok, meta = load_quantized(args.quantized, device=args.device)
        out_dir = args.quantized
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                     torch_dtype=torch.bfloat16,
                                                     device_map=_device_map(args.device)).eval()
        if getattr(args, "rtn_bits", None):      # RTN en memoria: nada que cuantizar antes ni que subir
            n, n_exp = rtn_en_memoria_(model, args.rtn_bits)
            out_dir = os.path.join(args.out, run_tag(args.model, "rtn", args.rtn_bits, 0))
            print(f"RTN w{args.rtn_bits}g{GROUP[args.rtn_bits]} en memoria: {n} capas cuantizadas, {n_exp} de expertos")
            os.makedirs(out_dir, exist_ok=True)
            meta_path = os.path.join(out_dir, "meta.json")
            if not os.path.exists(meta_path):
                with open(meta_path, "w") as f:
                    json.dump({"model": args.model, "revision": args.revision or getattr(model.config, "_commit_hash", None),
                               "method": "rtn", "bits": args.rtn_bits, "group_size": GROUP[args.rtn_bits],
                               "en_memoria": True, "n_quant_layers": n, "n_expert_layers": n_exp}, f, indent=2)
        else:
            out_dir = os.path.join(args.out, args.model.split("/")[-1] + "_bf16")
            os.makedirs(out_dir, exist_ok=True)
    # Tamaño de lote FIJO: con "auto" el lote puede cambiar entre modelos y con él la
    # numérica de bf16, lo que produce "flips" que no vienen de la cuantización.
    # softmax_dtype=float32: el log-softmax en bf16 redondea los log-likelihoods a pasos de
    # ~0.06 y produce empates entre opciones (y flips/KL ficticios).
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size, softmax_dtype="float32")
    task_manager = None
    if args.include_path:      # tareas propias en YAML (además de las de lm-eval)
        from lm_eval.tasks import TaskManager
        task_manager = TaskManager(include_path=args.include_path)
    res = simple_evaluate(model=lm, tasks=args.tasks.split(","), limit=args.limit,
                          num_fewshot=args.num_fewshot, log_samples=True, task_manager=task_manager)
    name = eval_basename(args.tasks, args.num_fewshot, args.batch_size, args.limit)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump({"tasks": args.tasks, "limit": args.limit, "num_fewshot": args.num_fewshot,
                   "batch_size": args.batch_size, "results": res["results"],
                   "configs": res.get("configs")}, f, indent=2, default=str)
    # Por ítem (necesario para flips, KL entre opciones, McNemar y bootstrap):
    # una línea por pregunta con el log-likelihood de cada opción ("resps").
    import gzip
    with gzip.open(os.path.join(out_dir, name + "_samples.jsonl.gz"), "wt") as f:
        for task, samples in res["samples"].items():
            for s in samples:
                f.write(json.dumps({"task": task, **s}, default=str) + "\n")
    print(json.dumps(res["results"], indent=2, default=str))


def main():
    """Punto de entrada: interpreta la línea de comandos y llama al subcomando."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("grid")

    q = sub.add_parser("quantize")
    q.add_argument("--model", required=True)
    q.add_argument("--revision", default=None)      # commit de HF; por defecto el actual (se registra)
    q.add_argument("--method", choices=["rtn", "gptq"], required=True)
    q.add_argument("--bits", type=int, choices=[8, 4, 3, 2], required=True)
    q.add_argument("--seed", type=int, default=0)   # semilla de la muestra de calibración (GPTQ)
    q.add_argument("--calib", choices=list(CALIB_SETS), default="pile")
    q.add_argument("--nsamples", type=int, default=128)
    q.add_argument("--seqlen", type=int, default=2048)
    q.add_argument("--device", default="cuda")
    q.add_argument("--out", default="modelos_cuantizados")

    e = sub.add_parser("eval")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--quantized", help="carpeta guardada por `quantize`")
    g.add_argument("--model", help="id de HF para evaluar la referencia bf16")
    e.add_argument("--revision", default=None)
    e.add_argument("--rtn-bits", type=int, choices=[8, 4, 3, 2], default=None)  # con --model: RTN en memoria
    e.add_argument("--tasks", required=True)        # métricas por definir: se pasan explícitas
    e.add_argument("--limit", type=float, default=None)
    e.add_argument("--num-fewshot", type=int, default=None)
    e.add_argument("--batch-size", type=int, default=8)   # fijo, ver cmd_eval
    e.add_argument("--device", default="auto")            # "auto" = todas las GPUs visibles
    e.add_argument("--include-path", default=None)        # carpeta con tareas propias (YAML)
    e.add_argument("--out", default="modelos_cuantizados")

    args = ap.parse_args()
    {"grid": cmd_grid, "quantize": cmd_quantize, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
