#!/usr/bin/env python3
"""
evaluar.py - evalúa UNA configuración cargando el modelo UNA sola vez: todas las tareas de
lm-eval, la perplejidad en C4 (inglés y/o español) y las rutas de los expertos (MoE).

Configuraciones (las mismas tres de ``inc_rtn_gptq.py eval``):
  --model ID                    referencia bf16                -> <out>/<Modelo>_bf16/
  --model ID --rtn-bits B       RTN en memoria sobre la base   -> <out>/<Modelo>_rtn_w{B}g{g}/
  --quantized CARPETA           GPTQ guardada por `quantize`   -> la misma CARPETA

Qué escribe en la carpeta de la configuración (cada pieza se salta si ya existe: reanudable)
  eval_<tareas>_k<k>_bs<b>[_limit<n>].json / _samples.jsonl.gz
        lm-eval, MISMO formato y nombre que `inc_rtn_gptq.py eval` (comparar.py los lee)
  ppl_<corpus>_<n>x<seqlen>.json
        perplejidad, nll y bits por byte (bpb) con el protocolo de quantize_rtn.py (3000
        documentos de validación unidos con espacios, ventanas de 2048 sin solape, lote 2),
        con ``window_nll`` por ventana para IC bootstrap
  rutas_<corpus>_<n>x<seqlen>_bs<b>.npz  (+ _resumen.json si hay referencia)
        top-k de expertos por token y capa (solo MoE); el resumen es la tasa de cambio de
        expertos por capa contra la referencia bf16 (ver enrutamiento.py)

Ejemplos
  python evaluar.py --model allenai/OLMo-2-0425-1B \\
      --evals "global_mmlu_full_en,global_mmlu_full_es|5|50" --evals "belebele_eng_Latn,belebele_spa_Latn|5|" \\
      --ppl c4-en
  CUDA_VISIBLE_DEVICES=0,1 python evaluar.py --quantized modelos_cuantizados/Qwen3-30B-A3B-Base_gptq_w4g64_s0 \\
      --batch-size 2 --max-memory 0:28GiB,1:42GiB --evals "..." --ppl c4-en,c4-es --rutas c4-en,c4-es

Lote: --batch-size para todos los grupos, salvo los que fijan el suyo con un cuarto campo
  ("tareas|k|límite|lote"). Cada grupo usa siempre el mismo lote en todas las configuraciones
  de un modelo (va en el nombre del archivo y comparar.py solo empareja lotes iguales).

--max-memory: límite por GPU para repartir el modelo. Con él se usa device_map="sequential"
  (llena la GPU 0 hasta su límite y sigue con la 1). Con "auto" (balanceado) accelerate reparte
  por igual y luego recorta con el límite, lo que puede mandar capas a la CPU. accelerate
  devuelve los logits a la GPU 0 (la de la entrada) y lm-eval los pasa a log-softmax en fp32
  ahí: con el vocabulario de Qwen (152k) y prompts de ~4000 tokens eso son ~5 veces el tamaño
  de los logits en bf16 (~12 GB a lote 2), así que la GPU 0 lleva la MENOR parte del modelo.

Normalmente no se llama a mano: lo lanza cola_eval.py, una vez por configuración.
"""
import argparse
import gzip
import json
import os
import sys
import time
import types

import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

from semillas import fijar_semillas  # noqa: E402

# Archivo de validación de C4 por corpus (verificados en HF el 2026-11-29)
CORPUS_PPL = {
    "c4-en": "en/c4-validation.00000-of-00008.json.gz",
    "c4-es": "multilingual/c4-es-validation.tfrecord-00000-of-00016.json.gz",
}
# Protocolo de perplejidad: idéntico al de la grilla RTN (quantize_rtn.py, run_grid.sh)
PPL_DOCS, PPL_VENTANAS, SEQLEN, PPL_LOTE = 3000, 256, 2048, 2
RUTAS_VENTANAS = 16      # 16 x 2048 = 32.768 tokens por configuración (~1 min)


def parse_grupo(s: str):
    """Convierte ``"tareas|k|límite[|lote]"`` en ``(tareas, k, límite, lote)``.

    El cuarto campo, opcional, fija el tamaño de lote de ESE grupo (p. ej. 8 para MGSM, que es
    generativa y casi no usa memoria, mientras las de opción múltiple van con un lote menor
    porque el log-softmax en fp32 sobre todo el vocabulario sí la usa).

    Args:
        s: Cadena con las tareas separadas por comas, el número de ejemplos k-shot, el
            límite de ítems por subtarea y el lote; k, límite y lote pueden ir vacíos.

    Returns:
        Tupla ``(tareas: str, k: int | None, limite: float | None, lote: int | None)``.
    """
    tareas, k, lim, bs = [p.strip() for p in (s.split("|") + ["", "", ""])[:4]]
    return tareas, (int(k) if k else None), (float(lim) if lim else None), (int(bs) if bs else None)


def parse_max_memory(s: str):
    """Convierte ``"0:28GiB,1:42GiB,cpu:100GiB"`` en el diccionario que espera accelerate.

    Args:
        s: Lista ``dispositivo:límite`` separada por comas, o None / cadena vacía.

    Returns:
        ``{0: "42GiB", 1: "24GiB", "cpu": "100GiB"}``, o None si ``s`` está vacío.

    Raises:
        ValueError: Si algún elemento no tiene la forma ``dispositivo:límite``.
    """
    if not s:
        return None
    out = {}
    for parte in s.split(","):
        dev, sep, lim = parte.strip().partition(":")
        if not sep or not lim:
            raise ValueError(f"--max-memory: '{parte}' no tiene la forma dispositivo:límite")
        out[int(dev) if dev.isdigit() else dev] = lim
    return out


def mapa_dispositivos(device: str, max_memory):
    """Argumentos ``device_map`` / ``max_memory`` para ``from_pretrained``.

    Args:
        device: ``"auto"`` (todas las GPUs visibles) o un dispositivo (``"cuda:0"``, ``"cpu"``).
        max_memory: Salida de :func:`parse_max_memory`, o None.

    Returns:
        Diccionario de argumentos para ``AutoModelForCausalLM.from_pretrained``.
    """
    if max_memory:
        return {"device_map": "sequential", "max_memory": max_memory}
    return {"device_map": "auto" if device == "auto" else {"": device}}


def cargar_configuracion(args):
    """Carga el modelo de la configuración pedida (bf16, RTN en memoria o GPTQ).

    Args:
        args: Argumentos de la línea de comandos (ver :func:`main`).

    Returns:
        Tupla ``(model, tok, out_dir, meta)``: el modelo en bf16 y en modo eval, su
        tokenizador, la carpeta donde se escriben los resultados y los metadatos de la
        configuración.
    """
    import inc_rtn_gptq as G
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mapa = mapa_dispositivos(args.device, parse_max_memory(args.max_memory))
    if args.quantized:
        with open(os.path.join(args.quantized, "meta.json")) as f:
            meta = json.load(f)
        rev = meta.get("revision")
        tok = AutoTokenizer.from_pretrained(meta["model"], revision=rev)
        model = AutoModelForCausalLM.from_pretrained(meta["model"], revision=rev, torch_dtype=torch.bfloat16,
                                                     **mapa)
        G.apply_quantized_(model, args.quantized, dtype=torch.bfloat16)
        return model.eval(), tok, args.quantized, meta
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 torch_dtype=torch.bfloat16, **mapa).eval()
    rev = args.revision or getattr(model.config, "_commit_hash", None)
    if args.rtn_bits:
        n, n_exp = G.rtn_en_memoria_(model, args.rtn_bits)
        out_dir = os.path.join(args.out, G.run_tag(args.model, "rtn", args.rtn_bits, 0))
        print(f"RTN w{args.rtn_bits}g{G.GROUP[args.rtn_bits]} en memoria: {n} capas cuantizadas, {n_exp} de expertos")
        meta = {"model": args.model, "revision": rev, "method": "rtn", "bits": args.rtn_bits,
                "group_size": G.GROUP[args.rtn_bits], "en_memoria": True,
                "n_quant_layers": n, "n_expert_layers": n_exp}
    else:
        out_dir = os.path.join(args.out, args.model.rstrip("/").split("/")[-1] + "_bf16")
        meta = {"model": args.model, "revision": rev, "method": "bf16", "bits": 16}
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(meta_path):
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
    return model, tok, out_dir, meta


def entorno() -> dict:
    """Versiones y hardware, para guardarlos con cada resultado.

    Returns:
        Diccionario con la GPU (o "cpu"), las GPUs visibles y las versiones de las librerías.
    """
    import transformers
    try:
        import lm_eval
        v_lm = lm_eval.__version__
    except (ImportError, AttributeError):
        v_lm = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu, "n_gpus": torch.cuda.device_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "lm_eval": v_lm}}


def evaluar_lm_eval(lm, grupo, args, out_dir, extra):
    """Corre un grupo de tareas de lm-eval y escribe sus dos archivos de resultados.

    El nombre y el contenido de ``<nombre>_samples.jsonl.gz`` son los mismos que escribe
    ``inc_rtn_gptq.py eval`` (lo comprueba tests/prueba_evaluar.py), así que comparar.py y la
    reanudación de cola_eval.py funcionan igual con los dos.

    Args:
        lm: Modelo envuelto en ``lm_eval.models.huggingface.HFLM``.
        grupo: Tupla ``(tareas, k, límite, lote)`` de :func:`parse_grupo`; ``lm`` ya
            tiene ese lote (o el de ``--batch-size`` si el grupo no fija uno).
        args: Argumentos de la línea de comandos.
        out_dir: Carpeta de la configuración.
        extra: Metadatos adicionales que se guardan en el .json (entorno, meta, tiempo).

    Returns:
        True si se evaluó, False si ya existía y se saltó.
    """
    import inc_rtn_gptq as G
    from lm_eval import simple_evaluate
    tareas, k, limite, bs = grupo
    bs = bs or args.batch_size
    nombre = G.eval_basename(tareas, k, bs, limite)
    if os.path.exists(os.path.join(out_dir, nombre + "_samples.jsonl.gz")):
        print(f"[ya existe] {nombre}")
        return False
    task_manager = None
    if args.include_path:
        from lm_eval.tasks import TaskManager
        task_manager = TaskManager(include_path=args.include_path)
    t0 = time.time()
    # semillas: las de simple_evaluate por defecto, explícitas para que queden registradas
    res = simple_evaluate(model=lm, tasks=tareas.split(","), limit=limite, num_fewshot=k, log_samples=True,
                          task_manager=task_manager, random_seed=0, numpy_random_seed=1234,
                          torch_random_seed=1234, fewshot_random_seed=1234)
    with open(os.path.join(out_dir, nombre + ".json"), "w") as f:
        json.dump({"tasks": tareas, "limit": limite, "num_fewshot": k, "batch_size": bs,
                   "results": res["results"], "configs": res.get("configs"),
                   "minutos": round((time.time() - t0) / 60, 2), **extra}, f, indent=2, default=str)
    # temporal + renombrar: el archivo de muestras es la señal de "hecho" para cola_eval.py
    tmp = os.path.join(out_dir, nombre + "_samples.jsonl.gz.tmp")
    with gzip.open(tmp, "wt") as f:
        for task, samples in res["samples"].items():
            for s in samples:
                f.write(json.dumps({"task": task, **s}, default=str) + "\n")
    os.replace(tmp, os.path.join(out_dir, nombre + "_samples.jsonl.gz"))
    print(json.dumps(res["results"], indent=2, default=str))
    return True


def _ns_texto(args, corpus):
    """Argumentos para quantize_rtn.load_eval_text / eval_ppl con el protocolo de la grilla RTN."""
    return types.SimpleNamespace(text_file=args.textos.get(corpus), c4_file=CORPUS_PPL.get(corpus),
                                 c4_docs=PPL_DOCS, ppl_samples=args.ppl_ventanas, seqlen=args.seqlen,
                                 batch_size=PPL_LOTE)


def texto_corpus(args, corpus, cache={}):
    """Texto de evaluación de un corpus (se lee una sola vez por proceso).

    Args:
        args: Argumentos de la línea de comandos (``--texto`` puede reemplazar a C4).
        corpus: ``"c4-en"`` o ``"c4-es"``.
        cache: Memoria interna entre llamadas; no pasar.

    Returns:
        El texto unido, igual que ``quantize_rtn.load_eval_text``.
    """
    import quantize_rtn as Q
    if corpus not in cache:
        cache[corpus] = Q.load_eval_text(_ns_texto(args, corpus))
    return cache[corpus]


def medir_ppl(model, tok, corpus, args, out_dir, extra):
    """Perplejidad / bits por byte en un corpus, con el protocolo exacto de la grilla RTN.

    Args:
        model: Modelo cargado.
        tok: Su tokenizador.
        corpus: ``"c4-en"`` o ``"c4-es"``.
        args: Argumentos de la línea de comandos.
        out_dir: Carpeta de la configuración.
        extra: Metadatos adicionales para el .json.

    Returns:
        True si se midió, False si ya existía.
    """
    import quantize_rtn as Q
    path = os.path.join(out_dir, f"ppl_{corpus}_{args.ppl_ventanas}x{args.seqlen}.json")
    if os.path.exists(path):
        print(f"[ya existe] {os.path.basename(path)}")
        return False
    t0 = time.time()
    ns = _ns_texto(args, corpus)
    res = Q.eval_ppl(model, tok, texto_corpus(args, corpus), ns)
    res.update({"corpus": corpus, "archivo": ns.text_file or ns.c4_file, "c4_docs": PPL_DOCS,
                "batch_size": PPL_LOTE, "minutos": round((time.time() - t0) / 60, 2), **extra})
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, indent=2, default=str)
    os.replace(path + ".tmp", path)
    print(f"[ppl {corpus}] ppl={res['ppl']:.4f} bpb={res['bpb']:.4f} ({res['n_windows']} ventanas)")
    return True


def medir_rutas(model, tok, corpus, args, out_dir, extra):
    """Captura las rutas de los expertos y, si hay referencia bf16, la tasa de cambio por capa.

    Args:
        model: Modelo MoE cargado.
        tok: Su tokenizador.
        corpus: Corpus del que salen los tokens (``"c4-en"`` o ``"c4-es"``).
        args: Argumentos de la línea de comandos (``--rutas-ref`` = carpeta bf16).
        out_dir: Carpeta de la configuración.
        extra: Metadatos adicionales.

    Returns:
        True si se capturó, False si ya existía o el modelo no es MoE.
    """
    import enrutamiento as R
    if not R.es_moe(model):
        print("[rutas] el modelo no es MoE: no hay rutas que medir")
        return False
    base = f"rutas_{corpus}_{args.rutas_ventanas}x{args.seqlen}"
    path = os.path.join(out_dir, f"{base}_bs{args.rutas_batch}.npz")
    if not os.path.exists(path):
        t0 = time.time()
        ids = tok(texto_corpus(args, corpus), return_tensors="pt", add_special_tokens=False).input_ids[0]
        n = min(args.rutas_ventanas, ids.numel() // args.seqlen)
        ventanas = ids[: n * args.seqlen].view(n, args.seqlen)
        rutas = R.capturar_rutas(model, ventanas, batch_size=args.rutas_batch)
        R.guardar_rutas(path, rutas, {"corpus": corpus, "ventanas": n, "seqlen": args.seqlen,
                                      "batch_size": args.rutas_batch,
                                      "minutos": round((time.time() - t0) / 60, 2), **extra})
        print(f"[rutas {corpus}] {len(rutas)} enrutadores x {ventanas.numel()} tokens -> {os.path.basename(path)}")
    else:
        print(f"[ya existe] {os.path.basename(path)}")
    # tasa de cambio contra la referencia (la de bf16 con el lote de referencia)
    ref = os.path.join(args.rutas_ref, f"{base}_bs{args.rutas_batch_ref}.npz") if args.rutas_ref else None
    resumen = path[:-4] + "_resumen.json"
    if ref and os.path.exists(ref) and os.path.abspath(ref) != os.path.abspath(path) and not os.path.exists(resumen):
        r = R.comparar_rutas(R.cargar_rutas(ref)[0], R.cargar_rutas(path)[0])
        r["referencia"] = ref
        with open(resumen, "w") as f:
            json.dump(r, f, indent=2)
        print(f"[rutas {corpus}] tasa de cambio media vs bf16: {r['media']['tasa_cambio']:.4f} "
              f"(top-1: {r['media']['tasa_cambio_top1']:.4f})")
    return True


def main():
    """Punto de entrada: carga la configuración una vez y corre todas las mediciones pedidas.

    Raises:
        SystemExit: Si los argumentos son incoherentes (p. ej. --rtn-bits sin --model).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quantized", help="carpeta guardada por `inc_rtn_gptq.py quantize`")
    g.add_argument("--model", help="id de HF (o carpeta local) para bf16 o RTN en memoria")
    ap.add_argument("--revision", default=None, help="commit de HF (el mismo de las GPTQ)")
    ap.add_argument("--rtn-bits", type=int, choices=[8, 4, 3, 2], default=None)
    ap.add_argument("--evals", action="append", default=[], help='"tareas|k|límite[|lote]", repetible')
    ap.add_argument("--batch-size", type=int, default=8,
                    help="lote de lm-eval de los grupos que no fijan el suyo (fijo: va en el nombre)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-memory", default=None, help='p. ej. "0:28GiB,1:42GiB" (usa device_map=sequential)')
    ap.add_argument("--include-path", default=None, help="carpeta con tareas propias (YAML)")
    ap.add_argument("--out", default="modelos_cuantizados")
    ap.add_argument("--ppl", default="", help="corpus separados por comas: c4-en,c4-es")
    ap.add_argument("--ppl-ventanas", type=int, default=PPL_VENTANAS)
    ap.add_argument("--rutas", default="", help="corpus para las rutas de expertos: c4-en,c4-es")
    ap.add_argument("--rutas-ventanas", type=int, default=RUTAS_VENTANAS)
    ap.add_argument("--rutas-batch", type=int, default=2, help="lote de la captura (el ruido usa otro)")
    ap.add_argument("--rutas-batch-ref", type=int, default=2, help="lote de la referencia bf16")
    ap.add_argument("--rutas-ref", default=None, help="carpeta bf16 con la referencia de rutas")
    ap.add_argument("--seqlen", type=int, default=SEQLEN)
    ap.add_argument("--texto", action="append", default=[],
                    help="corpus=archivo.txt: usa ese texto en vez de C4 (pruebas sin red)")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    if args.rtn_bits and not args.model:
        ap.error("--rtn-bits requiere --model")
    args.textos = dict(x.split("=", 1) for x in args.texto)
    for c in [c for c in (args.ppl + "," + args.rutas).split(",") if c]:
        if c not in CORPUS_PPL and c not in args.textos:
            ap.error(f"corpus desconocido: {c} (opciones: {', '.join(CORPUS_PPL)})")

    fijar_semillas(args.semilla)
    t0 = time.time()
    model, tok, out_dir, meta = cargar_configuracion(args)
    # lm-eval limita lo que se genera con max_length = contexto + max_gen_toks (256 por defecto).
    # Si el generation_config del modelo trae max_new_tokens (Qwen3-Base: 2048), transformers le
    # da prioridad y un lote de MGSM en el que una respuesta no se detiene genera hasta 2048
    # tokens (visto el 2026-11-29: 88 min de MGSM por configuración en Qwen3-4B). Se anula para que
    # mande el límite de lm-eval, igual para todos los modelos.
    gc = getattr(model, "generation_config", None)
    max_new_modelo = getattr(gc, "max_new_tokens", None) if gc is not None else None
    if max_new_modelo is not None:
        print(f"generation_config.max_new_tokens={max_new_modelo} del modelo anulado: manda max_gen_toks de lm-eval")
        gc.max_new_tokens = None
    extra = {"entorno": entorno(), "config": {k: meta.get(k) for k in ("model", "revision", "method", "bits",
                                                                       "group_size", "seed", "calib")},
             "max_memory": args.max_memory, "semilla": args.semilla, "max_new_tokens_modelo_anulado": max_new_modelo}
    print(f"cargado en {(time.time() - t0) / 60:.1f} min -> {out_dir} | {extra['entorno']['gpu']}")
    if hasattr(model, "hf_device_map"):
        devs = sorted({str(v) for v in model.hf_device_map.values()})
        print(f"dispositivos: {devs}")
        if any(d in ("cpu", "disk") for d in devs) and torch.cuda.is_available():
            # Sin esto la evaluación sigue en la CPU, ~100 veces más lenta, durante horas. Causas vistas:
            # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True en una vGPU (la L40-48C), que impide
            # reservar memoria en la GPU, o un --max-memory que no alcanza para el modelo.
            sys.exit("ERROR: parte del modelo quedó en CPU/disco aunque hay GPU. Revisar --max-memory y, en una "
                     "vGPU, no usar PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. No se evaluó nada.")

    if args.evals:
        from lm_eval.models.huggingface import HFLM
        # Lote FIJO y log-softmax en fp32: ver cmd_eval en inc_rtn_gptq.py
        lms = {}      # un envoltorio de lm-eval por tamaño de lote (el modelo se carga una sola vez)
        for s in args.evals:
            grupo = parse_grupo(s)
            bs = grupo[3] or args.batch_size
            if bs not in lms:
                lms[bs] = HFLM(pretrained=model, tokenizer=tok, batch_size=bs, softmax_dtype="float32")
            evaluar_lm_eval(lms[bs], grupo, args, out_dir, extra)
    for c in [c for c in args.ppl.split(",") if c]:
        medir_ppl(model, tok, c, args, out_dir, extra)
    for c in [c for c in args.rutas.split(",") if c]:
        medir_rutas(model, tok, c, args, out_dir, extra)
    print(f"terminado en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
