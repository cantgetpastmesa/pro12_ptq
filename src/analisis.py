"""
analisis.py - lectura de resultados, intervalos de confianza y tablas para el artículo.

Lo usa notebooks/04_analisis_resultados.ipynb. Dos fuentes de resultados:
  1. Grilla RTN de perplejidad (quantize_rtn.py / run_grid.sh): resultados/ppl_rtn/<modelo>.jsonl
  2. Pase de evaluación (cola_eval.py -> evaluar.py): una carpeta por configuración,
     resultados/eval/<Modelo>_<config>/ con eval_*_samples.jsonl.gz, ppl_*.json y rutas_*.
     Las comparaciones por ítem (flips, KL, McNemar, es - en) las hace comparar.py; aquí solo
     se lanzan y se juntan sus CSV.
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))

# Modelos del estudio: familia, arquitectura y parámetros (miles de millones)
MODELOS = {
    "OLMo-2-0425-1B": dict(familia="OLMo", tipo="denso", total=1.5, activos=1.5, orden=0),
    "OLMo-2-1124-7B": dict(familia="OLMo", tipo="denso", total=7.3, activos=7.3, orden=1),
    "OLMoE-1B-7B-0125": dict(familia="OLMo", tipo="MoE", total=6.9, activos=1.3, orden=2),
    "Qwen3-4B-Base": dict(familia="Qwen3", tipo="denso", total=4.0, activos=4.0, orden=3),
    "Qwen3-30B-A3B-Base": dict(familia="Qwen3", tipo="MoE", total=30.5, activos=3.3, orden=4),
}
# Parejas para aislar la arquitectura: (MoE, denso emparejado, en qué se empareja)
PAREJAS = [("OLMoE-1B-7B-0125", "OLMo-2-0425-1B", "parámetros activos"),
           ("OLMoE-1B-7B-0125", "OLMo-2-1124-7B", "parámetros totales"),
           ("Qwen3-30B-A3B-Base", "Qwen3-4B-Base", "parámetros activos")]
GRUPO = {8: 128, 4: 64, 3: 64, 2: 32}           # celdas de la grilla (bits -> tamaño de grupo)
CELDAS = ["bf16", "w8-group128-asym", "w4-group64-asym", "w3-group64-asym", "w2-group32-asym"]


# --------------------------------------------------------------------------- tamaños
def bits_efectivos(bits: int, group_size=None, convenio: str = "guardado") -> float:
    """Bits por peso incluyendo los metadatos de cada grupo.

    Args:
        bits: Bits de los enteros.
        group_size: Tamaño de grupo, o None (por canal / por tensor: sobrecosto despreciable).
        convenio: ``"guardado"`` = como se guardan los checkpoints (escala fp16 + zero-point
            uint8: b + 24/g); ``"grilla"`` = el del PDF de la grilla (escala fp16 + zero-point
            de b bits: b + (16+b)/g); ``"bf16"`` = el de ``est_size_GB`` de quantize_rtn.py
            (escala y zero-point en bf16: b + 32/g).

    Returns:
        Bits efectivos por peso.

    Raises:
        ValueError: Si el convenio no existe.
    """
    if bits >= 16:
        return 16.0
    if not group_size:
        return float(bits)
    extra = {"guardado": 24, "grilla": 16 + bits, "bf16": 32}
    if convenio not in extra:
        raise ValueError(convenio)
    return bits + extra[convenio] / group_size


def tamano_gb(fila: dict, convenio: str = "guardado") -> float:
    """Tamaño de los pesos del modelo (GB) para una fila de la grilla RTN.

    Los pesos cuantizados cuentan ``bits_efectivos``; el resto (embeddings, normas, lm_head,
    router y lo excluido) cuenta 16 bits.

    Args:
        fila: Fila de un ``results/<modelo>.jsonl`` (con ``per_category`` y ``total_params_B``).
        convenio: Ver :func:`bits_efectivos`.

    Returns:
        Tamaño en GB (10^9 bytes).
    """
    total = fila["total_params_B"] * 1e9
    q = sum(c.get("params_quantized_M", 0.0) for c in fila["per_category"].values()) * 1e6
    g = fila.get("group_size") if fila.get("granularity") == "group" else None
    bpw = bits_efectivos(fila["bits"], g, convenio)
    return (q * bpw + (total - q) * 16) / 8 / 1e9


# --------------------------------------------------------------------------- grilla RTN
def cargar_ppl_rtn(carpeta: str) -> pd.DataFrame:
    """Lee la grilla RTN de perplejidad en C4-en (un .jsonl por modelo).

    Args:
        carpeta: Carpeta con los ``<modelo>.jsonl`` de quantize_rtn.py.

    Returns:
        DataFrame con una fila por (modelo, configuración): modelo, familia, tipo, label,
        bits, granularidad, grupo, ablación (router / exclusiones), ppl, nll, bpb,
        ``window_nll`` (arreglo), tamaño en GB y bits efectivos.
    """
    filas = []
    for p in sorted(glob.glob(os.path.join(carpeta, "*.jsonl"))):
        for linea in open(p):
            if not linea.strip():
                continue
            r = json.loads(linea)
            nombre = r["model"].rstrip("/").split("/")[-1]
            abl = ("router cuantizado" if r.get("quantize_router") else "") + \
                  ("".join(f" sin {x}" for x in r.get("exclude") or []))
            g = r["group_size"] if r["granularity"] == "group" and r["bits"] < 16 else None
            filas.append({
                "modelo": nombre, **{k: MODELOS.get(nombre, {}).get(k) for k in ("familia", "tipo", "orden")},
                "label": r["label"], "bits": r["bits"],
                "granularidad": "bf16" if r["bits"] >= 16 else r["granularity"], "grupo": g,
                "ablacion": abl.strip() or "-", "ppl": r["ppl"], "nll": r["nll"], "bpb": r["bpb"],
                "window_nll": np.asarray(r["window_nll"], dtype=float), "n_ventanas": r["n_windows"],
                "tamano_gb": tamano_gb(r), "bits_efectivos": bits_efectivos(r["bits"], g),
                "gpu": r.get("gpu"), "segundos_eval": r.get("time_s", {}).get("eval"),
            })
    return pd.DataFrame(filas).sort_values(["orden", "bits", "granularidad", "grupo"], ascending=[True, False, True, True],
                                           na_position="first").reset_index(drop=True)


def ic_delta_nll(ref, q, B: int = 10000, nivel: float = 95.0, semilla: int = 0) -> dict:
    """IC bootstrap pareado (por ventana) del cambio de NLL media y del cociente de perplejidad.

    Las ventanas son las mismas en todas las configuraciones de un modelo (mismo texto, mismo
    tokenizador), así que se remuestrean los mismos índices en la referencia y en el cuantizado.

    Args:
        ref: NLL media por ventana de la referencia (bf16).
        q: NLL media por ventana de la configuración cuantizada.
        B: Réplicas bootstrap.
        nivel: Nivel de confianza en porcentaje.
        semilla: Semilla del generador.

    Returns:
        ``{"delta", "delta_inf", "delta_sup", "cociente_ppl", "cociente_inf", "cociente_sup"}``
        con ``cociente_ppl = exp(delta) = ppl_q / ppl_ref``.

    Raises:
        ValueError: Si las longitudes no coinciden.
    """
    ref, q = np.asarray(ref, float), np.asarray(q, float)
    if ref.shape != q.shape:
        raise ValueError(f"ventanas distintas: {ref.shape} vs {q.shape}")
    d = q - ref
    rng = np.random.default_rng(semilla)
    reps = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    a = (100 - nivel) / 2
    lo, hi = np.percentile(reps, [a, 100 - a])
    return {"delta": float(d.mean()), "delta_inf": float(lo), "delta_sup": float(hi),
            "cociente_ppl": float(np.exp(d.mean())), "cociente_inf": float(np.exp(lo)),
            "cociente_sup": float(np.exp(hi))}


def deltas_vs_bf16(df: pd.DataFrame, B: int = 2000) -> pd.DataFrame:
    """Añade a cada fila su cambio respecto a la bf16 del mismo modelo, con IC bootstrap.

    Args:
        df: Salida de :func:`cargar_ppl_rtn` (o de :func:`cargar_ppl_eval` con ``window_nll``).
        B: Réplicas bootstrap por fila.

    Returns:
        Copia de ``df`` con ``delta_bpb``, ``delta_bpb_rel`` (fracción del bpb de bf16),
        ``cociente_ppl`` y su IC (``cociente_inf``, ``cociente_sup``).
    """
    out = []
    for m, g in df.groupby("modelo", sort=False):
        base = g[g.bits >= 16]
        if "ablacion" in g:
            base = base[base.ablacion == "-"]
        if "metodo" in g:
            base = base[base.metodo == "bf16"]
        if base.empty:
            continue
        b = base.iloc[0]
        for _, r in g.iterrows():
            ic = ic_delta_nll(b.window_nll, r.window_nll, B=B) if len(r.window_nll) == len(b.window_nll) else {}
            out.append({**r.to_dict(), "delta_bpb": r.bpb - b.bpb, "delta_bpb_rel": (r.bpb - b.bpb) / b.bpb,
                        "cociente_ppl": ic.get("cociente_ppl"), "cociente_inf": ic.get("cociente_inf"),
                        "cociente_sup": ic.get("cociente_sup")})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- pase de evaluación
PATRON_CARPETA = re.compile(r"^(?P<modelo>.+?)_(?P<metodo>bf16|rtn|gptq)(?:_w(?P<bits>\d+)g(?P<grupo>\d+))?"
                            r"(?:_(?P<calib>(?!s\d+$)[a-z0-9]+))?(?:_s(?P<semilla>\d+))?$")


def parse_carpeta(nombre: str) -> dict:
    """Interpreta el nombre de una carpeta de configuración.

    Args:
        nombre: P. ej. ``Qwen3-4B-Base_gptq_w4g64_c4es_s1`` o ``OLMoE-1B-7B-0125_bf16``.

    Returns:
        ``{"modelo", "metodo", "bits", "grupo", "calib", "semilla", "config"}``; ``config`` es
        una etiqueta corta (``bf16``, ``rtn w4g64``, ``gptq w4g64 s1``, ``gptq w4g64 c4es s0``).
        Diccionario vacío si el nombre no tiene esa forma.
    """
    m = PATRON_CARPETA.match(nombre)
    if not m:
        return {}
    d = m.groupdict()
    bits = int(d["bits"]) if d["bits"] else 16
    calib = d["calib"] or ("pile" if d["metodo"] == "gptq" else None)
    sem = int(d["semilla"]) if d["semilla"] else None
    if d["metodo"] == "bf16":
        cfg = "bf16"
    else:
        cfg = f"{d['metodo']} w{bits}g{d['grupo']}" + (f" {calib}" if calib not in (None, "pile") else "") + \
              (f" s{sem}" if sem is not None else "")
    return {"modelo": d["modelo"], "metodo": d["metodo"], "bits": bits,
            "grupo": int(d["grupo"]) if d["grupo"] else None, "calib": calib, "semilla": sem, "config": cfg}


def buscar_configuraciones(carpeta_eval: str) -> pd.DataFrame:
    """Inventario de las carpetas de resultados del pase de evaluación.

    Args:
        carpeta_eval: Carpeta con una subcarpeta por configuración.

    Returns:
        DataFrame con una fila por archivo de resultados: carpeta, datos de
        :func:`parse_carpeta`, ``tipo`` (``eval``, ``ppl`` o ``rutas``), ``archivo`` y, para
        ``eval``, ``grupo`` (nombre sin el lote) y ``lote``.
    """
    filas = []
    for c in sorted(glob.glob(os.path.join(carpeta_eval, "*"))):
        info = parse_carpeta(os.path.basename(c))
        if not info or not os.path.isdir(c):
            continue
        for f in sorted(os.listdir(c)):
            fila = {"carpeta": c, **info, "archivo": os.path.join(c, f)}
            m = re.match(r"^(eval_.+)_bs(\d+)((?:_limit[\d.]+)?)_samples\.jsonl\.gz$", f)
            if m:
                filas.append({**fila, "tipo": "eval", "grupo": m.group(1) + m.group(3), "lote": int(m.group(2))})
            elif re.match(r"^ppl_.+\.json$", f):
                filas.append({**fila, "tipo": "ppl"})
            elif re.match(r"^rutas_.+_resumen\.json$", f):
                filas.append({**fila, "tipo": "rutas"})
    return pd.DataFrame(filas)


def correr_comparaciones(carpeta_eval: str, salida: str, boot: int = 10000, extra=None, verbose=False) -> list:
    """Lanza comparar.py por modelo y grupo de tareas: bf16 contra todas las demás configuraciones.

    La referencia es la corrida bf16 con el lote principal (el mayor); la bf16 con el otro
    lote entra como una configuración más (``ruido``). Solo se comparan corridas con el mismo
    lote que la referencia, más el ruido.

    Args:
        carpeta_eval: Carpeta con las configuraciones.
        salida: Carpeta donde se escriben ``<Modelo>__<grupo>.csv`` y ``..._idioma.csv``.
        boot: Réplicas bootstrap de comparar.py.
        extra: Argumentos adicionales para comparar.py (p. ej. ``["--by", "subject_category"]``).
        verbose: Imprimir la salida de comparar.py.

    Returns:
        Lista de prefijos escritos (sin extensión).

    Raises:
        RuntimeError: Si comparar.py falla.
    """
    inv = buscar_configuraciones(carpeta_eval)
    if inv.empty:
        return []
    os.makedirs(salida, exist_ok=True)
    escritos = []
    ev = inv[inv.tipo == "eval"]
    for (modelo, grupo), g in ev.groupby(["modelo", "grupo"]):
        ref = g[g.metodo == "bf16"]
        if ref.empty:
            continue
        lote_ref = int(ref.lote.max())
        ref_f = ref[ref.lote == lote_ref].archivo.iloc[0]
        quant = list(g[(g.metodo != "bf16") & (g.lote == lote_ref)].archivo) + list(ref[ref.lote != lote_ref].archivo)
        if not quant:
            continue
        pref = os.path.join(salida, f"{modelo}__{grupo}")
        cmd = [sys.executable, os.path.join(AQUI, "comparar.py"), "--ref", ref_f, "--quant", *quant,
               "--out", pref, "--boot", str(boot)] + list(extra or [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"comparar.py falló en {modelo} {grupo}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        if verbose:
            print(r.stdout)
        # rutas relativas en el .json de comparar.py (no dependen de la máquina): eval/<config>/<archivo>
        base = os.path.dirname(os.path.abspath(carpeta_eval))
        with open(pref + ".json") as fh:
            info = json.load(fh)
        info["ref"] = os.path.relpath(os.path.abspath(info["ref"]), base)
        info["quant"] = [os.path.relpath(os.path.abspath(q), base) for q in info["quant"]]
        with open(pref + ".json", "w") as fh:
            json.dump(info, fh, indent=1)
        escritos.append(pref)
    return escritos


def _etiqueta_run(run: str, lote_ruido=None) -> dict:
    """Configuración de una columna ``run`` de comparar.py (nombre de carpeta, o carpeta/archivo).

    Args:
        run: Valor de la columna ``run``.
        lote_ruido: Lote de la corrida bf16 repetida, si se conoce (comparar.py etiqueta
            esa corrida solo con el nombre de la carpeta).

    Returns:
        Datos de :func:`parse_carpeta` más ``ruido`` (True si es la bf16 con otro lote).
    """
    carpeta = run.split("/")[0]
    info = parse_carpeta(carpeta)
    ruido = info.get("metodo") == "bf16"
    if ruido:
        m = re.search(r"_bs(\d+)", run)
        lote = m.group(1) if m else (lote_ruido or "?")
        info = {**info, "config": f"ruido (bf16, lote {lote})"}
    return {**info, "ruido": ruido}


def _lote_ruido(prefijo: str):
    """Lote de la corrida bf16 que comparar.py recibió como --quant (de ``<prefijo>.json``)."""
    try:
        quant = json.load(open(prefijo + ".json"))["quant"]
    except (OSError, ValueError, KeyError):
        return None
    for q in quant:
        if parse_carpeta(os.path.basename(os.path.dirname(q))).get("metodo") == "bf16":
            m = re.search(r"_bs(\d+)", os.path.basename(q))
            return m.group(1) if m else None
    return None


def cargar_comparaciones(salida: str, sufijo: str = "") -> pd.DataFrame:
    """Junta los CSV de comparar.py escritos por :func:`correr_comparaciones`.

    Args:
        salida: Carpeta de las comparaciones.
        sufijo: ``""`` para las tablas por benchmark e idioma, ``"_idioma"`` para es - en.

    Returns:
        DataFrame con las columnas de comparar.py más modelo, grupo, config, metodo, bits,
        calib, semilla y ruido.
    """
    partes = []
    for p in sorted(glob.glob(os.path.join(salida, f"*__*{sufijo}.csv"))):
        base = os.path.basename(p)[: -len(sufijo + ".csv")]
        if not sufijo and base.endswith("_idioma"):
            continue
        modelo, grupo = base.split("__", 1)
        df = pd.read_csv(p)
        if df.empty:
            continue
        lote = _lote_ruido(os.path.join(salida, f"{modelo}__{grupo}"))
        info = pd.DataFrame([_etiqueta_run(r, lote) for r in df["run"]]).drop(columns=["modelo"], errors="ignore")
        partes.append(pd.concat([df.assign(modelo=modelo, grupo=grupo), info], axis=1))
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


def cargar_ppl_eval(carpeta_eval: str) -> pd.DataFrame:
    """Perplejidades medidas en el pase de evaluación (``ppl_<corpus>_*.json``).

    Args:
        carpeta_eval: Carpeta con las configuraciones.

    Returns:
        DataFrame con modelo, config, corpus, ppl, nll, bpb, ``window_nll`` y la GPU.
    """
    inv = buscar_configuraciones(carpeta_eval)
    if inv.empty:
        return pd.DataFrame()
    filas = []
    for _, r in inv[inv.tipo == "ppl"].iterrows():
        j = json.load(open(r.archivo))
        filas.append({"modelo": r.modelo, "config": r.config, "metodo": r.metodo, "bits": r.bits,
                      "calib": r.calib, "semilla": r.semilla, "corpus": j["corpus"], "ppl": j["ppl"],
                      "nll": j["nll"], "bpb": j["bpb"], "window_nll": np.asarray(j["window_nll"]),
                      "gpu": j.get("entorno", {}).get("gpu")})
    return pd.DataFrame(filas)


def cargar_rutas(carpeta_eval: str) -> pd.DataFrame:
    """Tasa de cambio de expertos por capa (``rutas_*_resumen.json``).

    Args:
        carpeta_eval: Carpeta con las configuraciones.

    Returns:
        DataFrame con una fila por (modelo, config, corpus, lote, capa) y las métricas de
        enrutamiento.py: tasa_cambio, tasa_cambio_top1, jaccard y solape.
    """
    inv = buscar_configuraciones(carpeta_eval)
    if inv.empty:
        return pd.DataFrame()
    filas = []
    for _, r in inv[inv.tipo == "rutas"].iterrows():
        m = re.match(r"^rutas_(.+?)_\d+x\d+_bs(\d+)_resumen\.json$", os.path.basename(r.archivo))
        j = json.load(open(r.archivo))
        cfg = r.config if r.metodo != "bf16" else f"ruido (bf16, lote {m.group(2)})"
        for f in j["por_capa"]:
            filas.append({"modelo": r.modelo, "config": cfg, "metodo": r.metodo, "bits": r.bits,
                          "corpus": m.group(1), "lote": int(m.group(2)), **f})
    return pd.DataFrame(filas)
