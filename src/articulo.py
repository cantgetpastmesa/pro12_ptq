"""Cifras, tablas y figuras del artículo (LaTeX) a partir de los resultados del notebook 04.

El artículo (``proyecto_NLP/main.tex``) no copia a mano ninguna cifra del pase de evaluación:
lee ``generado/cifras.tex`` (macros ``\\defcifra{nombre}{valor}``), ``generado/<tabla>.tex`` y
``figuras/<figura>.pdf``, que escribe este módulo. Lo llama la última celda de
``notebooks/04_analisis_resultados.ipynb``::

    import articulo
    articulo.generar(SALIDA / "articulo", comp=comp, idi=idi, ppl_eval=ppl_eval, rutas=rutas,
                     tablas=TAB, figuras=FIG, carpeta_eval=CARPETA_EVAL)

Todo lo que falte (p. ej. configuraciones del 30B que no alcanzaron a correr) se omite: la
tabla sale sin esa fila y la cifra correspondiente no se define, de modo que el PDF la marca en
rojo. Los números van con coma decimal, como en el resto del artículo.
"""
import glob
import os
import shutil

import numpy as np
import pandas as pd

import analisis as A

CORTO = {"OLMo-2-0425-1B": "OLMo-2 1B", "OLMo-2-1124-7B": "OLMo-2 7B", "OLMoE-1B-7B-0125": "OLMoE",
         "Qwen3-4B-Base": "Qwen3-4B", "Qwen3-30B-A3B-Base": "Qwen3-30B-A3B"}
ORDEN_MODELOS = list(A.MODELOS)
BENCH = [("global_mmlu", "Global-MMLU"), ("belebele", "Belebele"), ("mgsm", "MGSM")]
# Configuraciones de la grilla principal, en el orden de las tablas: (metodo, bits)
CONFIGS = [("rtn", 8), ("rtn", 4), ("rtn", 3), ("rtn", 2), ("gptq", 8), ("gptq", 4), ("gptq", 3), ("gptq", 2)]
FIGURAS = ["computo", "p1_bits_vs_bpb", "p3_moe_vs_denso", "p4_granularidad", "p2_tareas", "idioma_es_menos_en",
           "e_rutas_por_capa"]
QWEN = ["Qwen3-4B-Base", "Qwen3-30B-A3B-Base"]
MOE = ["OLMoE-1B-7B-0125", "Qwen3-30B-A3B-Base"]


# --------------------------------------------------------------------------- formato
def num(x, dec=1, signo=False):
    """Número con coma decimal para LaTeX (``$-$`` para el signo menos); ``--`` si falta."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}"
    s = s.replace(".", "{,}")
    return s.replace("-", "$-$") if s.startswith("-") or "-" in s else s


def pp(x, dec=1, signo=True):
    """Fracción -> puntos porcentuales con signo (0.012 -> +1,2)."""
    return num(None if x is None else 100 * x, dec, signo)


def pct(x, dec=1, signo=False):
    """Fracción -> porcentaje con el símbolo (0.012 -> 1,2\\,\\%)."""
    s = pp(x, dec, signo)
    return s if s == "--" else s + "\\,\\%"


def celda(bits, metodo):
    """Etiqueta LaTeX de una celda de la grilla (``RTN \\wb{4}{64}``)."""
    return f"{metodo.upper()} \\wb{{{bits}}}{{{A.GRUPO[bits]}}}"


def bench_de(nombre):
    """Clave corta de un benchmark de comparar.py (``global_mmlu_full`` -> ``global_mmlu``)."""
    for k, _ in BENCH:
        if str(nombre).startswith(k):
            return k
    return None


def escribir_tabla(carpeta, nombre, cabecera, filas, columnas, notas=None):
    """Escribe un ``tabular`` con booktabs.

    Args:
        carpeta: Carpeta ``generado/``.
        nombre: Nombre del archivo sin extensión.
        cabecera: Líneas de cabecera ya en LaTeX (sin ``\\\\``).
        filas: Lista de filas (listas de celdas en LaTeX) o de cadenas ``"\\midrule"``.
        columnas: Especificación de columnas (``"@{}llrr@{}"``).
        notas: Comentario opcional al principio del archivo.
    """
    lineas = [f"% generado por src/articulo.py; no editar a mano. {notas or ''}".rstrip(),
              f"\\begin{{tabular}}{{{columnas}}}", "\\toprule"]
    lineas += [c + " \\\\" for c in cabecera] + ["\\midrule"]
    for f in filas:
        lineas.append(f if isinstance(f, str) else " & ".join(f) + " \\\\")
    lineas += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(carpeta, nombre + ".tex"), "w") as fh:
        fh.write("\n".join(lineas))


def sin_midrule_final(filas):
    """Quita un ``\\midrule`` al final de la lista de filas."""
    while filas and filas[-1] == "\\midrule":
        filas.pop()
    return filas


# --------------------------------------------------------------------------- selección
def principal(d):
    """Filas de la grilla principal: RTN y GPTQ s0 con calibración Pile (sin ruido ni ítem D)."""
    if d.empty:
        return d
    return d[(~d.ruido) & ((d.metodo == "rtn") | ((d.metodo == "gptq") & (d.semilla == 0) & (d.calib == "pile")))]


def fila_de(d, modelo, metodo, bits, bench, lang=None):
    """La fila de ``d`` de una configuración y benchmark (o ``None``)."""
    m = (d.modelo == modelo) & (d.metodo == metodo) & (d.bits == bits) & (d.benchmark.map(bench_de) == bench)
    if lang is not None:
        m &= d.lang == lang
    r = d[m]
    return None if r.empty else r.iloc[0]


# --------------------------------------------------------------------------- tablas
def tabla_exactitud(comp, carpeta):
    """Exactitud de la bf16 (%) y cambio de cada configuración (pp), en / es por tarea."""
    p = principal(comp)
    benches = [(k, t) for k, t in BENCH if (p.benchmark.map(bench_de) == k).any()]
    cab = ["Modelo & Configuración & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in benches),
           " & & " + " & ".join("en & es" for _ in benches)]
    filas = []
    for m in [x for x in ORDEN_MODELOS if x in set(p.modelo)]:
        bloque = []
        # bf16: acc_ref de cualquier comparación del modelo
        celdas = []
        for k, _ in benches:
            for lang in ("en", "es"):
                r = comp[(comp.modelo == m) & (comp.benchmark.map(bench_de) == k) & (comp.lang == lang)]
                celdas.append(num(100 * r.acc_ref.iloc[0], 1) if not r.empty else "--")
        bloque.append(["bf16 (exactitud, \\%)"] + celdas)
        for metodo, bits in CONFIGS:
            celdas, hay = [], False
            for k, _ in benches:
                for lang in ("en", "es"):
                    r = fila_de(p, m, metodo, bits, k, lang)
                    if r is None:
                        celdas.append("--")
                        continue
                    hay = True
                    sig = "$^\\ast$" if pd.notna(r.mcnemar_p_holm) and r.mcnemar_p_holm < 0.05 else ""
                    celdas.append(pp(r.delta_acc) + sig)
            if hay:
                bloque.append([celda(bits, metodo)] + celdas)
        bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
        filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_exactitud", cab, sin_midrule_final(filas), "@{}ll" + "rr" * len(benches) + "@{}")


def tabla_primera_perdida(comp, carpeta):
    """Mayor número de bits con una caída significativa (McNemar-Holm < 0,05), por tarea e idioma."""
    p = principal(comp)
    sig = p[(p.mcnemar_p_holm < 0.05) & (p.delta_acc < 0)]
    benches = [(k, t) for k, t in BENCH if (p.benchmark.map(bench_de) == k).any()]
    cab = ["Modelo & Método & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in benches),
           " & & " + " & ".join("en & es" for _ in benches)]
    filas = []
    for m in [x for x in ORDEN_MODELOS if x in set(p.modelo)]:
        for i, metodo in enumerate(("rtn", "gptq")):
            if not ((p.modelo == m) & (p.metodo == metodo)).any():
                continue
            celdas = []
            for k, _ in benches:
                for lang in ("en", "es"):
                    s = sig[(sig.modelo == m) & (sig.metodo == metodo) & (sig.benchmark.map(bench_de) == k)
                            & (sig.lang == lang)]
                    celdas.append(str(int(s.bits.max())) if not s.empty else "--")
            filas.append([CORTO[m] if i == 0 else "", metodo.upper()] + celdas)
    escribir_tabla(carpeta, "tabla_primera_perdida", cab, filas, "@{}ll" + "cc" * len(benches) + "@{}")


def tabla_idioma(idi, carpeta, modelos=QWEN):
    """Brecha es - en (pp) del cambio de exactitud y de la tasa de flips, Qwen3."""
    if idi.empty:
        return
    p = principal(idi)
    p = p[p.modelo.isin(modelos)]
    benches = [(k, t) for k, t in BENCH if (p.benchmark.map(bench_de) == k).any()]
    cab = ["Modelo & Configuración & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in benches),
           " & & " + " & ".join("$G_\\Delta$ & $G_F$" for _ in benches)]

    def marca(v, lo, hi):
        """Valor en pp con una daga si su IC 95 % excluye el cero."""
        if pd.isna(v):
            return "--"
        return pp(v) + ("$^\\dagger$" if (pd.notna(lo) and lo > 0) or (pd.notna(hi) and hi < 0) else "")
    filas = []
    for m in [x for x in modelos if x in set(p.modelo)]:
        bloque = []
        for metodo, bits in CONFIGS:
            celdas, hay = [], False
            for k, _ in benches:
                r = fila_de(p, m, metodo, bits, k)
                if r is None:
                    celdas += ["--", "--"]
                    continue
                hay = True
                celdas.append(marca(r.dif_delta_acc, r.dif_delta_acc_ic_inf, r.dif_delta_acc_ic_sup))
                celdas.append(marca(r.get("dif_flips"), r.get("dif_flips_ic_inf"), r.get("dif_flips_ic_sup")))
            if hay:
                bloque.append([celda(bits, metodo)] + celdas)
        if bloque:
            bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
            filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_idioma", cab, sin_midrule_final(filas), "@{}ll" + "rr" * len(benches) + "@{}")


def ppl_relativa(ppl_eval):
    """Aumento relativo de bpb frente a la bf16 del mismo modelo y corpus (pase de evaluación)."""
    if ppl_eval.empty:
        return pd.DataFrame()
    filas = []
    for (m, corpus), g in ppl_eval.groupby(["modelo", "corpus"]):
        ref = g[g.metodo == "bf16"]
        if ref.empty:
            continue
        for _, r in g[g.metodo != "bf16"].iterrows():
            filas.append({"modelo": m, "corpus": corpus, "metodo": r.metodo, "bits": r.bits, "calib": r.calib,
                          "semilla": r.semilla, "rel": (r.bpb - ref.bpb.iloc[0]) / ref.bpb.iloc[0]})
    return pd.DataFrame(filas)


def rtn_c4en_de_grilla(tablas):
    """Aumento relativo de bpb en C4-en de las celdas RTN, de la grilla (``p1_bpb_celdas_grilla.csv``).

    El pase de evaluación no repite la perplejidad C4-en de RTN (ya está en la grilla, mismo
    protocolo); sí mide C4-es en Qwen3.
    """
    f = os.path.join(str(tablas), "p1_bpb_celdas_grilla.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    t = pd.read_csv(f).set_index("celda")
    filas = []
    for m in ORDEN_MODELOS:
        col = f"{m} Δrel"
        if col not in t:
            continue
        for bits in (8, 4, 3, 2):
            lab = f"w{bits}-group{A.GRUPO[bits]}-asym"
            if lab in t.index:
                filas.append({"modelo": m, "corpus": "c4-en", "metodo": "rtn", "bits": bits, "calib": None,
                              "semilla": None, "rel": t.loc[lab, col]})
    return pd.DataFrame(filas)


def tabla_ppl_idioma(ppl_eval, carpeta, tablas=None):
    """Aumento relativo de bpb en C4-en y mC4-es (Qwen3) y su diferencia."""
    rel = ppl_relativa(ppl_eval)
    if tablas is not None and not rel.empty:
        g = rtn_c4en_de_grilla(tablas)
        ya = rel[(rel.metodo == "rtn") & (rel.corpus == "c4-en")]
        if ya.empty and not g.empty:
            rel = pd.concat([rel, g], ignore_index=True)
    if rel.empty or not {"c4-en", "c4-es"} <= set(rel.corpus):
        return None
    rel = rel[(rel.metodo == "rtn") | ((rel.semilla == 0) & (rel.calib == "pile"))]
    cab = ["Modelo & Config. & C4 (en) & mC4 (es) & es$-$en (pp)"]
    filas, difs = [], []
    for m in [x for x in QWEN if x in set(rel.modelo)]:
        bloque = []
        for metodo, bits in CONFIGS:
            g = rel[(rel.modelo == m) & (rel.metodo == metodo) & (rel.bits == bits)].set_index("corpus").rel
            if not {"c4-en", "c4-es"} <= set(g.index):
                continue
            difs.append({"modelo": m, "metodo": metodo, "bits": bits, "en": g["c4-en"], "es": g["c4-es"]})
            bloque.append([celda(bits, metodo), pct(g["c4-en"], 1, True), pct(g["c4-es"], 1, True),
                           pp(g["c4-es"] - g["c4-en"])])
        if bloque:
            bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
            filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_ppl_idioma", cab, sin_midrule_final(filas), "@{}llrrr@{}")
    return pd.DataFrame(difs)


def ppl_calibracion(ppl_eval):
    """Ítem D: aumento relativo de bpb (C4-en, mC4-es) de Qwen3-4B GPTQ w4 por calibración y semilla."""
    rel = ppl_relativa(ppl_eval)
    if rel.empty:
        return rel
    return rel[(rel.modelo == "Qwen3-4B-Base") & (rel.metodo == "gptq") & (rel.bits == 4)]


def tabla_calibracion(idi, carpeta, ppl_eval=None):
    """Ítem D: brecha es - en de Qwen3-4B GPTQ w4 por calibración (media ± d.e. sobre semillas).

    Si hay perplejidades, añade el aumento relativo de bpb en C4 (en) y mC4 (es).
    """
    if idi.empty:
        return None
    pc = ppl_calibracion(ppl_eval) if ppl_eval is not None and not ppl_eval.empty else pd.DataFrame()
    d = idi[(idi.modelo == "Qwen3-4B-Base") & (idi.bits == 4) & ~idi.ruido]
    d = d.assign(b=d.benchmark.map(bench_de))
    d = d[d.b.isin(["global_mmlu", "belebele"])]
    nombres = {"pile": "GPTQ, Pile", "c4en": "GPTQ, C4 (en)", "c4es": "GPTQ, mC4 (es)"}
    benches = [(k, t) for k, t in BENCH if k in set(d.b)]
    if d[d.metodo == "gptq"].calib.nunique() < 2:
        return None
    con_ppl = not pc.empty
    cab = ["Calibración & $n$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t}}}" for _, t in benches)
           + (" & \\multicolumn{2}{c}{Bits por byte}" if con_ppl else ""),
           " & & " + " & ".join("$G_\\Delta$ & $G_F$" for _ in benches) + (" & en & es" if con_ppl else "")]

    def ms_pct(x):
        """Media ± desviación estándar de una serie de fracciones, en porcentaje."""
        x = x.dropna()
        if x.empty:
            return "--"
        return pct(x.mean(), 2, True) + ("" if len(x) < 2 else f" $\\pm$ {pp(x.std(), 2, False)}")

    def ms(x):
        """Media ± desviación estándar de una serie de fracciones, en puntos porcentuales."""
        x = x.dropna()
        if x.empty:
            return "--"
        return pp(x.mean()) + ("" if len(x) < 2 else f" $\\pm$ {pp(x.std(), 1, False)}")
    filas, res = [], []
    for clave, etiqueta, sel in ([("rtn", "RTN (sin datos)", d.metodo == "rtn")] +
                                 [(c, nombres[c], (d.metodo == "gptq") & (d.calib == c)) for c in nombres]):
        g = d[sel]
        if g.empty:
            continue
        celdas = []
        for k, _ in benches:
            h = g[g.b == k]
            celdas += [ms(h.dif_delta_acc), ms(h.dif_flips)]
            res.append({"calib": clave, "bench": k, "n": h.semilla.nunique() if clave != "rtn" else 1,
                        "dif_acc": h.dif_delta_acc.mean(), "dif_acc_de": h.dif_delta_acc.std(),
                        "dif_flips": h.dif_flips.mean(), "dif_flips_de": h.dif_flips.std()})
        n = g.semilla.nunique() if clave != "rtn" else 1
        if con_ppl:
            if clave == "rtn":
                celdas += ["--", "--"]
            else:
                h = pc[pc.calib == clave]
                for corpus in ("c4-en", "c4-es"):
                    x = h[h.corpus == corpus].rel
                    celdas.append(ms_pct(x))
                    res.append({"calib": clave, "bench": "ppl:" + corpus, "n": len(x), "dif_acc": x.mean(),
                                "dif_acc_de": x.std(), "dif_flips": np.nan, "dif_flips_de": np.nan})
        filas.append([etiqueta, str(n)] + celdas)
    escribir_tabla(carpeta, "tabla_calibracion", cab, filas,
                   "@{}lc" + "rr" * len(benches) + ("rr" if con_ppl else "") + "@{}")
    return pd.DataFrame(res)


def resumen_rutas(rutas):
    """Tasa media de cambio (sobre capas) por modelo, corpus y configuración."""
    if rutas.empty:
        return pd.DataFrame()
    return rutas.groupby(["modelo", "corpus", "config", "metodo", "bits"]).agg(
        tasa=("tasa_cambio", "mean"), top1=("tasa_cambio_top1", "mean"), jaccard=("jaccard", "mean"),
        capa_max=("tasa_cambio", lambda s: int(rutas.loc[s.idxmax(), "capa"]))).reset_index()


def tabla_rutas(rutas, carpeta):
    """Tasa media de cambio de expertos (%) en C4 (en) y mC4 (es), MoE."""
    r = resumen_rutas(rutas)
    if r.empty:
        return r
    corpus = [c for c in ("c4-en", "c4-es") if c in set(r.corpus)]
    cab = ["Modelo & Configuración & " + " & ".join({"c4-en": "en", "c4-es": "es"}[c] for c in corpus)]
    filas = []
    for m in [x for x in MOE if x in set(r.modelo)]:
        g = r[r.modelo == m]
        bloque = []
        orden = [(f"{metodo} w{bits}g{A.GRUPO[bits]}" + (" s0" if metodo == "gptq" else ""), celda(bits, metodo))
                 for metodo, bits in CONFIGS]
        orden += [(c, "Ruido (bf16, otro lote)") for c in sorted(g.config.unique()) if c.startswith("ruido")]
        for cfg, etiqueta in orden:
            h = g[g.config == cfg].set_index("corpus").tasa
            if h.empty:
                continue
            bloque.append([etiqueta] + [pct(h.get(c, np.nan), 1) if c in h else "--" for c in corpus])
        if bloque:
            bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
            filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_rutas", cab, sin_midrule_final(filas), "@{}ll" + "r" * len(corpus) + "@{}")
    return r


def tabla_ruido(comp, carpeta):
    """Ruido de fondo: flips (%) y KL entre las dos corridas bf16, por modelo y tarea."""
    r = comp[comp.ruido] if not comp.empty else comp
    if r.empty:
        return r
    cab = ["Modelo & Tarea & Flips en & Flips es & KL en & KL es"]
    filas = []
    for m in [x for x in ORDEN_MODELOS if x in set(r.modelo)]:
        g = r[r.modelo == m]
        bloque = []
        for k, t in BENCH:
            h = g[g.benchmark.map(bench_de) == k].set_index("lang")
            if h.empty:
                continue
            fl = [pct(h.flips_tasa.get(l), 2) if l in h.index else "--" for l in ("en", "es")]
            kl = [(f"{h.kl_media.get(l):.1e}".replace(".", "{,}") if l in h.index and pd.notna(h.kl_media.get(l))
                   else "--") for l in ("en", "es")]
            bloque.append([t] + fl + kl)
        if bloque:
            bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
            filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_ruido", cab, sin_midrule_final(filas), "@{}llrrrr@{}")
    return r


def tabla_ablaciones(tablas, carpeta):
    """Ítem E: aumento relativo de bpb por ablación (de ``e_ablaciones_precision_mixta.csv``)."""
    f = os.path.join(tablas, "e_ablaciones_precision_mixta.csv")
    if not os.path.exists(f):
        return None
    t = pd.read_csv(f)
    cols = [c for c in ["todo (grilla)", "todo + router", "solo MLP/expertos", "solo atención"] if c in t]
    titulos = {"todo (grilla)": "Todo", "todo + router": "Todo + enrut.", "solo MLP/expertos": "Solo MLP/exp.",
               "solo atención": "Solo atención"}
    cab = ["Modelo & Celda & " + " & ".join(titulos[c] for c in cols)]
    filas = []
    for m in [x for x in ORDEN_MODELOS if x in set(t.modelo)]:
        g = t[t.modelo == m]
        bloque = []
        for lab, bits in (("w4-group64-asym", 4), ("w3-group64-asym", 3)):
            h = g[g.label == lab]
            if h.empty:
                continue
            bloque.append([f"\\wb{{{bits}}}{{64}}"] + [pct(h[c].iloc[0], 1, True) if pd.notna(h[c].iloc[0]) else "--"
                                                        for c in cols])
        if bloque:
            bloque[0] = [f"\\multirow{{{len(bloque)}}}{{*}}{{{CORTO[m]}}}"] + bloque[0]
            filas += [bloque[0]] + [[""] + b for b in bloque[1:]] + ["\\midrule"]
    escribir_tabla(carpeta, "tabla_ablaciones", cab, sin_midrule_final(filas), "@{}ll" + "r" * len(cols) + "@{}")
    return t


# --------------------------------------------------------------------------- cifras
def horas_evaluacion(carpeta_eval):
    """Horas de pared del pase de evaluación por máquina (de ``cola_eval_*.tsv``)."""
    res = {}
    for f in sorted(glob.glob(os.path.join(str(carpeta_eval), "cola_eval_*.tsv"))):
        maq = os.path.basename(f)[len("cola_eval_"):-4]
        t = pd.read_csv(f, sep="\t", header=None, names=["inicio", "fin", "carpeta", "piezas", "estado", "minutos"])
        t = t[t.estado == "ok"].copy()          # descarta la cabecera y las corridas fallidas
        t["minutos"] = pd.to_numeric(t.minutos, errors="coerce")
        gpus = np.where(t.carpeta.str.startswith("Qwen3-30B"), 2, 1)
        res[maq] = {"horas": t.minutos.sum() / 60, "gpu_horas": (t.minutos * gpus).sum() / 60}
    return res


def cifras(comp, idi, ppl_eval, rutas, tablas, carpeta_eval, difs_ppl, calib, ruido):
    """Calcula las cifras citadas en el texto. Devuelve ``{nombre: valor LaTeX}``."""
    c = {}
    p = principal(comp) if not comp.empty else comp

    # Costo del pase de evaluación
    h = horas_evaluacion(carpeta_eval)
    if h:
        partes = []
        for maq, v in h.items():
            gpu = maq          # cola_eval_<GPU>.tsv: L40, A40, ...
            partes.append(f"{num(v['gpu_horas'], 1)} GPU-horas ({gpu})")
        c["costo.evaluacion"] = " y ".join(partes)

    if not p.empty:
        # P1: magnitud por bits (opción múltiple + MGSM, ambos idiomas)
        frases = []
        for bits in (8, 4, 3, 2):
            for metodo in ("rtn", "gptq"):
                g = p[(p.bits == bits) & (p.metodo == metodo)]
                if g.empty:
                    continue
                c[f"p1.{metodo}{bits}.min"] = pp(g.delta_acc.min())
                c[f"p1.{metodo}{bits}.max"] = pp(g.delta_acc.max())
                c[f"p1.{metodo}{bits}.nsig"] = str(int(((g.mcnemar_p_holm < 0.05) & (g.delta_acc < 0)).sum()))
                c[f"p1.{metodo}{bits}.n"] = str(len(g))
                c[f"p1.{metodo}{bits}.flipsmax"] = pct(g.flips_tasa.max(), 1)
        g8 = p[p.bits == 8]
        if not g8.empty:
            frases.append(f"A 8 bits, el cambio de exactitud está entre {pp(g8.delta_acc.min())} y "
                          f"{pp(g8.delta_acc.max())} puntos y {int(((g8.mcnemar_p_holm < 0.05)).sum())} de "
                          f"{len(g8)} comparaciones son significativas.")
        for bits in (4, 3, 2):
            partes = []
            for metodo in ("rtn", "gptq"):
                g = p[(p.bits == bits) & (p.metodo == metodo)]
                if g.empty:
                    continue
                nsig = int(((g.mcnemar_p_holm < 0.05) & (g.delta_acc < 0)).sum())
                partes.append(f"{metodo.upper()} cambia la exactitud entre {pp(g.delta_acc.min())} y "
                              f"{pp(g.delta_acc.max())} puntos ({nsig} de {len(g)} caídas significativas)")
            if partes:
                frases.append(f"A {bits} bits, " + "; ".join(partes) + ".")
        # GPTQ frente a RTN: diferencia media de Δ en la misma celda
        dif = []
        for bits in (8, 4, 3, 2):
            a = p[(p.metodo == "rtn") & (p.bits == bits)].set_index(["modelo", "benchmark", "lang"]).delta_acc
            b = p[(p.metodo == "gptq") & (p.bits == bits)].set_index(["modelo", "benchmark", "lang"]).delta_acc
            j = (b - a).dropna()
            if len(j):
                c[f"p1.gptqmenosrtn{bits}"] = pp(j.mean())
                dif.append(f"{pp(j.mean())} a {bits} bits")
        if dif:
            frases.append("En promedio sobre modelos, tareas e idiomas, GPTQ cambia la exactitud frente a RTN en "
                          + ", ".join(dif) + " puntos.")
        # Semillas de calibración (GPTQ w4 s0, s1, s2, Pile)
        s = comp[(comp.metodo == "gptq") & (comp.bits == 4) & (comp.calib == "pile") & ~comp.ruido]
        de = s.groupby(["modelo", "benchmark", "lang"]).delta_acc.agg(["std", "count"])
        de = de[de["count"] >= 2]
        if not de.empty:
            c["semillas.demedia"] = pp(de["std"].mean(), 2, False)
            c["semillas.demax"] = pp(de["std"].max(), 2, False)
            frases.append(f"Entre las tres semillas de calibración de GPTQ a 4 bits, la desviación estándar del "
                          f"cambio de exactitud es en promedio de {pp(de['std'].mean(), 2, False)} puntos "
                          f"(máximo {pp(de['std'].max(), 2, False)}).")
        c["p1.texto"] = " ".join(frases)
        if "p1.gptqmenosrtn3" in c or "p1.gptqmenosrtn2" in c:
            c["resumen.gptq"] = ("Con la misma cuadrícula, GPTQ mejora el cambio de exactitud frente a RTN en "
                                 f"{c.get('p1.gptqmenosrtn3', '--')} puntos a 3 bits y "
                                 f"{c.get('p1.gptqmenosrtn2', '--')} a 2 bits en promedio.")

        # P2: tareas. Tasa media de flips y Δ medio por tarea y bits (en, RTN: todos los modelos la tienen)
        frases = []
        for k, t in BENCH:
            g = p[(p.benchmark.map(bench_de) == k) & (p.lang == "en") & (p.metodo == "rtn")]
            if g.empty:
                continue
            por_bits = g.groupby("bits").agg(d=("delta_acc", "mean"), f=("flips_tasa", "mean"))
            for bits, r in por_bits.iterrows():
                c[f"p2.{k}.{int(bits)}.delta"] = pp(r.d)
                c[f"p2.{k}.{int(bits)}.flips"] = pct(r.f, 1)
            if 4 in por_bits.index:
                frases.append(f"{t}: a 4 bits, cambio medio de {pp(por_bits.loc[4, 'd'])} puntos y "
                              f"{pct(por_bits.loc[4, 'f'], 1)} de flips"
                              + (f"; a 3 bits, {pp(por_bits.loc[3, 'd'])} y {pct(por_bits.loc[3, 'f'], 1)}"
                                 if 3 in por_bits.index else "") + ".")
        if frases:
            c["p2.texto"] = "Con RTN, en inglés y en promedio sobre los modelos: " + " ".join(frases)
        # Flips ocultos: Δ no significativo pero flips por encima del ruido
        if not ruido.empty:
            techo = ruido.groupby(["modelo", "benchmark", "lang"]).flips_ic_sup.max()
            q = p.join(techo.rename("techo"), on=["modelo", "benchmark", "lang"])
            ocultos = q[(q.mcnemar_p_holm >= 0.05) & (q.flips_ic_inf > q.techo)]
            c["p2.ocultos"] = str(len(ocultos))
            c["p2.texto"] = c.get("p2.texto", "") + (
                f" En {len(ocultos)} de {len(q)} comparaciones el cambio neto de exactitud no es significativo "
                f"pero la tasa de flips supera el ruido de fondo.")

        # P3: MoE frente a denso en las tareas (flips medios por pareja y bits)
        frases = []
        clave_p3 = {"OLMoE-1B-7B-0125": "olmoe", "OLMo-2-0425-1B": "olmo1b", "OLMo-2-1124-7B": "olmo7b",
                    "Qwen3-30B-A3B-Base": "qwen30b", "Qwen3-4B-Base": "qwen4b"}
        for moe, denso, crit in A.PAREJAS:
            partes = []
            for bits in (4, 3, 2):
                # RTN (ambos modelos la tienen completa), mismos benchmarks e idiomas en los dos
                a = p[(p.modelo == moe) & (p.bits == bits) & (p.metodo == "rtn")].set_index(["benchmark", "lang"])
                b = p[(p.modelo == denso) & (p.bits == bits) & (p.metodo == "rtn")].set_index(["benchmark", "lang"])
                comun = a.index.intersection(b.index)
                if len(comun) == 0:
                    continue
                fa, fb = a.loc[comun].flips_tasa.mean(), b.loc[comun].flips_tasa.mean()
                da, db = a.loc[comun].delta_acc.mean(), b.loc[comun].delta_acc.mean()
                k = f"p3.{clave_p3[moe]}.{clave_p3[denso]}.{bits}"
                c[k + ".flips"] = f"{pct(fa, 1)} frente a {pct(fb, 1)}"
                c[k + ".delta"] = f"{pp(da)} frente a {pp(db)}"
                partes.append(f"a {bits} bits, {pct(fa, 1)} frente a {pct(fb, 1)} de flips "
                              f"({pp(da)} frente a {pp(db)} puntos de exactitud)")
            if partes:
                frases.append(f"{CORTO[moe]} frente a {CORTO[denso]} ({crit}): " + "; ".join(partes))
        if frases:
            c["p3.texto"] = ("Con RTN, en promedio sobre tareas e idiomas, y en el orden MoE frente a denso. "
                             + ". ".join(frases) + ".")

    # Idioma
    if not idi.empty:
        di = principal(idi)
        di = di[di.modelo.isin(QWEN)]
        if not di.empty:
            sig_acc = di[di.dif_delta_acc_ic_sup < 0]
            sig_fl = di[di.dif_flips_ic_inf > 0] if "dif_flips_ic_inf" in di else di.iloc[:0]
            c["idioma.n"] = str(len(di))
            c["idioma.sigacc"] = str(len(sig_acc))
            c["idioma.sigflips"] = str(len(sig_fl))
            frases = [f"En Qwen3, la caída de exactitud es significativamente mayor en español en {len(sig_acc)} de "
                      f"{len(di)} comparaciones y la tasa de flips en {len(sig_fl)}."]
            for bits in (4, 3, 2):
                g = di[di.bits == bits]
                if not g.empty:
                    frases.append(f"A {bits} bits, la brecha media es de {pp(g.dif_delta_acc.mean())} puntos de "
                                  f"exactitud y {pp(g.dif_flips.mean())} de flips.")
            c["idioma.texto"] = " ".join(frases)
            c["resumen.idioma"] = (f"En Qwen3, la degradación es significativamente mayor en español en "
                                   f"{len(sig_acc)} de {len(di)} comparaciones pareadas.")
    if difs_ppl is not None and not difs_ppl.empty:
        frases = []
        for m in QWEN:
            for bits in (4, 3, 2):
                g = difs_ppl[(difs_ppl.modelo == m) & (difs_ppl.bits == bits) & (difs_ppl.metodo == "rtn")]
                if not g.empty:
                    r = g.iloc[0]
                    frases.append(f"{CORTO[m]} RTN {bits} bits: {pct(r.en, 1, True)} en inglés frente a "
                                  f"{pct(r.es, 1, True)} en español")
        if frases:
            c["pplidioma.texto"] = "En bits por byte, " + "; ".join(frases) + "."

    # Ítem D
    if calib is not None and not calib.empty:
        frases = []
        for k, t in BENCH:
            g = calib[calib.bench == k].set_index("calib")
            if {"pile", "c4en", "c4es"} <= set(g.index):
                frases.append(f"en {t}, la brecha del cambio de exactitud es de {pp(g.loc['pile', 'dif_acc'])} "
                              f"(Pile), {pp(g.loc['c4en', 'dif_acc'])} (C4 en) y {pp(g.loc['c4es', 'dif_acc'])} "
                              f"(mC4 es) puntos, con una desviación entre semillas de hasta "
                              f"{pp(g[['dif_acc_de']].max().iloc[0], 1, False)}")
        g = calib[calib.bench.str.startswith("ppl:")].set_index(["calib", "bench"]).dif_acc
        for cal in ("pile", "c4en", "c4es"):
            for corpus in ("c4-en", "c4-es"):
                if (cal, "ppl:" + corpus) in g.index:
                    c[f"calibracion.ppl.{cal}.{corpus}"] = pct(g[(cal, "ppl:" + corpus)], 2, True)
        if frases:
            c["calibracion.texto"] = "Con GPTQ a 4 bits en Qwen3-4B, " + "; ".join(frases) + "."

    # Rutas
    r = resumen_rutas(rutas)
    if not r.empty:
        frases = []
        for m in MOE:
            g = r[(r.modelo == m) & (r.corpus == "c4-en")]
            if g.empty:
                continue
            ruido_r = g[g.config.str.startswith("ruido")].tasa
            partes = []
            for bits in (8, 4, 3, 2):
                h = g[(g.metodo == "rtn") & (g.bits == bits)]
                if not h.empty:
                    partes.append(f"{pct(h.tasa.iloc[0], 1)} a {bits} bits")
            if partes:
                frases.append(f"En {CORTO[m]} (RTN, C4 en), la fracción de tokens con otro conjunto de expertos es "
                              + ", ".join(partes)
                              + (f", frente a {pct(ruido_r.iloc[0], 1)} en el ruido de fondo" if not ruido_r.empty else "")
                              + ".")
        if frases:
            c["rutas.texto"] = " ".join(frases)

    # Ablaciones
    f = os.path.join(tablas, "e_ablaciones_precision_mixta.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        frases = []
        for m in MOE:
            h = t[(t.modelo == m) & (t.label == "w3-group64-asym")]
            if not h.empty and "todo + router" in h:
                frases.append(f"En {CORTO[m]} a 3 bits, cuantizar también el enrutador lleva el aumento de bits por "
                              f"byte de {pct(h['todo (grilla)'].iloc[0], 1, True)} a "
                              f"{pct(h['todo + router'].iloc[0], 1, True)}")
        if frases:
            c["ablaciones.texto"] = "; ".join(frases) + "."

    # Ruido de fondo
    if not ruido.empty:
        c["ruido.flipsmax"] = pct(ruido.flips_tasa.max(), 2)
        c["ruido.texto"] = (f"La tasa de flips entre las dos corridas de la bf16 es como máximo de "
                            f"{pct(ruido.flips_tasa.max(), 2)} (mediana {pct(ruido.flips_tasa.median(), 2)}).")
    return c


# --------------------------------------------------------------------------- cómputo
ETAPAS = [("rtn", "Grilla RTN y ablaciones (A40)", "#257de0"),
          ("gptq", "Cuantización GPTQ (A40)", "#f47230"),
          ("eval_l40", "Evaluación (L40)", "#00b894"),
          ("eval_a40", "Evaluación (A40)", "#f2a600"),
          ("descartado", "Corridas interrumpidas", "#9c9c9c")]


def computo(raiz):
    """GPU-horas medidas por modelo y etapa, de los registros en ``resultados/``.

    Fuentes: ``ppl_rtn/*.jsonl`` (``time_s`` de cada configuración de la grilla RTN y de las
    ablaciones), ``cuantizacion/cola_gptq.tsv`` (las 30 GPTQ) y ``eval/cola_eval_<GPU>.tsv``
    (pase de evaluación). Las corridas con ``device_map="auto"`` y las del 30B en evaluación
    usan 2 GPUs y cuentan doble. Las cuantizaciones del ítem D no quedaron registradas.

    Args:
        raiz: Carpeta ``resultados/``.

    Returns:
        DataFrame con índice modelo y una columna por etapa (``ETAPAS``), en GPU-horas.
    """
    import json as _json
    filas = []
    for f in glob.glob(os.path.join(str(raiz), "ppl_rtn", "*.jsonl")):
        modelo = os.path.basename(f)[:-len(".jsonl")]
        for linea in open(f):
            r = _json.loads(linea)
            t = r.get("time_s") or 0
            t = sum(t.values()) if isinstance(t, dict) else t
            gpus = 2 if r.get("device_map") == "auto" else 1
            filas.append((modelo, "rtn", gpus * t / 3600))
    f = os.path.join(str(raiz), "cuantizacion", "cola_gptq.tsv")
    if os.path.exists(f):
        g = pd.read_csv(f, sep="\t")
        g["minutos"] = pd.to_numeric(g.minutos, errors="coerce")
        for _, r in g.iterrows():
            filas.append((r.tag.split("_gptq")[0], "gptq" if r.estado == "ok" else "descartado", r.minutos / 60))
    for f in glob.glob(os.path.join(str(raiz), "eval", "cola_eval_*.tsv")):
        gpu = os.path.basename(f)[len("cola_eval_"):-4]
        t = pd.read_csv(f, sep="\t")
        t["minutos"] = pd.to_numeric(t.minutos, errors="coerce")
        for _, r in t.iterrows():
            modelo = A.parse_carpeta(r.carpeta.split(" ")[0]).get("modelo")
            if not modelo:
                continue
            gpus = 2 if modelo.startswith("Qwen3-30B") else 1
            etapa = ("eval_l40" if gpu == "L40" else "eval_a40") if r.estado == "ok" else "descartado"
            filas.append((modelo, etapa, gpus * r.minutos / 60))
    d = pd.DataFrame(filas, columns=["modelo", "etapa", "gpu_h"])
    t = d.pivot_table(index="modelo", columns="etapa", values="gpu_h", aggfunc="sum", fill_value=0.0)
    t = t.reindex(index=[m for m in ORDEN_MODELOS if m in t.index], columns=[e for e, _, _ in ETAPAS], fill_value=0.0)
    return t


def figura_computo(t, carpetas):
    """Barras apiladas horizontales: GPU-horas por modelo y etapa (PDF y PNG).

    Args:
        t: Salida de :func:`computo`.
        carpetas: Carpetas donde escribir ``computo.pdf`` y ``computo.png``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tinta, tinta2 = "#1a1a1a", "#6b6b6b"
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    y = np.arange(len(t))[::-1]
    izq = np.zeros(len(t))
    for e, nombre, color in ETAPAS:
        v = t[e].values
        if v.sum() <= 0:
            continue
        ax.barh(y, v, left=izq, height=0.62, color=color, edgecolor="white", linewidth=1.5, label=nombre)
        izq += v
    for yi, total in zip(y, izq):
        ax.text(total + izq.max() * 0.01, yi, f"{total:.0f}".replace(".", ","), va="center", ha="left",
                fontsize=8, color=tinta)
    ax.set_yticks(y)
    ax.set_yticklabels([CORTO[m] for m in t.index], fontsize=8, color=tinta)
    ax.set_xlabel("GPU-horas", fontsize=8, color=tinta2)
    ax.tick_params(axis="x", labelsize=8, colors=tinta2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, izq.max() * 1.08)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7, frameon=False,
              handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    for c in carpetas:
        os.makedirs(str(c), exist_ok=True)
        fig.savefig(os.path.join(str(c), "computo.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(str(c), "computo.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def tabla_computo(t, carpeta):
    """La misma información que la figura, en tabla (GPU-horas por modelo y etapa)."""
    cols = [(e, n) for e, n, _ in ETAPAS if t[e].sum() > 0]
    cortos = {"rtn": "RTN y abl.", "gptq": "GPTQ", "eval_l40": "Eval. L40", "eval_a40": "Eval. A40",
              "descartado": "Interr."}
    cab = ["Modelo & " + " & ".join(cortos[e] for e, _ in cols) + " & Total"]
    filas = [[CORTO[m]] + [num(t.loc[m, e], 1) if t.loc[m, e] > 0 else "--" for e, _ in cols]
             + [num(t.loc[m].sum(), 1)] for m in t.index]
    filas.append("\\midrule")
    filas.append(["Total"] + [num(t[e].sum(), 1) for e, _ in cols] + [num(t.values.sum(), 1)])
    escribir_tabla(carpeta, "tabla_computo", cab, filas, "@{}l" + "r" * (len(cols) + 1) + "@{}")


# --------------------------------------------------------------------------- principal
def generar(salida, comp, idi, ppl_eval, rutas, tablas, figuras, carpeta_eval):
    """Escribe ``generado/`` (cifras y tablas) y ``figuras/`` (PDF) para el artículo.

    Args:
        salida: Carpeta de salida (p. ej. ``resultados/articulo``).
        comp: Comparaciones por benchmark e idioma (notebook 04, ya filtradas para MGSM).
        idi: Comparaciones es - en (notebook 04).
        ppl_eval: Perplejidades del pase de evaluación (:func:`analisis.cargar_ppl_eval`).
        rutas: Rutas por capa (:func:`analisis.cargar_rutas`).
        tablas: Carpeta ``resultados/tablas`` (para las ablaciones del ítem E).
        figuras: Carpeta ``resultados/figuras``.
        carpeta_eval: Carpeta ``resultados/eval`` (para los ``cola_eval_*.tsv``).

    Returns:
        Diccionario de cifras escritas.
    """
    gen = os.path.join(str(salida), "generado")
    fig = os.path.join(str(salida), "figuras")
    os.makedirs(gen, exist_ok=True)
    os.makedirs(fig, exist_ok=True)
    vacio = pd.DataFrame()
    comp = comp if comp is not None else vacio
    idi = idi if idi is not None else vacio
    ppl_eval = ppl_eval if ppl_eval is not None else vacio
    rutas = rutas if rutas is not None else vacio

    ruido = vacio
    difs_ppl = calib = None
    if not comp.empty:
        tabla_exactitud(comp, gen)
        tabla_primera_perdida(comp, gen)
        ruido = tabla_ruido(comp, gen)
    if not idi.empty:
        tabla_idioma(idi, gen)
        calib = tabla_calibracion(idi, gen, ppl_eval)
    if not ppl_eval.empty:
        difs_ppl = tabla_ppl_idioma(ppl_eval, gen, tablas)
    if not rutas.empty:
        tabla_rutas(rutas, gen)
    tabla_ablaciones(str(tablas), gen)

    c = cifras(comp, idi, ppl_eval, rutas, str(tablas), carpeta_eval, difs_ppl, calib, ruido)
    raiz = os.path.dirname(os.path.abspath(str(carpeta_eval)))
    t = computo(raiz)
    if not t.empty:
        figura_computo(t, [fig, str(figuras)])
        tabla_computo(t, gen)
        tot = t.values.sum()
        c["costo.total"] = num(tot, 0)
        c["costo.30b.pct"] = pct(t.loc["Qwen3-30B-A3B-Base"].sum() / tot, 0) if "Qwen3-30B-A3B-Base" in t.index else "--"
        c["costo.eval.pct"] = pct((t["eval_l40"].sum() + t["eval_a40"].sum()) / tot, 0)
        c["costo.descartado"] = num(t["descartado"].sum(), 1)
    with open(os.path.join(gen, "cifras.tex"), "w") as fh:
        fh.write("% generado por src/articulo.py; no editar a mano\n")
        for k in sorted(c):
            fh.write(f"\\defcifra{{{k}}}{{{c[k]}}}\n")
    for nombre in FIGURAS:
        f = os.path.join(str(figuras), nombre + ".pdf")
        if os.path.exists(f):
            shutil.copy2(f, fig)
    return c
