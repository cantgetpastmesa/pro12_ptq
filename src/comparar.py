#!/usr/bin/env python3
"""
comparar.py - compara, pregunta por pregunta, un modelo de referencia (bf16) con uno o más
modelos cuantizados, a partir de los *_samples.jsonl.gz que guarda `inc_rtn_gptq.py eval`.

Uso
  python comparar.py --ref  modelos_cuantizados/Qwen3-4B-Base_bf16/eval_X_k5_samples.jsonl.gz \\
                     --quant modelos_cuantizados/Qwen3-4B-Base_*_s0/eval_X_k5_samples.jsonl.gz \\
                     --out resultados/qwen3-4b
  opciones: --per-task          una fila por subtarea (p. ej. cada materia de Global-MMLU)
            --by CAMPO          desglosa además por un campo del documento (p. ej. --by subject_category)
            --tasks 'global_mmlu_full_*,belebele_*'   solo esas tareas (comodines)
            --metric acc_norm   métrica de acierto (por defecto acc, o exact_match si es generativa)
            --boot 10000 --seed 0

Ambos archivos deben venir de la MISMA evaluación (mismas tareas, k-shot y prompts): se
comprueba con el prompt_hash de cada ítem y se aborta si no coincide.

Qué calcula, por modelo cuantizado x benchmark x idioma (x filtro, para tareas generativas)
  acc_ref, acc_q, delta_acc      exactitud y su diferencia, con IC bootstrap pareado (ítems)
  flips_pierde / flips_gana      acierto->error y error->acierto (Dutta et al., 2024)
  flips_tasa                     (pierde + gana) / n, con IC
  mcnemar_p, mcnemar_p_holm      McNemar exacto (binomial sobre los ítems discordantes);
                                 Holm-Bonferroni sobre todas las filas de la salida
  cambia_respuesta               ítems cuya opción elegida (máx. log-verosimilitud sin
                                 normalizar) cambia, acierte o no; en generativas, cambia el texto
  kl_media, kl_mediana           KL(P_ref || P_q) en nats, con P = softmax de los
                                 log-likelihoods de las opciones; solo opción múltiple
  empates_ref                    ítems con empate en la opción máxima de la referencia
                                 (si hay muchos, la evaluación se hizo con log-softmax en bf16)
Y en <out>_idioma.csv, para cada benchmark con inglés y español, la diferencia es - en de
delta_acc, de la retención (acc_q / acc_ref), de flips_tasa y de kl_media, con IC bootstrap.
Si los ítems son paralelos (mismos doc_id en ambos idiomas, como Global-MMLU y Belebele) el
bootstrap remuestrea la misma pregunta en los dos idiomas; si no, cada idioma por separado.

Ruido de fondo: evalúen la referencia bf16 dos veces (p. ej. con --batch-size 1 y 8) y pasen
la segunda como --quant. Los flips que aparezcan ahí no vienen de la cuantización.
"""
import argparse
import csv
import fnmatch
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

LANG = {"en": "en", "es": "es", "eng": "en", "spa": "es"}
PATRONES = [  # (regex sobre el nombre de la tarea, benchmark); grupos: idioma y (opcional) subtarea
    (r"^global_mmlu_full_(en|es)_(.+)$", "global_mmlu_full"),
    (r"^global_mmlu_(en|es)_(.+)$", "global_mmlu"),
    (r"^belebele_(eng|spa)_Latn()$", "belebele"),
    (r"^mmlu_()(.+)$", "mmlu"),                 # MMLU original: inglés
    (r"^(?P<b>.+)_(en|es)()$", None),           # genérico: xnli_es, paws_en, mgsm_direct_es, ...
]


def parse_task(task):
    """Nombre de tarea de lm-eval -> (benchmark, idioma, subtarea).

    Args:
        task: P. ej. ``global_mmlu_full_es_anatomy`` o ``belebele_spa_Latn``.

    Returns:
        Tupla ``(benchmark, "en" | "es" | "?", subtarea)``.
    """
    for rx, bench in PATRONES:
        m = re.match(rx, task)
        if m:
            g = [x for x in m.groups()]
            if bench is None:
                return m.group("b"), LANG[g[1]], ""
            lang = LANG.get(g[0], "en") if g[0] else "en"
            return bench, lang, g[1]
    return task, "?", ""


def _num(x):
    """Primer elemento numérico de una respuesta de lm-eval (``[ll, is_greedy]`` -> ``ll``).

    Args:
        x: Número o lista/tupla cuyo primer elemento es un número.

    Returns:
        El número como float.
    """
    return float(x[0] if isinstance(x, (list, tuple)) else x)


def cargar(path, globs, metric_pref):
    """Lee un archivo de muestras de lm-eval.

    Args:
        path: ``*_samples.jsonl.gz`` (o .jsonl).
        globs: Patrones de tareas a conservar (vacío = todas).
        metric_pref: Métrica de acierto preferida (None = acc o exact_match).

    Returns:
        Tupla ``(items, metricas)``: ``{(task, filtro, doc_id): ítem}`` con acierto,
        log-likelihoods de las opciones (opción múltiple) o respuesta (generativa) y hashes;
        y ``{(task, filtro): métrica usada}``.
    """
    items, metricas = {}, {}
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            s = json.loads(line)
            task = s["task"]
            if globs and not any(fnmatch.fnmatch(task, g) for g in globs):
                continue
            nombres = s.get("metrics") or [k for k in ("acc", "exact_match") if k in s]
            if isinstance(nombres, str):
                nombres = json.loads(nombres.replace("'", '"'))
            metric = next((m for m in [metric_pref, "acc", "exact_match", *nombres] if m and m in s), None)
            if metric is None:
                continue
            fr = s.get("filtered_resps")
            es_mc = (isinstance(fr, list) and len(fr) > 1 and isinstance(fr[0], (list, tuple))
                     and _es_numero(fr[0][0]))
            lls = np.array([_num(x) for x in fr], dtype=np.float64) if es_mc else None
            resp = None if es_mc else json.dumps(fr, ensure_ascii=False)
            doc = s.get("doc")
            if isinstance(doc, str):
                try:
                    doc = json.loads(doc)
                except ValueError:
                    doc = {}
            key = (task, s.get("filter", "none"), int(s["doc_id"]))
            items[key] = {"ok": float(s[metric]), "lls": lls, "resp": resp,
                          "prompt": s.get("prompt_hash"), "doc_hash": s.get("doc_hash"), "doc": doc or {}}
            metricas[(task, key[1])] = metric
    return items, metricas


def _es_numero(x):
    """Indica si ``x`` se puede convertir a float.

    Args:
        x: Cualquier valor.

    Returns:
        True o False.
    """
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def log_softmax(v):
    """log-softmax numéricamente estable de un vector.

    Args:
        v: Arreglo 1-D de log-likelihoods.

    Returns:
        Arreglo con ``log p_i``.
    """
    v = v - v.max()
    return v - math.log(np.exp(v).sum())


def mcnemar_exacto(b, c):
    """Valor p bilateral de McNemar exacto (binomial sobre los ítems discordantes).

    Args:
        b: Ítems que pasan de acierto a error.
        c: Ítems que pasan de error a acierto.

    Returns:
        Valor p (1.0 si no hay ítems discordantes).
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logp = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * math.log(2)
            for j in range(k + 1)]
    m = max(logp)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(x - m) for x in logp))


def holm(ps):
    """Corrección de Holm-Bonferroni.

    Args:
        ps: Lista de valores p.

    Returns:
        Lista de valores p ajustados, en el mismo orden.
    """
    orden = sorted(range(len(ps)), key=lambda i: ps[i])
    out, previo = [None] * len(ps), 0.0
    for r, i in enumerate(orden):
        previo = max(previo, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = previo
    return out


def bootstrap(vectores, B, rng, idx_fijos=None, chunk=200):
    """Réplicas bootstrap de la media de cada vector, con los MISMOS índices para todos.

    Args:
        vectores: ``{nombre: arreglo de longitud n}``.
        B: Número de réplicas.
        rng: ``numpy.random.Generator``.
        idx_fijos: Matriz ``[B, n]`` ya sorteada (para emparejar idiomas), o None.
        chunk: Réplicas por bloque (memoria).

    Returns:
        ``{nombre: arreglo de B medias}``.
    """
    n = len(next(iter(vectores.values())))
    reps = {k: np.empty(B) for k in vectores}
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        idx = idx_fijos[s:e] if idx_fijos is not None else rng.integers(0, n, (e - s, n))
        for k, v in vectores.items():
            reps[k][s:e] = v[idx].mean(1)
    return reps


def ic(reps, nivel):
    """Intervalo de confianza por percentiles de unas réplicas bootstrap.

    Args:
        reps: Réplicas.
        nivel: Nivel de confianza en porcentaje (p. ej. 95).

    Returns:
        Tupla ``(inferior, superior)`` (NaN si todas las réplicas son NaN).
    """
    a = (100 - nivel) / 2
    reps = np.asarray(reps, dtype=float)
    if np.isnan(reps).all():
        return float("nan"), float("nan")
    return float(np.nanpercentile(reps, a)), float(np.nanpercentile(reps, 100 - a))


def estadisticos(pares, B, rng, nivel, idx_fijos=None):
    """Estadísticos pareados de una comparación referencia vs cuantizado.

    Args:
        pares: Lista de ``(ítem_ref, ítem_q)`` de :func:`cargar`.
        B: Réplicas bootstrap.
        rng: ``numpy.random.Generator``.
        nivel: Nivel de los IC en porcentaje.
        idx_fijos: Índices bootstrap ya sorteados (emparejar idiomas), o None.

    Returns:
        Tupla ``(fila, reps)``: diccionario con exactitudes, Δ y su IC, flips, McNemar,
        cambios de respuesta y KL (opción múltiple); y las réplicas bootstrap.
    """
    r = np.array([p[0]["ok"] for p in pares])
    q = np.array([p[1]["ok"] for p in pares])
    binario = set(np.unique(np.concatenate([r, q]))) <= {0.0, 1.0}
    mc = pares[0][0]["lls"] is not None
    if mc:
        cambia = np.array([int(np.argmax(a["lls"]) != np.argmax(b["lls"])) for a, b in pares], dtype=float)
        kl = np.array([float((np.exp(lp) * (lp - lq)).sum())
                       for lp, lq in ((log_softmax(a["lls"]), log_softmax(b["lls"])) for a, b in pares)])
        empates = sum(int((a["lls"] == a["lls"].max()).sum() > 1) for a, _ in pares)
    else:
        cambia = np.array([int(a["resp"] != b["resp"]) for a, b in pares], dtype=float)
        kl, empates = None, None
    vec = {"r": r, "q": q, "d": q - r, "flip": (r != q).astype(float)}
    if kl is not None:
        vec["kl"] = kl
    reps = bootstrap(vec, B, rng, idx_fijos)
    b = int(((r == 1) & (q == 0)).sum()) if binario else None
    c = int(((r == 0) & (q == 1)).sum()) if binario else None
    fila = {"n": len(pares), "acc_ref": r.mean(), "acc_q": q.mean(), "delta_acc": q.mean() - r.mean()}
    fila["delta_ic_inf"], fila["delta_ic_sup"] = ic(reps["d"], nivel)
    fila["flips_pierde"], fila["flips_gana"] = b, c
    fila["flips_tasa"] = (b + c) / len(pares) if binario else None
    fila["flips_ic_inf"], fila["flips_ic_sup"] = ic(reps["flip"], nivel) if binario else (None, None)
    fila["mcnemar_p"] = mcnemar_exacto(b, c) if binario else None
    fila["cambia_respuesta"] = int(cambia.sum())
    fila["cambia_tasa"] = cambia.mean()
    if kl is not None:
        fila["kl_media"], fila["kl_mediana"] = kl.mean(), float(np.median(kl))
        fila["kl_ic_inf"], fila["kl_ic_sup"] = ic(reps["kl"], nivel)
    fila["empates_ref"] = empates
    return fila, reps


COLS = ["run", "benchmark", "lang", "filter", "task", "by", "by_valor", "metric", "n", "acc_ref", "acc_q",
        "delta_acc", "delta_ic_inf", "delta_ic_sup", "flips_pierde", "flips_gana", "flips_tasa", "flips_ic_inf",
        "flips_ic_sup", "mcnemar_p", "mcnemar_p_holm", "cambia_respuesta", "cambia_tasa", "kl_media",
        "kl_ic_inf", "kl_ic_sup", "kl_mediana", "empates_ref"]
COLS_IDIOMA = ["run", "benchmark", "filter", "metric", "n_en", "n_es", "pareado",
               "delta_en", "delta_es", "dif_delta_acc", "dif_delta_acc_ic_inf", "dif_delta_acc_ic_sup",
               "retencion_en", "retencion_es", "dif_retencion", "dif_retencion_ic_inf", "dif_retencion_ic_sup",
               "flips_en", "flips_es", "dif_flips", "dif_flips_ic_inf", "dif_flips_ic_sup",
               "kl_en", "kl_es", "dif_kl", "dif_kl_ic_inf", "dif_kl_ic_sup"]


def fmt(x, d=4):
    """Formatea un número para la tabla de consola.

    Args:
        x: Número, texto o None.
        d: Cifras significativas.

    Returns:
        Texto ("" para None / NaN).
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.{d}g}" if isinstance(x, float) else str(x)


def etiqueta(path, usados):
    """Etiqueta de una corrida: el nombre de la carpeta del archivo (única en la salida).

    Args:
        path: Archivo de muestras.
        usados: Etiquetas ya usadas (se actualiza).

    Returns:
        La etiqueta.
    """
    base = os.path.basename(os.path.dirname(os.path.abspath(path))) or os.path.basename(path)
    lab = base if base not in usados else f"{base}/{os.path.basename(path)}"
    usados.add(lab)
    return lab


def main():
    """Punto de entrada: compara la referencia con cada --quant y escribe los CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--quant", required=True, nargs="+")
    ap.add_argument("--out", default="comparacion")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--metric", default=None)
    ap.add_argument("--per-task", action="store_true")
    ap.add_argument("--by", default=None)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--nivel", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--permitir-prompts-distintos", action="store_true")
    args = ap.parse_args()
    globs = [g for g in args.tasks.split(",") if g]

    ref, met_ref = cargar(args.ref, globs, args.metric)
    if not ref:
        sys.exit(f"{args.ref}: no hay ítems (¿filtro --tasks?)")
    filas, filas_idioma, usados = [], [], set()
    for qpath in args.quant:
        run = etiqueta(qpath, usados)
        q, met_q = cargar(qpath, globs, args.metric)
        comunes = sorted(set(ref) & set(q))
        solo = len(set(ref) ^ set(q))
        if solo:
            print(f"[aviso] {run}: {solo} ítems están solo en uno de los dos archivos; se ignoran")
        distintos = [k for k in comunes if ref[k]["prompt"] != q[k]["prompt"] or ref[k]["doc_hash"] != q[k]["doc_hash"]]
        if distintos and not args.permitir_prompts_distintos:
            tareas = sorted({k[0] for k in distintos})[:5]
            sys.exit(f"ERROR {run}: {len(distintos)} ítems con prompt (o documento) distinto al de la referencia, "
                     f"p. ej. en {tareas}. ¿Otro k-shot o versión de la tarea? (--permitir-prompts-distintos)")
        for t, f in {(k[0], k[1]) for k in comunes}:
            if met_ref[(t, f)] != met_q[(t, f)]:
                sys.exit(f"ERROR {run}: métrica distinta en {t}: {met_ref[(t, f)]} vs {met_q[(t, f)]}")

        grupos = defaultdict(list)          # (bench, lang, filtro, task|*, by_valor) -> pares
        for k in comunes:
            task, filt, _ = k
            bench, lang, sub = parse_task(task)
            byv = str(ref[k]["doc"].get(args.by, "?")) if args.by else ""
            grupos[(bench, lang, filt, task if args.per_task else "*", byv)].append((k, ref[k], q[k]))

        rng = np.random.default_rng(args.seed)
        reps_grupo = {}
        for g in sorted(grupos):
            bench, lang, filt, task, byv = g
            pares = [(a, b) for _, a, b in grupos[g]]
            fila, reps = estadisticos(pares, args.boot, rng, args.nivel)
            metric = met_ref[(grupos[g][0][0][0], filt)]
            filas.append({"run": run, "benchmark": bench, "lang": lang, "filter": filt, "task": task,
                          "by": args.by or "", "by_valor": byv, "metric": metric, **fila})
            reps_grupo[g] = (reps, grupos[g])

        # ---- es - en por benchmark (agregado sobre subtareas; sin --per-task ni --by)
        if not args.per_task and not args.by:
            for (bench, lang, filt, task, byv) in list(reps_grupo):
                if lang != "en" or (bench, "es", filt, task, byv) not in reps_grupo:
                    continue
                g_en, g_es = grupos[(bench, "en", filt, task, byv)], grupos[(bench, "es", filt, task, byv)]
                clave = lambda k: (parse_task(k[0])[2], k[2])          # (subtarea, doc_id)
                ids_en = [clave(k) for k, _, _ in g_en]
                pos_es = {clave(k): i for i, (k, _, _) in enumerate(g_es)}
                pareado = len(ids_en) == len(pos_es) and set(ids_en) == set(pos_es)
                if pareado:     # misma pregunta en ambos idiomas -> mismos índices remuestreados
                    g_es = [g_es[pos_es[x]] for x in ids_en]
                    idx = np.random.default_rng(args.seed + 1).integers(0, len(g_en), (args.boot, len(g_en)))
                    f_en, r_en = estadisticos([(a, b) for _, a, b in g_en], args.boot, rng, args.nivel, idx)
                    f_es, r_es = estadisticos([(a, b) for _, a, b in g_es], args.boot, rng, args.nivel, idx)
                else:           # independientes: réplicas ya calculadas de cada idioma
                    sel = lambda lg: next(x for x in filas if x["run"] == run and x["benchmark"] == bench
                                          and x["lang"] == lg and x["filter"] == filt)
                    f_en, f_es = sel("en"), sel("es")
                    r_en = reps_grupo[(bench, "en", filt, task, byv)][0]
                    r_es = reps_grupo[(bench, "es", filt, task, byv)][0]
                d = {"run": run, "benchmark": bench, "filter": filt, "metric": met_ref[(g_en[0][0][0], filt)],
                     "n_en": len(g_en), "n_es": len(g_es), "pareado": pareado,
                     "delta_en": f_en["delta_acc"], "delta_es": f_es["delta_acc"]}
                d["dif_delta_acc"] = f_es["delta_acc"] - f_en["delta_acc"]
                d["dif_delta_acc_ic_inf"], d["dif_delta_acc_ic_sup"] = ic(r_es["d"] - r_en["d"], args.nivel)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ret = lambda f: f["acc_q"] / f["acc_ref"] if f["acc_ref"] else float("nan")
                    d["retencion_en"], d["retencion_es"] = ret(f_en), ret(f_es)
                    d["dif_retencion"] = d["retencion_es"] - d["retencion_en"]
                    d["dif_retencion_ic_inf"], d["dif_retencion_ic_sup"] = ic(
                        r_es["q"] / r_es["r"] - r_en["q"] / r_en["r"], args.nivel)
                d["flips_en"], d["flips_es"] = f_en["flips_tasa"], f_es["flips_tasa"]
                if f_en["flips_tasa"] is not None:
                    d["dif_flips"] = f_es["flips_tasa"] - f_en["flips_tasa"]
                    d["dif_flips_ic_inf"], d["dif_flips_ic_sup"] = ic(r_es["flip"] - r_en["flip"], args.nivel)
                if "kl" in r_en:
                    d["kl_en"], d["kl_es"] = f_en["kl_media"], f_es["kl_media"]
                    d["dif_kl"] = f_es["kl_media"] - f_en["kl_media"]
                    d["dif_kl_ic_inf"], d["dif_kl_ic_sup"] = ic(r_es["kl"] - r_en["kl"], args.nivel)
                filas_idioma.append(d)

    # ---- Holm sobre todas las pruebas de McNemar de la salida
    con_p = [i for i, f in enumerate(filas) if f.get("mcnemar_p") is not None]
    for i, p in zip(con_p, holm([filas[i]["mcnemar_p"] for i in con_p])):
        filas[i]["mcnemar_p_holm"] = p

    # ---- salida
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for path, cols, rows in [(args.out + ".csv", COLS, filas), (args.out + "_idioma.csv", COLS_IDIOMA, filas_idioma)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    with open(args.out + ".json", "w") as f:
        json.dump({"ref": args.ref, "quant": args.quant, "boot": args.boot, "nivel": args.nivel, "seed": args.seed,
                   "tasks": globs, "metric": args.metric, "per_task": args.per_task, "by": args.by}, f, indent=2)

    print(f"\nnivel de los IC: {args.nivel:g}%  |  bootstrap: {args.boot} réplicas  |  KL en nats")
    cab = (f"{'run':28s} {'benchmark':18s} {'id':3s} {'filtro':8s} {'grupo':12s} {'n':>6s} {'acc_ref':>7s} "
           f"{'acc_q':>7s} {'Δacc [IC]':>24s} {'pierde':>6s} {'gana':>5s} {'p_holm':>8s} {'KL':>8s}")
    print(cab + "\n" + "-" * len(cab))
    for r in filas:
        grupo = r["by_valor"] if r["by"] else (r["task"] if r["task"] != "*" else "")
        dacc = f"{r['delta_acc']:+.4f} [{r['delta_ic_inf']:+.3f},{r['delta_ic_sup']:+.3f}]"
        print(f"{r['run'][:28]:28s} {r['benchmark'][:18]:18s} {r['lang']:3s} {r['filter'][:8]:8s} {grupo[:12]:12s} "
              f"{r['n']:6d} {r['acc_ref']:7.4f} {r['acc_q']:7.4f} {dacc:>24s} {fmt(r['flips_pierde']):>6s} "
              f"{fmt(r['flips_gana']):>5s} {fmt(r.get('mcnemar_p_holm'), 2):>8s} {fmt(r.get('kl_media'), 3):>8s}")
    if filas_idioma:
        print("\nespañol - inglés (negativo en dif_Δacc = el español se degrada más)")
        for d in filas_idioma:
            s = (f"{d['run'][:28]:28s} {d['benchmark'][:18]:18s} {d['filter'][:8]:8s} "
                 f"dif_Δacc {d['dif_delta_acc']:+.4f} [{d['dif_delta_acc_ic_inf']:+.3f},{d['dif_delta_acc_ic_sup']:+.3f}]")
            if d.get("dif_kl") is not None:
                s += f" | dif_KL {d['dif_kl']:+.4f} [{d['dif_kl_ic_inf']:+.4f},{d['dif_kl_ic_sup']:+.4f}]"
            print(s + ("" if d["pareado"] else "  (no pareado)"))
    print(f"\n-> {args.out}.csv, {args.out}_idioma.csv, {args.out}.json")


if __name__ == "__main__":
    main()
