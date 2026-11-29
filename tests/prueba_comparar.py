"""
Prueba de punta a punta en CPU de la cadena  quantize -> eval -> comparar.py  y de la
estadística de comparar.py contra valores calculados a mano.

  A. Estadística: archivos de muestras sintéticos con resultados conocidos
     (flips, McNemar exacto, KL entre opciones, ítems emparejados, diferencia es - en).
  B. Cadena real: un MoE diminuto (arquitectura OLMoE, pesos aleatorios) se cuantiza con
     inc_rtn_gptq.py (GPTQ w2, calibración local), se evalúa con lm-eval sobre tareas
     propias en inglés y español (opción múltiple y generativa) y se compara con comparar.py.

Requiere: torch, transformers<5, neural-compressor-pt, lm_eval[hf]==0.4.13.
Uso: CUDA_VISIBLE_DEVICES="" python tests/prueba_comparar.py      (~1-2 min)
"""
import csv
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import types

import torch

AQUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")   # código del proyecto
fallos = []


def titulo(t):
    """Imprime un encabezado de sección."""
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def comparar(*args):
    """Ejecuta comparar.py en un subproceso.

    Args:
        *args: Argumentos de la línea de comandos.

    Returns:
        La salida estándar.

    Raises:
        RuntimeError: Si comparar.py termina con error.
    """
    r = subprocess.run([sys.executable, os.path.join(AQUI, "comparar.py"), *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise RuntimeError("comparar.py falló")
    return r.stdout


def leer_csv(path):
    """Lee un CSV como lista de diccionarios.

    Args:
        path: Archivo CSV.

    Returns:
        Lista de filas.
    """
    with open(path) as f:
        return list(csv.DictReader(f))


def escribir(path, filas):
    """Escribe una lista de diccionarios como JSONL comprimido con gzip.

    Args:
        path: Archivo de salida.
        filas: Diccionarios a escribir.
    """
    with gzip.open(path, "wt") as f:
        for r in filas:
            f.write(json.dumps(r) + "\n")


# --------------------------------------------------------------------------- A
titulo("A  estadística con muestras sintéticas")


def mc(task, i, lls, gold, prompt="p"):
    """Muestra de opción múltiple con el formato de lm-eval 0.4.13."""
    return {"task": task, "doc_id": i, "doc": {"id": i}, "target": gold, "filter": "none",
            "resps": [[[str(x), "False"]] for x in lls], "filtered_resps": [[str(x), "False"] for x in lls],
            "acc": float(max(range(len(lls)), key=lambda k: lls[k]) == gold),
            "doc_hash": f"d{i}", "prompt_hash": f"{prompt}{i}", "target_hash": "t"}


with tempfile.TemporaryDirectory() as d:
    # 100 ítems en inglés: ref acierta 60; quant pierde 10 y gana 2  -> b=10, c=2
    # 100 ítems en español: ref acierta 60; quant pierde 20 y gana 0 -> b=20, c=0
    ref, q = [], []
    import random
    rnd = random.Random(0)
    esperado_kl = {"en": [], "es": []}
    for lang, perdidos, ganados in [("en", 10, 2), ("es", 20, 0)]:
        for i in range(100):
            gold = i % 4
            ok_ref = i < 60
            ok_q = (ok_ref and not (i < perdidos)) or (not ok_ref and 60 <= i < 60 + ganados)
            pick_r = gold if ok_ref else (gold + 1) % 4
            pick_q = gold if ok_q else (gold + 2) % 4
            lr = [rnd.uniform(-9, -5) for _ in range(4)]
            lr[pick_r] = -1.0
            lq = [rnd.uniform(-9, -5) for _ in range(4)]
            lq[pick_q] = -1.5
            ref.append(mc(f"toy_mc_{lang}", i, lr, gold))
            q.append(mc(f"toy_mc_{lang}", i, lq, gold))
            p = [math.exp(x) for x in lr]
            p = [x / sum(p) for x in p]
            s = [math.exp(x) for x in lq]
            s = [x / sum(s) for x in s]
            esperado_kl[lang].append(sum(a * math.log(a / b) for a, b in zip(p, s)))
    # un ítem que solo está en ref (debe ignorarse con aviso)
    ref.append(mc("toy_mc_en", 999, [-1, -2, -3, -4], 0))
    escribir(os.path.join(d, "ref.jsonl.gz"), ref)
    escribir(os.path.join(d, "q.jsonl.gz"), q)
    out = comparar("--ref", os.path.join(d, "ref.jsonl.gz"), "--quant", os.path.join(d, "q.jsonl.gz"),
                   "--out", os.path.join(d, "res"), "--boot", "2000")
    filas = {r["lang"]: r for r in leer_csv(os.path.join(d, "res.csv")) if r["benchmark"] == "toy_mc"}
    did = leer_csv(os.path.join(d, "res_idioma.csv"))

    def binom_p(b, c):
        """Valor p de McNemar exacto calculado a mano (referencia de la prueba).

        Args:
            b: Ítems de acierto a error.
            c: Ítems de error a acierto.

        Returns:
            Valor p bilateral.
        """
        n, k = b + c, min(b, c)
        return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)

    checks = [
        ("n en", int(filas["en"]["n"]), 100),
        ("acc_ref en", float(filas["en"]["acc_ref"]), 0.60),
        ("acc_q en", float(filas["en"]["acc_q"]), 0.52),
        ("pierde en (b)", int(filas["en"]["flips_pierde"]), 10),
        ("gana en (c)", int(filas["en"]["flips_gana"]), 2),
        ("McNemar p en", float(filas["en"]["mcnemar_p"]), binom_p(10, 2)),
        ("McNemar p es", float(filas["es"]["mcnemar_p"]), binom_p(20, 0)),
        ("KL medio en", float(filas["en"]["kl_media"]), sum(esperado_kl["en"]) / 100),
        ("KL medio es", float(filas["es"]["kl_media"]), sum(esperado_kl["es"]) / 100),
        ("delta es-en", float(did[0]["dif_delta_acc"]), -0.20 - (-0.08)),
    ]
    for nombre, got, exp in checks:
        ok = abs(got - exp) < 1e-4 * max(1, abs(exp))
        print(f"{nombre:16s} obtenido {got:.6g}  esperado {exp:.6g}  {'OK' if ok else 'FALLO'}")
        if not ok:
            fallos.append(f"A {nombre}")
    lo, hi = float(did[0]["dif_delta_acc_ic_inf"]), float(did[0]["dif_delta_acc_ic_sup"])
    print(f"IC 95% de (delta_es - delta_en): [{lo:.3f}, {hi:.3f}] (debe contener -0.12 y excluir 0)")
    if not (lo < -0.12 < hi and hi < 0):
        fallos.append("A IC")
    if "solo en uno" not in out:
        fallos.append("A aviso de ítems no emparejados")

    # prompts distintos (otro few-shot) -> debe negarse a comparar
    q2 = [mc(r["task"], r["doc_id"], [float(x[0]) for x in r["filtered_resps"]], r["target"], prompt="otro")
          for r in q]
    escribir(os.path.join(d, "q2.jsonl.gz"), q2)
    r = subprocess.run([sys.executable, os.path.join(AQUI, "comparar.py"), "--ref", os.path.join(d, "ref.jsonl.gz"),
                        "--quant", os.path.join(d, "q2.jsonl.gz"), "--out", os.path.join(d, "x")],
                       capture_output=True, text=True)
    ok = r.returncode != 0 and "prompt" in (r.stdout + r.stderr)
    print("prompts distintos entre ref y quant -> se niega a comparar:", "OK" if ok else "FALLO")
    if not ok:
        fallos.append("A prompt_hash")

# --------------------------------------------------------------------------- B
titulo("B  cadena real: quantize (INC) -> eval (lm-eval) -> comparar.py")
sys.path.insert(0, AQUI)
import inc_rtn_gptq as G  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import OlmoeConfig, OlmoeForCausalLM, PreTrainedTokenizerFast  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    rnd = random.Random(1)
    nums = ["zero one two three four five six seven eight nine".split(),
            "cero uno dos tres cuatro cinco seis siete ocho nueve".split()]
    preg = {"en": "What is {} plus {}?", "es": "¿Cuánto es {} más {}?"}
    corpus = []
    tareas = os.path.join(d, "tareas")
    os.makedirs(tareas)
    for li, lang in enumerate(["en", "es"]):
        for split, n in [("test", 120), ("dev", 8)]:
            with open(os.path.join(tareas, f"mc_{lang}_{split}.jsonl"), "w") as f, \
                 open(os.path.join(tareas, f"gen_{lang}_{split}.jsonl"), "w") as g:
                for i in range(n):
                    a, b = rnd.randrange(5), rnd.randrange(5)
                    opts = rnd.sample(range(10), 4)
                    if a + b not in opts:
                        opts[rnd.randrange(4)] = a + b
                    doc = {"question": preg[lang].format(nums[li][a], nums[li][b]),
                           "choices": [nums[li][o] for o in opts], "answer": opts.index(a + b),
                           "kind": "small" if a + b < 5 else "big"}
                    f.write(json.dumps(doc) + "\n")
                    g.write(json.dumps({"question": f"{a} + {b} =", "answer": str(a + b)}) + "\n")
                    corpus.append(doc["question"] + " " + " ".join(doc["choices"]) + f" {a} + {b} = {a + b}")
        with open(os.path.join(tareas, f"mc_{lang}.yaml"), "w") as f:
            f.write(f"""task: toy_mc_{lang}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {tareas}/mc_{lang}_test.jsonl
    dev: {tareas}/mc_{lang}_dev.jsonl
test_split: test
fewshot_split: dev
fewshot_config:
  sampler: first_n
output_type: multiple_choice
doc_to_text: "{{{{question}}}}\\nA. {{{{choices[0]}}}}\\nB. {{{{choices[1]}}}}\\nC. {{{{choices[2]}}}}\\nD. {{{{choices[3]}}}}\\nAnswer:"
doc_to_choice: ["A", "B", "C", "D"]
doc_to_target: answer
metric_list:
  - metric: acc
  - metric: acc_norm
""")
        with open(os.path.join(tareas, f"gen_{lang}.yaml"), "w") as f:
            f.write(f"""task: toy_gen_{lang}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {tareas}/gen_{lang}_test.jsonl
test_split: test
output_type: generate_until
doc_to_text: "{{{{question}}}}"
doc_to_target: "{{{{answer}}}}"
generation_kwargs:
  until: ["\\n"]
  do_sample: false
  max_gen_toks: 4
filter_list:
  - name: strict
    filter:
      - function: take_first
  - name: digits
    filter:
      - function: regex
        regex_pattern: "(\\\\d+)"
      - function: take_first
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
""")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    tok.add_special_tokens({"eos_token": "<eos>"})
    mdir = os.path.join(d, "tiny-olmoe")
    torch.manual_seed(0)
    OlmoeForCausalLM(OlmoeConfig(vocab_size=512, hidden_size=128, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=4, num_experts=8,
                                 num_experts_per_tok=2)).to(torch.bfloat16).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    with open(os.path.join(d, "calib.jsonl"), "w") as f:
        for c in corpus:
            f.write(json.dumps({"text": c}) + "\n")
    G.CALIB_SETS["local"] = dict(path="json", data_files={"train": os.path.join(d, "calib.jsonl")}, split="train")
    out = os.path.join(d, "modelos")
    G.cmd_quantize(types.SimpleNamespace(model=mdir, revision=None, method="gptq", bits=2, seed=0, calib="local",
                                         nsamples=8, seqlen=64, device="cpu", out=out))
    tag = G.run_tag(mdir, "gptq", 2, 0, "local")
    tasks = "toy_mc_en,toy_mc_es,toy_gen_en,toy_gen_es"
    ev = dict(revision=None, tasks=tasks, limit=None, num_fewshot=2, batch_size=8, device="cpu",
              out=out, include_path=tareas)
    G.cmd_eval(types.SimpleNamespace(quantized=None, model=mdir, **ev))
    G.cmd_eval(types.SimpleNamespace(quantized=os.path.join(out, tag), model=None, **ev))
    name = "eval_" + tasks.replace(",", "+") + "_k2_bs8_samples.jsonl.gz"
    ref_f = os.path.join(out, "tiny-olmoe_bf16", name)
    q_f = os.path.join(out, tag, name)
    print(comparar("--ref", ref_f, "--quant", q_f, "--out", os.path.join(d, "res"), "--boot", "1000"))
    print(comparar("--ref", ref_f, "--quant", q_f, "--out", os.path.join(d, "res2"), "--boot", "200",
                   "--by", "kind", "--tasks", "toy_mc_*"))
    filas = leer_csv(os.path.join(d, "res.csv"))
    claves = {(r["benchmark"], r["lang"], r["filter"]) for r in filas}
    esperadas = {("toy_mc", "en", "none"), ("toy_mc", "es", "none"), ("toy_gen", "en", "strict"),
                 ("toy_gen", "es", "strict"), ("toy_gen", "en", "digits"), ("toy_gen", "es", "digits")}
    ok = esperadas <= claves and all(int(r["n"]) == 120 for r in filas)
    print("grupos y n por grupo:", "OK" if ok else f"FALLO {sorted(claves)}")
    mc_rows = [r for r in filas if r["benchmark"] == "toy_mc"]
    ok_kl = all(r["kl_media"] not in ("", "nan") and float(r["kl_media"]) >= 0 for r in mc_rows)
    ok_cambio = all(int(r["cambia_respuesta"]) >= int(r["flips_pierde"]) + int(r["flips_gana"]) for r in mc_rows)
    print("KL calculado y >= 0 en opción múltiple:", "OK" if ok_kl else "FALLO")
    print("cambios de respuesta >= flips:", "OK" if ok_cambio else "FALLO")
    if not (ok and ok_kl and ok_cambio):
        fallos.append("B")

print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))
