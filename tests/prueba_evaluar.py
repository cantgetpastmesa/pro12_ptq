"""
Pruebas en CPU de lo nuevo del pase de evaluación: evaluar.py, enrutamiento.py y cola_eval.py.

  E1  evaluar.py escribe EXACTAMENTE las mismas muestras que `inc_rtn_gptq.py eval` (bf16, RTN
      en memoria y GPTQ), con el modelo cargado una sola vez para varios grupos de tareas
  E2  perplejidad de evaluar.py == la de quantize_rtn.py (mismo protocolo) en bf16
  E3  rutas de expertos: forma correcta, bf16 contra sí mismo = 0 cambios, RTN w2 > 0, y
      comparar_rutas contra un ejemplo calculado a mano
  E4  --max-memory -> device_map="sequential"; --gptq y --batch-ruido de cola_eval.py
  E5  cola_eval.py de punta a punta (bf16, 4 RTN, 1 GPTQ, ruido): todas las piezas, --borrar,
      reanudación ("nada pendiente") y --dry-run
  E6  analisis.py sobre esas salidas reales: inventario, comparar.py por modelo y grupo (con
      el ruido), tablas es - en, perplejidades y rutas
  E7  lote por grupo ("tareas|k|límite|lote"): opción múltiple con un lote y la generativa con
      otro; el ruido usa la mitad de cada uno; reanudación y comparaciones con esos lotes

Usa un MoE diminuto (arquitectura OLMoE, pesos aleatorios), tareas propias en inglés y español
(opción múltiple y generativa) y un texto local en lugar de C4, así que no necesita red.
Uso: CUDA_VISIBLE_DEVICES="" python tests/prueba_evaluar.py      (~2-3 min en CPU)
"""
import glob
import gzip
import json
import os
import random
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)

import enrutamiento as R  # noqa: E402
import evaluar as E  # noqa: E402
import inc_rtn_gptq as G  # noqa: E402

fallos = []


def titulo(t):
    """Imprime un encabezado de sección."""
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78, flush=True)


def chequear(nombre, ok, detalle=""):
    """Registra y muestra el resultado de una comprobación.

    Args:
        nombre: Etiqueta de la comprobación.
        ok: Si pasó.
        detalle: Texto adicional para el mensaje.
    """
    print(f"{nombre:60s} {'OK' if ok else 'FALLO'} {detalle}", flush=True)
    if not ok:
        fallos.append(nombre)


def correr(script, *args, cwd=None):
    """Ejecuta un script de src/ en un subproceso y devuelve su salida.

    Args:
        script: Nombre del archivo en src/.
        *args: Argumentos de la línea de comandos.
        cwd: Carpeta de trabajo.

    Returns:
        La salida estándar y de error, juntas.

    Raises:
        RuntimeError: Si el proceso termina con error.
    """
    r = subprocess.run([sys.executable, os.path.join(SRC, script), *args], capture_output=True, text=True, cwd=cwd,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise RuntimeError(f"{script} falló")
    return r.stdout + r.stderr


def muestras(path):
    """Lee un archivo *_samples.jsonl.gz como lista de diccionarios."""
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


def preparar(d):
    """Crea el modelo diminuto, su tokenizador, las tareas propias y los textos de prueba.

    Args:
        d: Carpeta temporal.

    Returns:
        Tupla ``(carpeta_modelo, carpeta_tareas, texto_en, texto_es, calib)``.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import OlmoeConfig, OlmoeForCausalLM, PreTrainedTokenizerFast
    rnd = random.Random(1)
    nums = ["zero one two three four five six seven eight nine".split(),
            "cero uno dos tres cuatro cinco seis siete ocho nueve".split()]
    preg = {"en": "What is {} plus {}?", "es": "¿Cuánto es {} más {}?"}
    corpus = []
    tareas = os.path.join(d, "tareas")
    os.makedirs(tareas)
    for li, lang in enumerate(["en", "es"]):
        for split, n in [("test", 40), ("dev", 4)]:
            with open(os.path.join(tareas, f"mc_{lang}_{split}.jsonl"), "w") as f, \
                 open(os.path.join(tareas, f"gen_{lang}_{split}.jsonl"), "w") as g:
                for i in range(n):
                    a, b = rnd.randrange(5), rnd.randrange(5)
                    opts = rnd.sample(range(10), 4)
                    if a + b not in opts:
                        opts[rnd.randrange(4)] = a + b
                    doc = {"question": preg[lang].format(nums[li][a], nums[li][b]),
                           "choices": [nums[li][o] for o in opts], "answer": opts.index(a + b)}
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
    mdir = os.path.join(d, "tiny-OLMoE")      # el nombre coincide con el regex --moe de cola_eval.py
    torch.manual_seed(0)
    OlmoeForCausalLM(OlmoeConfig(vocab_size=512, hidden_size=128, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=4, num_experts=8,
                                 num_experts_per_tok=2, max_position_embeddings=4096)
                     ).to(torch.bfloat16).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    textos = {}
    for lang in ["en", "es"]:
        frases = [c for c in corpus if (lang == "en") == c.startswith("What")]
        textos[lang] = os.path.join(d, f"texto_{lang}.txt")
        with open(textos[lang], "w") as f:      # ~5 ventanas de 2048 tokens
            f.write(" ".join(rnd.choice(frases) for _ in range(1200)))
    calib = os.path.join(d, "calib.jsonl")
    with open(calib, "w") as f:
        for c in corpus:
            f.write(json.dumps({"text": c}) + "\n")
    return mdir, tareas, textos["en"], textos["es"], calib


with tempfile.TemporaryDirectory() as d:
    mdir, tareas, txt_en, txt_es, calib = preparar(d)
    out = os.path.join(d, "modelos")
    G.CALIB_SETS["local"] = dict(path="json", data_files={"train": calib}, split="train")
    G.cmd_quantize(types.SimpleNamespace(model=mdir, revision=None, method="gptq", bits=2, seed=0, calib="local",
                                         nsamples=8, seqlen=64, device="cpu", out=out))
    gptq = os.path.join(out, G.run_tag(mdir, "gptq", 2, 0, "local"))
    g1, g2 = "toy_mc_en,toy_mc_es", "toy_gen_en,toy_gen_es"
    textos = ["--texto", f"c4-en={txt_en}", "--texto", f"c4-es={txt_es}"]

    # ------------------------------------------------------------------ E1
    titulo("E1  evaluar.py == inc_rtn_gptq.py eval (mismas muestras, una sola carga)")
    ref_out = os.path.join(d, "ref_inc")
    for cfg in [dict(quantized=None, model=mdir, rtn_bits=None), dict(quantized=None, model=mdir, rtn_bits=3),
                dict(quantized=gptq, model=None, rtn_bits=None)]:
        for tasks in (g1, g2):
            G.cmd_eval(types.SimpleNamespace(revision=None, tasks=tasks, limit=None, num_fewshot=2, batch_size=4,
                                             device="cpu", out=ref_out, include_path=tareas, **cfg))
    # las GPTQ escriben en su propia carpeta: se copian los resultados de INC aparte
    inc_gptq = {os.path.basename(p): muestras(p) for p in glob.glob(os.path.join(gptq, "eval_*_samples.jsonl.gz"))}
    for p in glob.glob(os.path.join(gptq, "eval_*")):
        os.remove(p)
    comunes = ["--evals", f"{g1}|2|", "--evals", f"{g2}|2|", "--batch-size", "4", "--device", "cpu",
               "--out", out, "--include-path", tareas]
    s1 = correr("evaluar.py", "--model", mdir, *comunes)
    correr("evaluar.py", "--model", mdir, "--rtn-bits", "3", *comunes)
    correr("evaluar.py", "--quantized", gptq, *comunes)
    chequear("una sola carga para dos grupos", s1.count("cargado en") == 1)
    for carpeta, ref in [("tiny-OLMoE_bf16", None), (G.run_tag(mdir, "rtn", 3, 0), None),
                         (os.path.basename(gptq), inc_gptq)]:
        for tasks in (g1, g2):
            nombre = G.eval_basename(tasks, 2, 4, None) + "_samples.jsonl.gz"
            nuevo = muestras(os.path.join(out, carpeta, nombre))
            viejo = ref[nombre] if ref else muestras(os.path.join(ref_out, carpeta, nombre))
            chequear(f"{carpeta[:34]} {tasks[:12]}: muestras idénticas", nuevo == viejo, f"({len(nuevo)} ítems)")
    s = correr("evaluar.py", "--model", mdir, *comunes)
    chequear("reanudación: no repite lo ya evaluado", s.count("[ya existe]") == 2)

    # ------------------------------------------------------------------ E2
    titulo("E2  perplejidad de evaluar.py == quantize_rtn.py (bf16, mismo texto)")
    correr("evaluar.py", "--model", mdir, "--device", "cpu", "--out", out, "--ppl", "c4-en", *textos)
    ppl_nuevo = json.load(open(os.path.join(out, "tiny-OLMoE_bf16", "ppl_c4-en_256x2048.json")))
    jsonl = os.path.join(d, "rtn.jsonl")
    correr("quantize_rtn.py", "--model", mdir, "--bits", "16", "--device-map", "cpu", "--text-file", txt_en,
           "--out", jsonl, "--no-weight-stats")
    ppl_viejo = json.loads(open(jsonl).readline())
    chequear("nll, bpb y window_nll iguales", all(ppl_nuevo[k] == ppl_viejo[k] for k in ("nll", "bpb", "window_nll")),
             f"(ppl {ppl_nuevo['ppl']:.3f} vs {ppl_viejo['ppl']:.3f}, {ppl_nuevo['n_windows']} ventanas)")

    # ------------------------------------------------------------------ E3
    titulo("E3  rutas de expertos")
    a = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    b = np.array([[1, 0], [2, 4], [6, 7], [6, 7]])     # igual (top-1 cambia), 1 de 2, 0 de 2, igual
    r = R.comparar_rutas({"model.layers.0.mlp.gate": a}, {"model.layers.0.mlp.gate": b})["por_capa"][0]
    esperado = {"tasa_cambio": 0.5, "tasa_cambio_top1": 0.5, "solape": (1 + 0.5 + 0 + 1) / 4,
                "jaccard": (1 + 1 / 3 + 0 + 1) / 4}
    chequear("comparar_rutas == cálculo a mano", all(abs(r[k] - v) < 1e-12 for k, v in esperado.items()), str(r))
    rut = ["--rutas", "c4-en", "--rutas-ref", os.path.join(out, "tiny-OLMoE_bf16"), "--device", "cpu", "--out", out,
           *textos]
    correr("evaluar.py", "--model", mdir, *rut)
    correr("evaluar.py", "--model", mdir, *rut, "--rutas-batch", "1")
    correr("evaluar.py", "--model", mdir, "--rtn-bits", "2", *rut)
    ref, meta = R.cargar_rutas(os.path.join(out, "tiny-OLMoE_bf16", "rutas_c4-en_16x2048_bs2.npz"))
    forma = {k: v.shape for k, v in ref.items()}
    chequear("2 enrutadores, top-2, todos los tokens",
             len(ref) == 2 and all(s == (meta["ventanas"] * 2048, 2) for s in forma.values()), str(forma))
    ruido = json.load(open(os.path.join(out, "tiny-OLMoE_bf16", "rutas_c4-en_16x2048_bs1_resumen.json")))
    rtn2 = json.load(open(os.path.join(out, G.run_tag(mdir, "rtn", 2, 0), "rutas_c4-en_16x2048_bs2_resumen.json")))
    chequear("ruido (bf16 lote 1 vs lote 2): tasa pequeña", ruido["media"]["tasa_cambio"] < 0.05,
             f"({ruido['media']['tasa_cambio']:.4f})")
    chequear("RTN w2 cambia rutas (tasa > ruido)", rtn2["media"]["tasa_cambio"] > ruido["media"]["tasa_cambio"],
             f"({rtn2['media']['tasa_cambio']:.4f})")
    chequear("bf16 no tiene resumen contra sí mismo",
             not os.path.exists(os.path.join(out, "tiny-OLMoE_bf16", "rutas_c4-en_16x2048_bs2_resumen.json")))

    # ------------------------------------------------------------------ E4
    titulo("E4  opciones nuevas")
    mm = E.parse_max_memory("0:42GiB,1:24GiB,cpu:100GiB")
    chequear("parse_max_memory", mm == {0: "42GiB", 1: "24GiB", "cpu": "100GiB"}, str(mm))
    chequear("max_memory -> device_map sequential",
             E.mapa_dispositivos("auto", mm) == {"device_map": "sequential", "max_memory": mm}
             and E.mapa_dispositivos("auto", None) == {"device_map": "auto"})
    import cola_eval as C  # noqa: E402
    chequear("parse_gptq", C.parse_gptq("4:0, 4:1,4:2") == [(4, 0), (4, 1), (4, 2)] and C.parse_gptq("") == [])
    r = subprocess.run([sys.executable, os.path.join(SRC, "cola_eval.py"), "--modelos", mdir, "--batch-size", "2",
                        "--batch-ruido", "2", "--dry-run"], capture_output=True, text=True)
    chequear("--batch-ruido igual al lote -> error", r.returncode != 0 and "batch-ruido" in r.stderr)
    chequear("MGSM en los grupos por defecto", any("mgsm_native_cot_es" in g for g in C.EVALS_POR_DEFECTO))

    # ------------------------------------------------------------------ E5
    titulo("E5  cola_eval.py de punta a punta")
    out2 = os.path.join(d, "cola")
    os.makedirs(out2)
    os.rename(gptq, os.path.join(out2, os.path.basename(gptq)))
    gptq2 = os.path.join(out2, os.path.basename(gptq))
    for p in glob.glob(os.path.join(gptq2, "eval_*")) + glob.glob(os.path.join(gptq2, "ppl_*")):
        os.remove(p)
    cola = ["--modelos", mdir, "--calib", "local", "--gptq", "2:0", "--out", out2, "--include-path", tareas,
            "--evals", f"{g1}|2|", "--evals", f"{g2}|2|", "--batch-size", "4", "--multilingue", "OLMoE",
            "--borrar", *textos]
    s = correr("cola_eval.py", *cola, cwd=d)
    print(s[-1500:])
    carpetas = ["tiny-OLMoE_bf16"] + [G.run_tag(mdir, "rtn", b, 0) for b in (8, 4, 3, 2)] + [os.path.basename(gptq)]
    ok_piezas = True
    for c in carpetas:
        f = set(os.listdir(os.path.join(out2, c)))
        nec = {G.eval_basename(t, 2, 4, None) + "_samples.jsonl.gz" for t in (g1, g2)}
        nec |= {"rutas_c4-en_16x2048_bs2.npz", "rutas_c4-es_16x2048_bs2.npz", "ppl_c4-es_256x2048.json"}
        if not c.startswith("tiny-OLMoE_rtn"):
            nec.add("ppl_c4-en_256x2048.json")
        if not nec <= f:
            ok_piezas = False
            print("   faltan en", c, sorted(nec - f))
        if c.startswith("tiny-OLMoE_rtn") and "ppl_c4-en_256x2048.json" in f:
            ok_piezas = False
            print("   RTN no debía medir ppl C4-en:", c)
    chequear("todas las piezas de las 6 configuraciones", ok_piezas)
    f = set(os.listdir(os.path.join(out2, "tiny-OLMoE_bf16")))
    chequear("ruido: lote 2 y rutas con lote 1 (+ resumen)",
             {G.eval_basename(g1, 2, 2, None) + "_samples.jsonl.gz", "rutas_c4-en_16x2048_bs1_resumen.json"} <= f)
    chequear("--borrar quitó quant.safetensors de la GPTQ", not os.path.exists(os.path.join(gptq2, "quant.safetensors")))
    tsv = open(os.path.join(d, "logs", "cola_eval.tsv")).read().splitlines()
    chequear("registro: 7 configuraciones ok", sum("\tok\t" in x for x in tsv) == 7, f"({len(tsv) - 1} filas)")
    s = correr("cola_eval.py", *cola, cwd=d)
    chequear("relanzar -> nada pendiente", "nada pendiente" in s)
    s = correr("cola_eval.py", *cola, "--dry-run", cwd=d)
    chequear("--dry-run lista las 7 como hechas", s.count(" hecho") == 7)

    # ------------------------------------------------------------------ E6
    titulo("E6  analisis.py sobre las salidas de cola_eval.py")
    import analisis as A  # noqa: E402
    inv = A.buscar_configuraciones(out2)
    chequear("inventario: 7 configuraciones x 2 grupos de eval", (inv.tipo == "eval").sum() == 14)
    pref = A.correr_comparaciones(out2, os.path.join(d, "comp"), boot=200)
    comp = A.cargar_comparaciones(os.path.join(d, "comp"))
    idi = A.cargar_comparaciones(os.path.join(d, "comp"), "_idioma")
    cfgs = set(comp.config)
    chequear("comparaciones: 2 grupos, 6 configuraciones (4 RTN, GPTQ, ruido)",
             len(pref) == 2 and len(cfgs) == 6 and "ruido (bf16, lote 2)" in cfgs and "gptq w2g32 local s0" in cfgs,
             str(sorted(cfgs)))
    chequear("es - en pareado en opción múltiple", (idi[idi.benchmark == "toy_mc"].pareado == True).all()  # noqa: E712
             and len(idi[idi.benchmark == "toy_mc"]) == 6)
    ppl = A.cargar_ppl_eval(out2)
    chequear("perplejidades: bf16 en+es, 4 RTN es, GPTQ en+es = 8", len(ppl) == 8, str(len(ppl)))
    rut = A.cargar_rutas(out2)
    chequear("rutas: 5 cuantizadas + ruido, 2 corpus, 2 capas = 24 filas",
             len(rut) == 24 and rut[rut.config.str.startswith("ruido")].lote.eq(1).all(), str(len(rut)))

    # ------------------------------------------------------------------ E7
    titulo("E7  lote por grupo (opción múltiple lote 2, generativa lote 8)")
    out3 = os.path.join(d, "cola_lotes")
    cola3 = ["--modelos", mdir, "--gptq", "", "--sin-rtn", "--sin-ppl", "--sin-rutas", "--out", out3,
             "--include-path", tareas, "--batch-size", "2", "--evals", f"{g1}|2|", "--evals", f"{g2}|2||8", *textos]
    s = correr("cola_eval.py", *cola3, cwd=d)
    f = set(os.listdir(os.path.join(out3, "tiny-OLMoE_bf16")))
    esperados = {G.eval_basename(g1, 2, 2, None), G.eval_basename(g1, 2, 1, None),
                 G.eval_basename(g2, 2, 8, None), G.eval_basename(g2, 2, 4, None)}
    chequear("archivos: mc lote 2 y 1 (ruido), gen lote 8 y 4 (ruido)",
             {e + "_samples.jsonl.gz" for e in esperados} <= f, str(sorted(x for x in f if x.endswith(".gz"))))
    j = json.load(open(os.path.join(out3, "tiny-OLMoE_bf16", G.eval_basename(g2, 2, 8, None) + ".json")))
    chequear("el .json registra el lote del grupo", j["batch_size"] == 8)
    s = correr("cola_eval.py", *cola3, cwd=d)
    chequear("relanzar -> nada pendiente", "nada pendiente" in s)
    pref = A.correr_comparaciones(out3, os.path.join(d, "comp3"), boot=100)
    comp3 = A.cargar_comparaciones(os.path.join(d, "comp3"))
    chequear("comparaciones: el ruido de cada grupo con su propio lote",
             sorted(set(comp3.config)) == ["ruido (bf16, lote 1)", "ruido (bf16, lote 4)"], str(sorted(set(comp3.config))))

    # ------------------------------------------------------------------ E8
    titulo("E8  generation_config.max_new_tokens del modelo no pisa max_gen_toks de lm-eval")
    import shutil
    from transformers import GenerationConfig
    mdir8 = os.path.join(d, "tiny8-OLMoE")
    shutil.copytree(mdir, mdir8)
    GenerationConfig(max_new_tokens=2048, do_sample=False).save_pretrained(mdir8)   # como Qwen3-Base
    out8 = os.path.join(d, "gen8")
    s = correr("evaluar.py", "--model", mdir8, "--evals", f"{g2}|2|", "--batch-size", "4", "--device", "cpu",
               "--out", out8, "--include-path", tareas)
    chequear("avisa que anuló max_new_tokens=2048", "max_new_tokens=2048 del modelo anulado" in s)
    chequear("sin el aviso de transformers 'Both max_new_tokens'", "Both `max_new_tokens`" not in s)
    nombre = G.eval_basename(g2, 2, 4, None)
    nuevo = muestras(os.path.join(out8, "tiny8-OLMoE_bf16", nombre + "_samples.jsonl.gz"))
    viejo = muestras(os.path.join(out, "tiny-OLMoE_bf16", nombre + "_samples.jsonl.gz"))
    chequear("respuestas idénticas a las del modelo sin generation_config",
             [x["resps"] for x in nuevo] == [x["resps"] for x in viejo], f"({len(nuevo)} ítems)")
    j = json.load(open(os.path.join(out8, "tiny8-OLMoE_bf16", nombre + ".json")))
    chequear("el .json registra el valor anulado", j.get("max_new_tokens_modelo_anulado") == 2048)

print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))
sys.exit(1 if fallos else 0)
