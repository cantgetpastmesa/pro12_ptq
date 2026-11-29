"""
Pruebas en CPU (sin red) de src/datos.py y src/analisis.py.

  D1  indices_calibracion() produce EXACTAMENTE las secuencias de inc_rtn_gptq.calib_batches()
  D2  subconjunto_mmlu(): los primeros `limite` ítems por materia, con doc_id por materia
  D3  verificar_paralelo(): detecta un ítem desalineado
  D4  analisis.ic_delta_nll(): IC bootstrap pareado contiene el valor exacto en un caso simple
  D5  analisis.bits_efectivos() y tamano_gb() con los tres convenios

Uso: python tests/prueba_datos.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import analisis as A  # noqa: E402
import datos as D  # noqa: E402

fallos = []


def chequear(nombre, ok, detalle=""):
    """Registra y muestra el resultado de una comprobación.

    Args:
        nombre: Etiqueta.
        ok: Si pasó.
        detalle: Texto adicional.
    """
    print(f"{nombre:60s} {'OK' if ok else 'FALLO'} {detalle}")
    if not ok:
        fallos.append(nombre)


# ---------------------------------------------------------------- D1
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

import inc_rtn_gptq as G  # noqa: E402

rnd = np.random.default_rng(0)
palabras = "el gato come pescado y la casa es azul the cat eats fish and house is blue".split()
docs = [" ".join(rnd.choice(palabras, size=int(rnd.integers(5, 400)))) for _ in range(300)]
tk = Tokenizer(models.BPE())
tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
tk.train_from_iterator(docs, trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
tok.add_special_tokens({"eos_token": "<eos>"})
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "c.jsonl")
    with open(p, "w") as f:
        for t in docs:
            f.write(json.dumps({"text": t}) + "\n")
    G.CALIB_SETS["local"] = dict(path="json", data_files={"train": p}, split="train")
    for seed in (0, 1):
        ref = G.calib_batches(tok, n=16, seqlen=128, seed=seed, calib="local")
        seqs, usados = D.indices_calibracion(docs, tok, n=16, seqlen=128, seed=seed)
        igual = all(torch.equal(r[0], torch.tensor(s)) for r, s in zip(ref, seqs)) and len(ref) == len(seqs)
        chequear(f"D1 semilla {seed}: mismas secuencias que calib_batches", igual, f"({len(usados)} documentos)")

# ---------------------------------------------------------------- D2 / D3
df = pd.DataFrame({"orden": range(9), "subject": list("aaabbbbcc"), "sample_id": [f"x{i}" for i in range(9)]})
sub = D.subconjunto_mmlu(df, limite=2)
chequear("D2 primeros 2 por materia", sub.sample_id.tolist() == ["x0", "x1", "x3", "x4", "x7", "x8"]
         and sub.doc_id.tolist() == [0, 1, 0, 1, 0, 1])
es = sub.copy()
es.loc[3, "sample_id"] = "otro"
v = D.verificar_paralelo(sub, es, "sample_id", por=["subject", "doc_id"])
chequear("D3 detecta 1 de 6 desalineado", v["coinciden"] == 5 and abs(v["fraccion"] - 5 / 6) < 1e-12, str(v))

# ---------------------------------------------------------------- D4
ref = np.full(200, 2.0)
q = ref + np.r_[np.full(100, 0.1), np.full(100, 0.3)]          # Δ medio exacto = 0.2
r = A.ic_delta_nll(ref, q, B=2000, semilla=0)
chequear("D4 IC pareado contiene 0.2 y el cociente de ppl = e^0.2",
         r["delta_inf"] < 0.2 < r["delta_sup"] and abs(r["cociente_ppl"] - np.exp(0.2)) < 1e-12, str(r))

# ---------------------------------------------------------------- D5
chequear("D5 bits efectivos (formato guardado, b + 24/g)",
         [round(A.bits_efectivos(b, g, "guardado"), 3) for b, g in [(8, 128), (4, 64), (3, 64), (2, 32)]]
         == [8.188, 4.375, 3.375, 2.75])
chequear("D5 bits efectivos (convenio de la grilla, b + (16+b)/g)",
         [round(A.bits_efectivos(b, g, "grilla"), 2) for b, g in [(8, 128), (4, 64), (3, 64), (2, 32)]]
         == [8.19, 4.31, 3.30, 2.56])
fila = {"bits": 4, "granularity": "group", "group_size": 64, "total_params_B": 1.0,
        "per_category": {"a": {"params_quantized_M": 600.0}, "b": {"params_quantized_M": 0.0}}}
chequear("D5 tamaño: 0.6e9 pesos a 4.375 b + 0.4e9 a 16 b", abs(A.tamano_gb(fila) - (0.6 * 4.375 + 0.4 * 16) / 8) < 1e-9)

print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))
sys.exit(1 if fallos else 0)
