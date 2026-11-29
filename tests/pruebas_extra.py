"""
Pruebas adicionales en CPU para inc_rtn_gptq.py (complementan diagnostico_inc.py).

  T1  modelos densos (arquitecturas OLMo2 y Qwen3) se cuantizan completos
  T2  GPTQ usa la MISMA cuadrícula (escalas y zero-points) que RTN en todas las capas,
      incluidas las de in_features > 2048
  T3  pack/unpack de códigos y guardar -> cargar son exactos
  T4  RTN de INC == cuantizador de referencia de GPTQ (implementado aquí, 10 líneas)
  T5  un experto sin tokens de calibración no queda en ceros (PARCHE 5) y queda igual a RTN
  T6  `quantize` completo de punta a punta sobre un modelo local (calibración local en JSON),
      incluido meta.json y load_quantized
  T7  RTN en memoria (eval --rtn-bits) idéntico bit a bit al RTN de INC guardado y cargado

Uso: CUDA_VISIBLE_DEVICES="" python tests/pruebas_extra.py     (importa ../src/inc_rtn_gptq.py; ~1-2 min en CPU)
"""
import copy
import json
import os
import re
import sys
import tempfile
import types

import torch
import torch.nn as nn
from transformers import (AutoTokenizer, Olmo2Config, Olmo2ForCausalLM, OlmoeConfig, OlmoeForCausalLM,
                          PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig,
                          Qwen3MoeForCausalLM)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import inc_rtn_gptq as G
from neural_compressor.torch.algorithms.weight_only.modules import INCWeightOnlyLinear
from neural_compressor.torch.quantization import convert, prepare

VOCAB, L, E = 512, 2, 8
torch.manual_seed(1)
CALIB = [torch.randint(0, VOCAB, (1, 128)) for _ in range(16)]
fallos = []


def tiny(kind):
    """Modelo diminuto (pesos aleatorios) con la arquitectura pedida.

    Args:
        kind: ``"olmoe"``, ``"qwen3moe"``, ``"olmo2"`` o ``"qwen3"``.

    Returns:
        Modelo en fp32, en modo eval.

    Raises:
        ValueError: Si ``kind`` no es ninguna de las anteriores.
    """
    torch.manual_seed(0)
    if kind == "olmoe":
        return OlmoeForCausalLM(OlmoeConfig(vocab_size=VOCAB, hidden_size=256, intermediate_size=128,
                                            num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=4,
                                            num_experts=E, num_experts_per_tok=2)).float().eval()
    if kind == "qwen3moe":
        return Qwen3MoeForCausalLM(Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=256, intermediate_size=256,
                                                  moe_intermediate_size=128, num_hidden_layers=L,
                                                  num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                                                  num_experts=E, num_experts_per_tok=2, decoder_sparse_step=1,
                                                  mlp_only_layers=[])).float().eval()
    # densos con intermediate 2560 > 2048: down_proj tiene más columnas que el bloque anterior
    if kind == "olmo2":
        return Olmo2ForCausalLM(Olmo2Config(vocab_size=VOCAB, hidden_size=256, intermediate_size=2560,
                                            num_hidden_layers=L, num_attention_heads=4,
                                            num_key_value_heads=4)).float().eval()
    if kind == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(vocab_size=VOCAB, hidden_size=256, intermediate_size=2560,
                                            num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2,
                                            head_dim=64, tie_word_embeddings=True)).float().eval()
    raise ValueError(kind)


def quantize(model, method, bits):
    """Cuantiza con INC usando la configuración de la grilla (GPTQ con calibración aleatoria).

    Args:
        model: Modelo en fp32.
        method: ``"rtn"`` o ``"gptq"``.
        bits: Bits de los pesos.

    Returns:
        Modelo convertido por INC.
    """
    cfg = G.make_config(method, bits)
    if method == "rtn":
        return convert(prepare(model, cfg))
    model = prepare(model, cfg)
    for b in CALIB:
        model(b)
    return convert(model)


def qmods(m):
    """Capas INC de un modelo.

    Args:
        m: Modelo convertido.

    Returns:
        ``{nombre: INCWeightOnlyLinear}``.
    """
    return {n: x for n, x in m.named_modules() if isinstance(x, INCWeightOnlyLinear)}


def titulo(t):
    """Imprime un encabezado de sección."""
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# --------------------------------------------------------------------------- T1
titulo("T1  modelos densos: todas las nn.Linear menos lm_head cuantizadas (w4)")
for kind in ["olmo2", "qwen3"]:
    for method in ["rtn", "gptq"]:
        q = qmods(quantize(tiny(kind), method, 4))
        ok = len(q) == L * 7 and not any("lm_head" in n for n in q)
        print(f"{kind:6s} {method:4s}: {len(q)} capas cuantizadas (esperadas {L * 7}) -> {'OK' if ok else 'FALLO'}")
        if not ok:
            fallos.append(f"T1 {kind} {method}")

# --------------------------------------------------------------------------- T2
titulo(f"T2  misma cuadrícula GPTQ vs RTN (block_size={G.BLOCK_SIZE})")
for kind in ["olmoe", "olmo2"]:
    for bits in [4, 2]:
        rtn = qmods(quantize(tiny(kind), "rtn", bits))
        gq = qmods(quantize(tiny(kind), "gptq", bits))
        distintas = [(n, x.in_features) for n, x in gq.items()
                     if not all(torch.equal(a, b) for a, b in zip(G.int_codes(x)[1:], G.int_codes(rtn[n])[1:]))]
        codigos = sum(not torch.equal(G.int_codes(x)[0], G.int_codes(rtn[n])[0]) for n, x in gq.items())
        print(f"{kind:6s} w{bits}: capas con cuadrícula distinta: {len(distintas)}/{len(gq)} | "
              f"capas donde GPTQ cambió los enteros q: {codigos}/{len(gq)}")
        if distintas or codigos == 0:
            fallos.append(f"T2 {kind} w{bits}: {distintas[:3]}")

# --------------------------------------------------------------------------- T3
titulo("T3  pack/unpack y guardar -> cargar")
for bits in [2, 3, 4, 8]:
    for n in [1, 7, 64, 1000, 4097]:
        q = torch.randint(0, 2 ** bits, (n,), dtype=torch.uint8)
        if not torch.equal(q, G.unpack_codes(G.pack_codes(q, bits), bits, n)):
            fallos.append(f"T3 pack b={bits} n={n}")
print("pack/unpack (2/3/4/8 bits, longitudes impares):", "OK" if not fallos or "T3" not in fallos[-1] else "FALLO")
for kind in ["olmoe", "qwen3"]:
    for method, bits in [("gptq", 3), ("rtn", 8)]:
        m = quantize(tiny(kind), method, bits)
        with tempfile.TemporaryDirectory() as d:
            G.save_quantized(m, d, {"model": kind})
            G.inc_to_bf16_(m)
            m = m.to(torch.bfloat16)
            nuevo = tiny(kind).to(torch.bfloat16)
            G.apply_quantized_(nuevo, d)
        a, b = m.state_dict(), nuevo.state_dict()
        malos = [k for k in b if not torch.equal(a[k], b[k])]
        malos += [k for k in a if k not in b and a[k].any()]   # inc_to_bf16_ añade sesgos en 0
        print(f"{kind:6s} {method} w{bits}: tensores distintos tras recargar: {len(malos)}")
        if malos:
            fallos.append(f"T3 {kind} {method} w{bits}")


# --------------------------------------------------------------------------- T4
def rtn_referencia(W, bits, g):
    """Cuantizador min-max asimétrico de GPTQ (Frantar et al.), por grupos de g columnas.

    Args:
        W: Peso ``[out, in]`` en fp32.
        bits: Bits.
        g: Tamaño de grupo.

    Returns:
        Enteros q ``[out, in]``.
    """
    x = W.reshape(-1, g)
    xmin, xmax = x.amin(1, keepdim=True).clamp(max=0), x.amax(1, keepdim=True).clamp(min=0)
    vacio = (xmin == 0) & (xmax == 0)
    xmin, xmax = torch.where(vacio, -1.0, xmin), torch.where(vacio, 1.0, xmax)
    maxq = 2 ** bits - 1
    s = (xmax - xmin) / maxq
    z = torch.round(-xmin / s)
    return torch.clamp(torch.round(x / s) + z, 0, maxq).reshape(W.shape)


titulo("T4  RTN de INC == cuantizador de referencia (enteros q idénticos)")
for kind in ["olmoe", "olmo2"]:
    base = tiny(kind)
    for bits in [8, 4, 3, 2]:
        q = qmods(quantize(copy.deepcopy(base), "rtn", bits))
        dif = sum((G.int_codes(x)[0] != rtn_referencia(base.get_submodule(n).weight.detach().float(),
                                                         bits, G.GROUP[bits]).to(torch.int32)).sum().item()
                  for n, x in q.items())
        print(f"{kind:6s} w{bits}g{G.GROUP[bits]}: enteros distintos: {dif}")
        if dif:
            fallos.append(f"T4 {kind} w{bits}")

# --------------------------------------------------------------------------- T5
titulo("T5  experto sin tokens de calibración (router forzado a no elegir el experto 7)")


def nunca_el_ultimo(model):
    """Registra ganchos que impiden que el router elija el último experto.

    Args:
        model: MoE diminuto.
    """
    for n, x in model.named_modules():
        if re.search(r"\.mlp\.gate$", n):
            def hook(mod, inp, out):
                """Pone un logit muy negativo al último experto.

                Args:
                    mod: Router.
                    inp: Entradas (no se usan).
                    out: Logits del router.

                Returns:
                    Logits modificados.
                """
                out = out.clone()
                out[..., E - 1] = -1e4
                return out
            x.register_forward_hook(hook)


base = tiny("olmoe")
m = copy.deepcopy(base)
nunca_el_ultimo(m)
G.COLUMNAS_MUERTAS.clear()
m = quantize(m, "gptq", 4)
rtn = qmods(quantize(copy.deepcopy(base), "rtn", 4))
ceros = sorted({re.search(r"experts\.\d+", n).group(0) for n, x in qmods(m).items()
                if ".experts." in n and not G.dequant_weight(x).any()})
igual_rtn = all(torch.equal(G.int_codes(x)[0], G.int_codes(rtn[n])[0])
                for n, x in qmods(m).items() if f"experts.{E - 1}." in n)
print(f"expertos en ceros: {ceros or 'ninguno'} | capas con columnas muertas: {len(G.COLUMNAS_MUERTAS)} "
      f"(esperadas {3 * L}) | experto {E - 1} igual a RTN: {igual_rtn}")
if ceros or not igual_rtn or len(G.COLUMNAS_MUERTAS) != 3 * L:
    fallos.append("T5")

# --------------------------------------------------------------------------- T6
titulo("T6  `quantize` de punta a punta (modelo local, calibración local) + load_quantized")
with tempfile.TemporaryDirectory() as d:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    texto = " ".join(["el gato come pescado y la casa es azul"] * 2000)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tk.train_from_iterator([texto], trainers.BpeTrainer(vocab_size=300,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    tok.add_special_tokens({"eos_token": "<eos>"})
    mdir = os.path.join(d, "tiny-olmoe")
    tiny("olmoe").to(torch.bfloat16).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    with open(os.path.join(d, "calib.jsonl"), "w") as f:
        for i in range(200):
            f.write(json.dumps({"text": f"documento {i}: " + texto[: 300 + i]}) + "\n")
    G.CALIB_SETS["local"] = dict(path="json", data_files={"train": os.path.join(d, "calib.jsonl")}, split="train")
    args = types.SimpleNamespace(model=mdir, revision=None, method="gptq", bits=4, seed=0, calib="local",
                                 nsamples=8, seqlen=128, device="cpu", out=os.path.join(d, "out"))
    G.cmd_quantize(args)
    tag = G.run_tag(mdir, "gptq", 4, 0, "local")
    meta = json.load(open(os.path.join(d, "out", tag, "meta.json")))
    model, _, _ = G.load_quantized(os.path.join(d, "out", tag), device="cpu")
    ok = (meta["n_expert_layers"] == L * E * 3 and meta["experts_with_0_tokens"] == 0
          and meta["block_size"] == G.BLOCK_SIZE and meta["dead_column_layers"] == []
          and model(CALIB[0]).logits.isfinite().all())
    print(f"tag={tag} | capas de expertos={meta['n_expert_layers']} | tokens mín. por experto="
          f"{meta['expert_tokens_min']} | carga y forward: {'OK' if ok else 'FALLO'}")
    if not ok:
        fallos.append("T6")

# --------------------------------------------------------------------------- T7
titulo("T7  RTN en memoria (eval --rtn-bits) == RTN de INC guardado y cargado, bit a bit")
for kind in ["olmoe", "qwen3moe", "qwen3"]:
    for bits in [8, 4, 3, 2]:
        base = tiny(kind).to(torch.bfloat16)            # pesos representables en bf16, como los de HF
        q = quantize(copy.deepcopy(base).float(), "rtn", bits)
        with tempfile.TemporaryDirectory() as d:
            G.save_quantized(q, d, {"model": kind})
            disco = copy.deepcopy(base)
            G.apply_quantized_(disco, d)
        memoria = copy.deepcopy(base)
        n, n_exp = G.rtn_en_memoria_(memoria, bits)
        a, b = disco.state_dict(), memoria.state_dict()
        distintos = [k for k in a if not torch.equal(a[k], b[k])]
        print(f"{kind:8s} w{bits}: tensores distintos: {len(distintos)} | capas cuantizadas en memoria: {n} "
              f"(INC: {len(qmods(q))})")
        if distintos or n != len(qmods(q)):
            fallos.append(f"T7 {kind} w{bits}: {distintos[:3]}")

print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))
