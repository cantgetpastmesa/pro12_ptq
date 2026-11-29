"""
Diagnóstico en CPU (sin GPU, sin descargar modelos) de inc_rtn_gptq.py.

Construye MoE diminutos con pesos aleatorios y la MISMA arquitectura de
transformers que OLMoE y Qwen3-MoE (2 capas, 8 expertos), los cuantiza con
RTN y GPTQ de INC a 8/4/3/2 bits y verifica:

  A. el router queda sin cuantizar                    (parche 1)
  B. GPTQ cuantiza TODAS las capas, no solo la última (parche 3)
  C. ningún experto queda en ceros                    (problema 2)
  D. la descuantización propia coincide con la de INC (parche 2, bits <= 4)
  E. a 8 bits el peso descuantizado ~ peso original   (parche 2, desbordamiento)
  F. el error en logits baja al subir bits, y GPTQ <= RTN en los datos de calibración

Requiere: torch, transformers<5, neural-compressor. Importa inc_rtn_gptq.py desde ../src.
Uso:  CUDA_VISIBLE_DEVICES="" python tests/diagnostico_inc.py          (tarda del orden de minutos en CPU)
"""
import copy
import os
import re
import sys

import torch
from transformers import OlmoeConfig, OlmoeForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import inc_rtn_gptq as G  # al importarlo se aplican los parches
from neural_compressor.torch.algorithms.weight_only.modules import INCWeightOnlyLinear
from neural_compressor.torch.quantization import convert, prepare

VOCAB, N_LAYERS, N_EXPERTS = 512, 2, 8


def tiny(kind):
    """MoE diminuto con pesos aleatorios y la arquitectura de OLMoE o Qwen3-MoE.

    Args:
        kind: ``"olmoe"`` o ``"qwen3moe"``.

    Returns:
        Modelo en fp32, en modo eval.
    """
    torch.manual_seed(0)
    if kind == "olmoe":
        cfg = OlmoeConfig(vocab_size=VOCAB, hidden_size=256, intermediate_size=128,
                          num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=4,
                          num_experts=N_EXPERTS, num_experts_per_tok=2)
        model = OlmoeForCausalLM(cfg)
    else:
        cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=256, intermediate_size=256,
                             moe_intermediate_size=128, num_hidden_layers=N_LAYERS,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                             num_experts=N_EXPERTS, num_experts_per_tok=2,
                             decoder_sparse_step=1, mlp_only_layers=[])
        model = Qwen3MoeForCausalLM(cfg)
    return model.float().eval()   # se cuantiza en fp32, se evalúa en bf16


@torch.no_grad()
def logits(model, batches):
    """Logits del modelo sobre unas secuencias, concatenados.

    Args:
        model: Modelo.
        batches: Lista de tensores de ids.

    Returns:
        Tensor con los logits.
    """
    return torch.cat([model(b).logits.float() for b in batches])


@torch.no_grad()
def run(kind, method, bits, calib):
    """Cuantiza un modelo diminuto y calcula los diagnósticos A-F.

    Args:
        kind: Arquitectura (``"olmoe"`` o ``"qwen3moe"``).
        method: ``"rtn"`` o ``"gptq"``.
        bits: Bits de los pesos.
        calib: Secuencias de calibración (GPTQ) y de evaluación de logits.

    Returns:
        Diccionario con los diagnósticos.
    """
    base = tiny(kind)
    ref = logits(copy.deepcopy(base).to(torch.bfloat16), calib)
    model = copy.deepcopy(base)
    cfg = G.make_config(method, bits)
    if method == "rtn":
        model = convert(prepare(model, cfg))
    else:
        model = prepare(model, cfg)
        for b in calib:
            model(b)
        model = convert(model)

    r = {}
    qmods = {n: m for n, m in model.named_modules() if isinstance(m, INCWeightOnlyLinear)}
    # A. router intacto
    r["routers_cuantizados"] = sum(bool(re.match(G.ROUTER, n)) for n in qmods)
    # B. todas las capas cuantizadas: por capa 4 de atención + 3 por experto
    esperado = N_LAYERS * (4 + 3 * N_EXPERTS)
    capas = sorted({int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in qmods})
    r["cuantizadas"], r["esperadas"] = len(qmods), esperado
    r["capas_tocadas"] = capas
    # D/E. descuantización propia vs INC y vs peso original (primer experto de la capa 0)
    name = next(n for n in qmods if ".experts.0." in n and "layers.0." in n)
    W_mine = G.dequant_weight(qmods[name])
    W_orig = base.get_submodule(name).weight.float()
    r["err_rel_peso"] = ((W_mine - W_orig).norm() / W_orig.norm()).item()
    if bits <= 4:
        r["dif_vs_INC_recover"] = (W_mine - qmods[name].recover().float()).abs().max().item()

    G.inc_to_bf16_(model)
    model.to(torch.bfloat16)
    # C. expertos en ceros
    r["expertos_en_cero"] = sum(1 for n, m in model.named_modules()
                                if ".experts." in n and isinstance(m, torch.nn.Linear) and not m.weight.any())
    # F. error en logits
    r["err_rel_logits"] = ((logits(model, calib) - ref).norm() / ref.norm()).item()
    return r


def main():
    """Corre todos los diagnósticos e imprime TODO OK o los fallos."""
    torch.manual_seed(1)
    calib = [torch.randint(0, VOCAB, (1, 128)) for _ in range(32)]
    fallos = []
    for kind in ["olmoe", "qwen3moe"]:
        errs = {}
        for method in ["rtn", "gptq"]:
            for bits in [8, 4, 3, 2]:
                r = run(kind, method, bits, calib)
                errs[(method, bits)] = r["err_rel_logits"]
                print(f"{kind:9s} {method:4s} w{bits}: {r}")
                if r["routers_cuantizados"]:
                    fallos.append(f"{kind} {method} w{bits}: router cuantizado")
                if r["capas_tocadas"] != list(range(N_LAYERS)) or r["cuantizadas"] != r["esperadas"]:
                    fallos.append(f"{kind} {method} w{bits}: cuantizadas {r['cuantizadas']}/{r['esperadas']}, capas {r['capas_tocadas']}")
                if r["expertos_en_cero"]:
                    fallos.append(f"{kind} {method} w{bits}: expertos en cero")
                if bits == 8 and r["err_rel_peso"] > 0.02:
                    fallos.append(f"{kind} {method} w8: error de peso {r['err_rel_peso']:.3f} (¿desbordamiento?)")
                if r.get("dif_vs_INC_recover", 0) > 1e-2:
                    fallos.append(f"{kind} {method} w{bits}: descuantización propia != INC")
        for method in ["rtn", "gptq"]:
            e = [errs[(method, b)] for b in [8, 4, 3, 2]]
            if not all(a <= b for a, b in zip(e, e[1:])):
                fallos.append(f"{kind} {method}: el error no crece al bajar bits {e}")
        for bits in [4, 3, 2]:
            if errs[("gptq", bits)] > errs[("rtn", bits)]:
                print(f"  aviso {kind} w{bits}: GPTQ no mejora a RTN en calibración "
                      f"({errs[('gptq', bits)]:.4f} vs {errs[('rtn', bits)]:.4f})")

    print("\n" + ("TODO OK" if not fallos else "FALLOS:\n  " + "\n  ".join(fallos)))


if __name__ == "__main__":
    main()
