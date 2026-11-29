#!/usr/bin/env python3
"""
quantize_rtn.py - Simulated weight-only RTN quantization + C4 perplexity.

Project: Cuantización post-entrenamiento en LLMs densos y MoE (NLP, Uniandes).

One run = one configuration:
  1. load the model in BF16
  2. quantize every selected nn.Linear weight IN PLACE (quantize -> dequantize,
     "cuantización simulada"), with round-to-nearest ("redondeo al más cercano")
  3. verify the quantization really happened (level counts, coverage of experts)
  4. evaluate perplexity / bits-per-byte on C4 validation (GPTQ protocol)
  5. append one JSON line with config + diagnostics + metrics to --out

Nothing is written to disk except the JSON line, so a run costs no disk space.

Design notes
- Quantizer convention = GPTQ's min-max quantizer (zero always representable),
  so "RTN" here is the same RTN baseline used in the GPTQ / AWQ papers.
- Weight-only real kernels also dequantize to BF16 before the matmul, so
  storing the dequantized weights in BF16 matches deployment numerics.
- Requires transformers < 5. In v5, MoE experts are fused 3-D nn.Parameter
  tensors, not nn.Linear; the script refuses to run if it finds any, so the
  experts can never be silently skipped.
- Kept in BF16 by default: embeddings (not nn.Linear), lm_head, and the MoE
  router ("enrutador", module `mlp.gate`). Use --quantize-router for the
  router ablation and --exclude REGEX for others (e.g. --exclude self_attn).
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTER_RE = r"\.mlp\.gate$"   # OLMoE and Qwen3-MoE router; does NOT match mlp.gate_proj
LM_HEAD_RE = r"(^|\.)lm_head$"


# --------------------------------------------------------------------------- #
# Quantization
# --------------------------------------------------------------------------- #
def _as_groups(W: torch.Tensor, granularity: str, group_size: int) -> torch.Tensor:
    """Reshape a [out, in] weight so each row is one quantization group.

    Args:
        W: Weight matrix ``[out, in]``.
        granularity: ``"tensor"``, ``"channel"`` or ``"group"``.
        group_size: Columns per group (only for ``"group"``).

    Returns:
        View of ``W`` with one group per row.

    Raises:
        ValueError: If ``in`` is not divisible by ``group_size`` or the granularity is unknown.
    """
    out_f, in_f = W.shape
    if granularity == "tensor":
        return W.reshape(1, -1)
    if granularity == "channel":           # one scale per output channel (row)
        return W
    if granularity == "group":             # rows split into contiguous blocks
        if in_f % group_size != 0:
            raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
        return W.reshape(-1, group_size)
    raise ValueError(granularity)


@torch.no_grad()
def fake_quant_(weight: torch.Tensor, bits: int, granularity: str,
                group_size: int, sym: bool) -> float:
    """Quantize-dequantize ``weight`` in place (simulated RTN).

    Args:
        weight: Weight tensor ``[out, in]`` (modified in place).
        bits: Bits per weight.
        granularity: ``"tensor"``, ``"channel"`` or ``"group"``.
        group_size: Columns per group.
        sym: Symmetric quantizer if True, asymmetric (zero-point) otherwise.

    Returns:
        Relative Frobenius error ``||W_q - W|| / ||W||``.
    """
    W = weight.detach().float()
    Wg = _as_groups(W, granularity, group_size)
    maxq = 2 ** bits - 1

    xmin = Wg.amin(dim=1, keepdim=True).clamp(max=0)
    xmax = Wg.amax(dim=1, keepdim=True).clamp(min=0)
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        xmin = -xmax
    dead = (xmin == 0) & (xmax == 0)       # all-zero group: avoid scale = 0
    xmin = torch.where(dead, -torch.ones_like(xmin), xmin)
    xmax = torch.where(dead, torch.ones_like(xmax), xmax)

    scale = (xmax - xmin) / maxq
    if sym:
        zero = torch.full_like(scale, (maxq + 1) / 2)
    else:
        zero = torch.round(-xmin / scale)

    q = torch.clamp(torch.round(Wg / scale) + zero, 0, maxq)
    Wdq = (scale * (q - zero)).reshape(W.shape)

    rel_err = ((Wdq - W).norm() / W.norm().clamp(min=1e-12)).item()
    weight.copy_(Wdq.to(weight.dtype))
    return rel_err


def effective_bits(bits: int, granularity: str, group_size: int, in_f: int, numel: int) -> float:
    """Storage bits per weight incl. one 16-bit scale + one b-bit zero-point per group.

    Same convention as the team's table: w4g64 -> 4 + 20/64 = 4.31.

    Args:
        bits: Bits per weight.
        granularity: ``"tensor"``, ``"channel"`` or ``"group"``.
        group_size: Columns per group.
        in_f: Input features of the matrix.
        numel: Number of elements of the matrix.

    Returns:
        Effective bits per weight.
    """
    meta = 16 + bits
    if granularity == "tensor":
        return bits + meta / numel
    if granularity == "channel":
        return bits + meta / in_f
    return bits + meta / group_size


@torch.no_grad()
def weight_stats(W: torch.Tensor):
    """Excess kurtosis ('curtosis') and outlier ratio max|w|/std of one matrix.

    Args:
        W: Weight matrix.

    Returns:
        Tuple ``(excess_kurtosis, max_abs_over_std)``.
    """
    x = W.detach().float().flatten()
    mu, sd = x.mean(), x.std()
    kurt = (((x - mu) / sd) ** 4).mean().item() - 3.0
    return kurt, (x.abs().max() / sd).item()


def category(name: str) -> str:
    """Category of an ``nn.Linear`` by its name (router, expert, attention, dense MLP, ...).

    Args:
        name: Module name, e.g. ``model.layers.0.mlp.experts.3.up_proj``.

    Returns:
        One of ``lm_head``, ``router``, ``shared_expert``, ``expert``, ``attention``,
        ``dense_mlp`` or ``other``.
    """
    if re.search(LM_HEAD_RE, name):
        return "lm_head"
    if re.search(ROUTER_RE, name):
        return "router"
    if ".shared_expert" in name:
        return "shared_expert"
    if ".experts." in name:
        return "expert"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "dense_mlp"
    return "other"


def check_no_fused_experts(model: nn.Module):
    """Abort if the model has >= 3-D weights outside ``nn.Linear`` (fused MoE experts).

    Args:
        model: Loaded model.

    Raises:
        SystemExit: If fused experts are found (transformers >= 5).
    """
    linear_params = set()
    for m in model.modules():
        if isinstance(m, nn.Linear):
            linear_params.add(id(m.weight))
    bad = [(n, tuple(p.shape)) for n, p in model.named_parameters()
           if p.dim() >= 3 and id(p) not in linear_params]
    if bad:
        sys.exit(
            "ABORT: found weight tensors with >=3 dims outside nn.Linear "
            f"(fused MoE experts?): {bad[:3]} ... ({len(bad)} total).\n"
            "This script needs transformers<5, where experts are nn.Linear. "
            "Run: uv pip install 'transformers==4.57.6'")


@torch.no_grad()
def quantize_model(model, args):
    """Quantize every selected ``nn.Linear`` of the model in place and collect diagnostics.

    Args:
        model: Model in BF16.
        args: Command-line arguments (``bits``, ``granularity``, ``group_size``, ``scheme``,
            ``quantize_router``, ``exclude``, ``weight_stats``).

    Returns:
        Dict with per-category counts and errors, level checks, estimated size and
        average bits per linear weight.

    Raises:
        SystemExit: If a group has more than ``2^bits`` levels or experts were skipped.
    """
    excludes = [LM_HEAD_RE] + ([] if args.quantize_router else [ROUTER_RE]) + args.exclude
    sym = args.scheme == "sym"

    per_cat = defaultdict(lambda: {"n_linear": 0, "n_quantized": 0, "params": 0,
                                   "params_quantized": 0, "rel_err_sum": 0.0,
                                   "kurt_sum": 0.0, "outlier_sum": 0.0})
    total_bits = 0.0
    total_params = 0
    level_checks = []

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        cat = category(name)
        c = per_cat[cat]
        W = mod.weight
        c["n_linear"] += 1
        c["params"] += W.numel()
        if args.weight_stats:
            k, o = weight_stats(W)
            c["kurt_sum"] += k
            c["outlier_sum"] += o

        if any(re.search(rx, name) for rx in args.exclude):
            c["n_excluded_by_user"] = c.get("n_excluded_by_user", 0) + 1
        skip = args.bits >= 16 or any(re.search(rx, name) for rx in excludes)
        if skip:
            total_bits += 16 * W.numel()
            total_params += W.numel()
            continue

        rel = fake_quant_(W, args.bits, args.granularity, args.group_size, sym)
        c["n_quantized"] += 1
        c["params_quantized"] += W.numel()
        c["rel_err_sum"] += rel
        total_bits += effective_bits(args.bits, args.granularity, args.group_size,
                                     W.shape[1], W.numel()) * W.numel()
        total_params += W.numel()

        # Sanity check on the first quantized matrix of each category:
        # every group must contain at most 2^bits distinct values.
        if c["n_quantized"] == 1:
            G = _as_groups(W.detach().float(), args.granularity, args.group_size)
            rows = G[: min(64, G.shape[0])]
            max_levels = max(int(torch.unique(r).numel()) for r in rows)
            ok = max_levels <= 2 ** args.bits
            level_checks.append({"module": name, "max_levels": max_levels,
                                 "allowed": 2 ** args.bits, "ok": ok})
            if not ok:
                sys.exit(f"ABORT: {name} has {max_levels} levels > 2^{args.bits}")

    # Non-Linear params (embeddings, norms) stay BF16
    seen = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    other = sum(p.numel() for p in model.parameters() if id(p) not in seen)
    total_bits += 16 * other

    summary = {}
    for cat, c in sorted(per_cat.items()):
        nq = max(c["n_quantized"], 1)
        nl = max(c["n_linear"], 1)
        summary[cat] = {
            "n_linear": c["n_linear"], "n_quantized": c["n_quantized"],
            "params_M": round(c["params"] / 1e6, 2),
            "params_quantized_M": round(c["params_quantized"] / 1e6, 2),
            "mean_rel_err": round(c["rel_err_sum"] / nq, 5) if c["n_quantized"] else None,
        }
        if args.weight_stats:
            summary[cat]["mean_kurtosis"] = round(c["kurt_sum"] / nl, 3)
            summary[cat]["mean_maxabs_over_std"] = round(c["outlier_sum"] / nl, 2)

    if args.bits < 16 and "expert" in per_cat:
        e = per_cat["expert"]
        if e["n_quantized"] + e.get("n_excluded_by_user", 0) != e["n_linear"]:
            sys.exit(f"ABORT: only {e['n_quantized']}/{e['n_linear']} expert linears quantized")

    all_params = sum(p.numel() for p in model.parameters())
    return {
        "per_category": summary,
        "level_checks": level_checks,
        "est_size_GB": round(total_bits / 8 / 1e9, 3),
        "avg_bits_linear": round((total_bits - 16 * other) / max(total_params, 1), 3),
        "total_params_B": round(all_params / 1e9, 3),
    }


# --------------------------------------------------------------------------- #
# Perplexity on C4 (GPTQ protocol: first docs of en/c4-validation.00000,
# joined with ' ', non-overlapping windows of seqlen tokens)
# --------------------------------------------------------------------------- #
def load_eval_text(args) -> str:
    """Evaluation text: a local file, or the first ``c4_docs`` C4 documents joined with spaces.

    Args:
        args: Namespace with ``text_file``, ``c4_file`` and ``c4_docs``.

    Returns:
        The text.
    """
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", data_files={"validation": args.c4_file}, split="validation")
    n = min(args.c4_docs, len(ds))
    return " ".join(ds[:n]["text"])


@torch.no_grad()
def eval_ppl(model, tok, text: str, args):
    """Perplexity, NLL and bits per byte on non-overlapping windows (GPTQ protocol).

    Args:
        model: Model (any device / device_map).
        tok: Its tokenizer.
        text: Evaluation text.
        args: Namespace with ``ppl_samples``, ``seqlen`` and ``batch_size``.

    Returns:
        Dict with ``nll``, ``ppl``, ``bpb``, ``n_windows``, ``n_tokens`` and the per-window
        mean NLL ``window_nll`` (for bootstrap confidence intervals).
    """
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_win = min(args.ppl_samples, ids.numel() // args.seqlen)
    if n_win < args.ppl_samples:
        print(f"[warn] only {n_win} windows of {args.seqlen} tokens available")
    ids = ids[: n_win * args.seqlen].view(n_win, args.seqlen)

    dev = model.get_input_embeddings().weight.device
    window_nll, total_nll, total_tok, total_bytes = [], 0.0, 0, 0
    for i in range(0, n_win, args.batch_size):
        batch = ids[i: i + args.batch_size].to(dev)
        logits = model(input_ids=batch, use_cache=False).logits
        logits = logits[:, :-1].float()
        labels = batch[:, 1:].to(logits.device)   # last GPU when device_map=auto
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                              reduction="none").view(labels.shape)
        for r in range(nll.shape[0]):
            s = nll[r].sum().item()
            window_nll.append(round(s / labels.shape[1], 5))
            total_nll += s
            total_tok += labels.shape[1]
            total_bytes += len(tok.decode(batch[r, 1:].tolist()).encode("utf-8"))
        del logits, nll

    mean_nll = total_nll / total_tok
    return {
        "nll": round(mean_nll, 5),
        "ppl": math.exp(mean_nll) if mean_nll < 700 else float("inf"),
        "bpb": round(total_nll / (math.log(2) * total_bytes), 5),
        "n_windows": n_win, "n_tokens": total_tok,
        "window_nll": window_nll,          # for bootstrap confidence intervals
    }


# --------------------------------------------------------------------------- #
def config_key(args) -> str:
    """Short hash identifying a configuration (to skip configs already in the results file).

    Args:
        args: Command-line arguments.

    Returns:
        12-character hex string.
    """
    d = {k: getattr(args, k) for k in ("model", "bits", "granularity", "group_size",
                                         "scheme", "quantize_router", "exclude",
                                         "c4_file", "c4_docs", "text_file",
                                         "ppl_samples", "seqlen")}
    if args.bits >= 16:
        d.update(granularity=None, group_size=None, scheme=None)
    if args.granularity != "group":
        d["group_size"] = None
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def already_done(path: str, key: str) -> bool:
    """Whether the results file already has a line with this configuration key.

    Args:
        path: JSONL results file.
        key: Output of :func:`config_key`.

    Returns:
        True if found.
    """
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any(json.loads(line).get("key") == key for line in f if line.strip())


def main():
    """Entry point: load, quantize, check, evaluate and append one JSON line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF id or local path")
    p.add_argument("--bits", type=int, default=16, choices=[16, 8, 4, 3, 2], help="16 = BF16 baseline")
    p.add_argument("--granularity", default="channel", choices=["tensor", "channel", "group"])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--scheme", default="asym", choices=["asym", "sym"])
    p.add_argument("--quantize-router", action="store_true", help="also quantize the MoE router")
    p.add_argument("--exclude", action="append", default=[], help="regex of module names to keep in BF16 (repeatable)")
    p.add_argument("--device-map", default="cuda:0", help="'cuda:0' (one GPU) or 'auto' (spread over visible GPUs)")
    p.add_argument("--c4-file", default="en/c4-validation.00000-of-00008.json.gz")
    p.add_argument("--c4-docs", type=int, default=3000, help="docs joined before truncation (prefix = GPTQ's 1100)")
    p.add_argument("--text-file", default=None, help="evaluate on this .txt instead of C4")
    p.add_argument("--ppl-samples", type=int, default=256)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--no-weight-stats", dest="weight_stats", action="store_false")
    p.add_argument("--out", default="results/ppl_c4.jsonl")
    p.add_argument("--force", action="store_true", help="rerun even if this config is already in --out")
    args = p.parse_args()

    key = config_key(args)
    if not args.force and already_done(args.out, key):
        print(f"[skip] config {key} already in {args.out}")
        return

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device_map, low_cpu_mem_usage=True)
    model.eval()
    check_no_fused_experts(model)
    t_load = time.time() - t0

    t0 = time.time()
    qinfo = quantize_model(model, args)
    t_quant = time.time() - t0
    label = "bf16" if args.bits >= 16 else f"w{args.bits}-{args.granularity}" + (
        f"{args.group_size}" if args.granularity == "group" else "") + f"-{args.scheme}"
    print(f"[{label}] quantized in {t_quant:.1f}s | est. size {qinfo['est_size_GB']} GB")
    for cat, s in qinfo["per_category"].items():
        print(f"   {cat:14s} {s['n_quantized']:>6}/{s['n_linear']:<6} linears quantized | "
              f"rel_err={s['mean_rel_err']}")

    t0 = time.time()
    text = load_eval_text(args)
    res = eval_ppl(model, tok, text, args)
    t_eval = time.time() - t0
    src = os.path.basename(args.text_file) if args.text_file else "C4"
    print(f"[{label}] {src} ppl={res['ppl']:.4f}  bpb={res['bpb']:.4f}  "
          f"({res['n_windows']}x{args.seqlen} tok, {t_eval:.0f}s)")

    row = {"key": key, "label": label, **{k: v for k, v in vars(args).items() if k not in ("force",)},
           **qinfo, **res,
           "time_s": {"load": round(t_load, 1), "quant": round(t_quant, 1), "eval": round(t_eval, 1)},
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
