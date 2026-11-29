# Evaluation plan: recommendations A–E

*Exported from the Claude Doc https://claude.ai/artifact/VfmxigyE3YdA5FKnTJrYCj (revision 14, 2026-11-29). The team agreed to follow it on 2026-11-29. The doc is the live version; this file is a snapshot.*

Keep the evaluation scope at about one day of GPU time. The L40 server is the bottleneck at about 21 hours; ml-server03 finishes in about 17, assuming only two of its A40s are free. All times are rough estimates, and the first evaluation will give real numbers.

## A. Tasks: Global-MMLU + Belebele + MGSM; drop XNLI and PAWS-X

All three have parallel English and Spanish versions, so the same question is compared across languages.

| Task | What it tests | Setup | Size per language |
| --- | --- | --- | --- |
| Global-MMLU | Knowledge (multiple choice) | 5-shot | 50 questions per subject (~2,850) |
| Belebele | Reading comprehension (multiple choice) | 5-shot | All 900 |
| MGSM | Math, generative (GSM8K translated) | 8-shot, step-by-step reasoning in the question's language | All 250 |

- **Global-MMLU at 50 per subject** is enough for flips and KL: the confidence interval on the accuracy change is about ±1 point. The full 14k per language would roughly triple the cost.
- **MGSM** is the generative task the professor asked for. Generation is slow on the 30B, but the 30B has spare time on its own server.
- **Drop XNLI and PAWS-X.** Base models of this size score near chance on them zero-shot, so their flips would mostly be noise, for about 15–20% more time.

This still gives three task types: knowledge (Global-MMLU, which can also be broken down by subject category), reading comprehension (Belebele) and generative math (MGSM).

## B. Metrics: adopt as proposed

This costs no GPU time; it is analysis only.

- **Language question:** lead with the Spanish-minus-English difference in flips and KL on Global-MMLU and Belebele, comparing the same question in both languages. Accuracy and retention (quantized ÷ bf16 accuracy) are secondary.
- **MGSM:** accuracy and flips only, since a generated answer has no option distribution for KL.
- **Noise floor:** report it alongside everything. It comes from evaluating bf16 a second time with a different batch size.

## C. Perplexity: yes, but only where it's new

Measure it in the same pass as the evaluations: the runner deletes each GPTQ checkpoint after evaluating it, so a later pass would mean uploading everything again. Cost: about 1 hour on each machine.

- **C4 English, for the 6 GPTQ configurations only.** bf16 and RTN already have C4 perplexity from the RTN grid, with the same text and windows. Add one bf16 run on the L40 to confirm the hardware difference is negligible; it should be far smaller than any quantization effect.
- **Spanish C4, for all 12 configurations of the two Qwen models only.** OLMo is English-only, so its Spanish perplexity wouldn't tell much.

## D. Spanish calibration: Qwen3-4B only

Calibrating GPTQ in English and evaluating in Spanish mixes two effects. RTN uses no calibration, so it is the control.

1. Run 6 GPTQ quantizations of Qwen3-4B at 4 bits: C4 English vs C4 Spanish, 3 seeds each. Run them on ml-server03 before the 30B evaluations, one queue per GPU: about 1 hour, so the checkpoints reach the L40 well before it gets to them.
2. Evaluate them on the L40 with Global-MMLU, Belebele and perplexity (no MGSM): about 2.2 hours.
3. Compare the Spanish-minus-English gap between the two calibrations against the spread between seeds.

Bonus: Pile (the main grid) vs C4 English also gives a calibration-domain comparison for free.

**Skip the 30B version.** It would need about 7–20 hours of quantization with 130 GB of RAM, plus about 32 GB of extra disk on the server the admins are already watching.

## E. MoE analyses: only the cheap parts

Both parts use RTN or the evaluation pass, so they need no new checkpoints and no extra disk.

- **Mixed-precision ablations, with the existing `quantize_rtn.py`:** quantize the router too vs keep it in 16 bits; quantize only the experts vs only the attention. Do this for OLMoE and Qwen3-30B at w4 and w3, with OLMo-7B as the dense comparison (MLP only vs attention only). That is about 16 perplexity runs, roughly 1–1.5 hours on ml-server03's A40s, the same hardware as the RTN grid they are compared against.
- **Expert-switching rate:** how often, per layer, the quantized model routes tokens to different experts than bf16. It is computed in the evaluation pass at about 1 minute per configuration, and needs a small new script.

## How it fits

Everything finishes in about a day, with the L40 as the critical path.

| Machine | Work | Time (rough) |
| --- | --- | --- |
| L40 server | 4 small models × 12 configs (A + C), then D's 6 checkpoints | ~21 h |
| ml-server03, GPUs 0–1 | D quantizations and the OLMoE and OLMo E ablations (~1.5 h, split across both GPUs), then Qwen3-30B × 12 configs (A + C), then its E ablations | ~17 h |

If all four A40s turn out to be free, run D and the OLMoE and OLMo ablations on GPUs 2–3 alongside the 30B instead; ml-server03 then finishes in about 15 hours.

Disk stays within what the rotation plan already handles. The only addition is D's 12 GB, which passes through ml-server03 on its way to the L40.

**If it runs late, cut in this order:**

1. MGSM on the 30B (saves about 6 hours; only useful if ml-server03 is the one running behind).
2. Global-MMLU down to 30 questions per subject (saves about 15% everywhere).
3. D down to 2 seeds.

If cloud free tiers end up being used, evaluate whole models there, never a single configuration of a model: all configurations of a model must run on the same GPU type.

## Code changes needed before launch

These are script changes, not group decisions.

- **30B batch size.** lm-eval computes fp32 log-probabilities over the full vocabulary for every token. With Qwen's 152k-token vocabulary and the longest 5-shot Global-MMLU prompts, a batch of 8 needs roughly 30 GB for that alone, on top of about 30 GB of weights on the last of two A40s, so it would run out of memory on the first batch. Fix: batch 4 on GPUs 0–1, with about two-thirds of the layers on GPU 0 so that GPU 1, which computes the log-probabilities, keeps room for them. That needs a `max_memory` option in the loader. The noise-floor run must then use batch 2; today it is fixed at 4 and would be silently skipped. If batch 4 still runs out of memory, batch 2 works (noise floor at batch 1) but stretches ml-server03 to about 22 hours, past the L40; then cut MGSM on the 30B first.
- **Load each model once per configuration** for all task groups instead of once per group. That saves about an hour of reloading on the 30B.
- **Add the perplexity (C) and expert-switching (E) measurements** to the evaluation pass.
