#!/usr/bin/env bash
# Full RTN grid for one model: BF16 baseline + {8,4,3,2} bits x {channel, group128, tensor}
# + the INC grid's cells (w4g64, w3g64, w2g32; w8g128 is already above) + group32 at 4 and 3.
# The INC cells give the same integer codes as inc_rtn_gptq.py's RTN, so their perplexities
# must match the INC pipeline's: a free cross-check of it.
# One results file per model (results/<model>.jsonl); configs already in it are skipped,
# so you can stop and relaunch at any time.
#
# Usage:  CUDA_VISIBLE_DEVICES=1 bash scripts/run_grid.sh allenai/OLMoE-1B-7B-0125 [extra args]
#   (run from the project root or from a flat server folder; quantize_rtn.py is looked up in
#    $SRC, else next to this script, else in ../src)
#   extra args go to every run, e.g.  --device-map auto   or   --quantize-router
set -uo pipefail                 # no -e: one failing config (e.g. OOM) must not stop the grid
MODEL="$1"; shift
EXTRA=("$@")
TAG=$(basename "$MODEL")
OUT="results/${TAG}.jsonl"
mkdir -p logs results
AQUI="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${SRC:-}" ]; then
  if [ -f "$AQUI/quantize_rtn.py" ]; then SRC="$AQUI"; else SRC="$AQUI/../src"; fi
fi

run() {
  echo "=== $(date '+%F %T') $TAG $*" | tee -a "logs/${TAG}.log"
  python "$SRC/quantize_rtn.py" --model "$MODEL" --out "$OUT" "$@" "${EXTRA[@]}" 2>&1 | tee -a "logs/${TAG}.log"
}

run --bits 16
for b in 8 4 3 2; do
  for g in channel group tensor; do
    run --bits "$b" --granularity "$g" --group-size 128
  done
done
run --bits 4 --granularity group --group-size 64
run --bits 3 --granularity group --group-size 64
run --bits 2 --granularity group --group-size 32
for b in 4 3; do
  run --bits "$b" --granularity group --group-size 32
done
echo "=== grid finished for $TAG"
