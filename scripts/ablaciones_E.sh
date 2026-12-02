#!/usr/bin/env bash
# Ítem E (ablaciones de precisión mixta, RTN + perplejidad en C4-en) con quantize_rtn.py.
# Celdas w4g64 y w3g64 de la grilla. Los resultados van a results/<modelo>.jsonl junto a la
# grilla RTN (la clave de cada configuración incluye las opciones: no se pisan).
#
#   MoE   (OLMoE, Qwen3-30B): router cuantizado | solo expertos | solo atención
#   denso (OLMo-2-7B):        solo MLP | solo atención
#
# Uso (desde la raíz del proyecto, en el mismo tipo de GPU que la grilla RTN):
#   CUDA_VISIBLE_DEVICES=2 bash scripts/ablaciones_E.sh allenai/OLMoE-1B-7B-0125
#   CUDA_VISIBLE_DEVICES=3 bash scripts/ablaciones_E.sh allenai/OLMo-2-1124-7B
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/ablaciones_E.sh Qwen/Qwen3-30B-A3B-Base --device-map auto
set -uo pipefail
MODEL="$1"; shift
EXTRA=("$@")
AQUI="$(cd "$(dirname "$0")" && pwd)"
SRC="${SRC:-$([ -f "$AQUI/quantize_rtn.py" ] && echo "$AQUI" || echo "$AQUI/../src")}"
TAG=$(basename "$MODEL")
OUT="results/${TAG}.jsonl"
mkdir -p logs results
run() {
  echo "=== $(date '+%F %T') $TAG $*" | tee -a "logs/${TAG}_E.log"
  python "$SRC/quantize_rtn.py" --model "$MODEL" --out "$OUT" --granularity group --group-size 64 "$@" "${EXTRA[@]}" \
      2>&1 | tee -a "logs/${TAG}_E.log"
}
case "$TAG" in
  *OLMoE*|*-A*B*) ABL=("--quantize-router" "--exclude self_attn" "--exclude \.mlp\.") ;;
  *)              ABL=("--exclude self_attn" "--exclude \.mlp\.") ;;
esac
for b in 4 3; do
  for a in "${ABL[@]}"; do
    # shellcheck disable=SC2086
    run --bits "$b" $a
  done
done
echo "=== ablaciones E terminadas para $TAG"
