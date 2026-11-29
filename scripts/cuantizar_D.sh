#!/usr/bin/env bash
# Ítem D (idioma de calibración): GPTQ w4g64 de Qwen3-4B-Base calibrada en C4-en o en C4-es,
# semillas 0, 1 y 2, con el MISMO commit del modelo que la grilla principal.
#
# Uso (ml-server03, una cola por GPU, dentro de tmux, desde la raíz del proyecto):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/cuantizar_D.sh c4-en
#   CUDA_VISIBLE_DEVICES=1 bash scripts/cuantizar_D.sh c4-es
# El commit se lee del meta.json de Qwen3-4B-Base_gptq_w4g64_s0 si está en modelos_cuantizados/;
# si no, se usa REVISION (por defecto el que registró la descarga de la grilla).
set -euo pipefail
CALIB="${1:?uso: bash scripts/cuantizar_D.sh c4-en|c4-es}"
AQUI="$(cd "$(dirname "$0")" && pwd)"
SRC="${SRC:-$([ -f "$AQUI/inc_rtn_gptq.py" ] && echo "$AQUI" || echo "$AQUI/../src")}"
OUT="${OUT:-modelos_cuantizados}"
META="$OUT/Qwen3-4B-Base_gptq_w4g64_s0/meta.json"
if [ -f "$META" ]; then
  REVISION=$(python -c "import json; print(json.load(open('$META'))['revision'])")
fi
REVISION="${REVISION:-906bfd4b4dc7f14ee4320094d8b41684abff8539}"
mkdir -p logs
for s in 0 1 2; do
  echo "=== $(date '+%F %T') Qwen3-4B-Base GPTQ w4 calib=$CALIB seed=$s rev=$REVISION"
  python "$SRC/inc_rtn_gptq.py" quantize --model Qwen/Qwen3-4B-Base --method gptq --bits 4 \
      --calib "$CALIB" --seed "$s" --revision "$REVISION" --out "$OUT" 2>&1 | tee "logs/D_${CALIB}_s${s}.log"
done
