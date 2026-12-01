#!/usr/bin/env bash
# Sube a Hugging Face los checkpoints GPTQ preparados por preparar_hf.py: un repositorio público
# por modelo base, <usuario>/pro12-ptq-<Modelo>-gptq. `hf upload` (huggingface_hub >= 1.0) parte
# las carpetas grandes en varios commits y se reanuda: si se corta (red, Mac dormido), basta volver
# a correr el mismo comando.
#
# Requisitos (una vez): pip install -U "huggingface_hub[cli]"   y   hf auth login
# Uso (desde la raíz del repositorio):
#   caffeinate -i bash scripts/subir_hf.sh <usuario-hf> [carpeta preparada, por defecto ~/ptq_backup/hf]
set -euo pipefail
USUARIO="${1:?uso: bash scripts/subir_hf.sh <usuario-hf> [carpeta]}"
DESTINO="${2:-$HOME/ptq_backup/hf}"
command -v hf >/dev/null 2>&1 || { echo "falta el comando hf: pip install -U 'huggingface_hub[cli]'"; exit 1; }
# Orden: de menor a mayor, para tener primero los repositorios completos más pequeños
for M in OLMo-2-0425-1B OLMo-2-1124-7B OLMoE-1B-7B-0125 Qwen3-4B-Base Qwen3-30B-A3B-Base; do
  [ -d "$DESTINO/$M" ] || { echo "[$(date '+%F %T')] no está $DESTINO/$M; se omite"; continue; }
  echo "[$(date '+%F %T')] subiendo $M -> $USUARIO/pro12-ptq-$M-gptq ($(du -sh "$DESTINO/$M" | cut -f1))"
  hf upload "$USUARIO/pro12-ptq-$M-gptq" "$DESTINO/$M" . --repo-type model --no-private \
     --commit-message "Checkpoints GPTQ de $M (PRO 12)"
  echo "[$(date '+%F %T')] $M listo"
done
echo "[$(date '+%F %T')] todo subido. Verificar antes de borrar: python scripts/verificar_hf.py --usuario $USUARIO"
