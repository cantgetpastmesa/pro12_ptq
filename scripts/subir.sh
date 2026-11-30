#!/bin/bash
# subir.sh - se corre en TU MAC. Sube al servidor las carpetas GPTQ de los modelos indicados, en
# el mismo orden en que las evalúa cola_eval.py, y cada modelo solo cuando el servidor tiene
# espacio para sus checkpoints + su modelo base + un margen. No vuelve a subir lo que el servidor
# ya evaluó y borró (--borrar). Se puede cortar y volver a lanzar: retoma donde iba.
#
# Uso (en una terminal del Mac, con el Mac sin dormir):
#   caffeinate -i bash subir.sh proyecto@SERVIDOR Qwen3-4B-Base OLMoE-1B-7B-0125 OLMo-2-0425-1B OLMo-2-1124-7B
# Opcional (variables de entorno): LOCAL   carpeta local  (~/ptq_backup/modelos_cuantizados)
#                                  REMOTO  carpeta en el servidor, relativa a su home (ptq/modelos_cuantizados)
#                                  MARGEN_GB  GB libres que deben quedar (10)   ESPERA  segundos entre revisiones (300)
#                                  ORDEN   sufijos de carpeta a subir, en orden (por defecto la grilla principal)
# Cada carpeta se sube primero a <carpeta>.subiendo/ y se mueve a su lugar al terminar, así
# cola_eval.py nunca ve un quant.safetensors a medio copiar.

[ $# -ge 2 ] || { echo "uso: bash subir.sh usuario@servidor MODELO [MODELO ...]"; exit 1; }
DEST="$1"; shift
LOCAL="${LOCAL:-$HOME/ptq_backup/modelos_cuantizados}"
REMOTO="${REMOTO:-ptq/modelos_cuantizados}"
MARGEN_GB="${MARGEN_GB:-10}"
ESPERA="${ESPERA:-300}"
# una sola conexión ssh reutilizada (si pide contraseña, la pide una vez)
SSH="${SSH:-ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/subir-%r@%h-%p -o ControlPersist=yes -o ServerAliveInterval=60}"
ORDEN="${ORDEN:-w4g64_s0 w3g64_s0 w2g32_s0 w4g64_s1 w4g64_s2 w8g128_s0}"   # = PRIORIDAD_GPTQ de cola_eval.py
# Ítem D: ORDEN="w4g64_c4en_s0 w4g64_c4en_s1 w4g64_c4en_s2 w4g64_c4es_s0 w4g64_c4es_s1 w4g64_c4es_s2"

ahora() { date '+%Y-%m-%d %H:%M'; }
remoto() { $SSH "$DEST" "$1"; }
libre_gb() { remoto "df -BG --output=avail $REMOTO | tail -1 | tr -dc 0-9"; }
base_gb() {   # GB que ocupa el modelo base en la caché de HF (los OLMo están guardados en fp32)
  case "$1" in
    Qwen3-4B-Base) echo 9 ;; OLMoE-1B-7B-0125) echo 28 ;; OLMo-2-0425-1B) echo 6 ;;
    OLMo-2-1124-7B) echo 30 ;; Qwen3-30B-A3B-Base) echo 62 ;; *) echo 30 ;;
  esac
}
base_pendiente_gb() {   # 0 si el servidor ya tiene el modelo base en su caché de HF; si no, base_gb
  if [ "$(remoto "ls -d ~/.cache/huggingface/hub/models--*--$1/snapshots/*/ >/dev/null 2>&1 && echo si")" = "si" ]; then
    echo 0
  else
    base_gb "$1"
  fi
}
subir_con_reintentos() {   # $1 = carpeta
  local n=0
  until rsync -a -e "$SSH" "$LOCAL/$1/" "$DEST:$REMOTO/$1.subiendo/"; do
    n=$((n + 1)); [ $n -ge 20 ] && { echo "[$(ahora)] rsync falló 20 veces con $1; me detengo"; exit 1; }
    echo "[$(ahora)] rsync falló con $1 (intento $n); reintento en 60 s"; sleep 60
  done
  remoto "mkdir -p $REMOTO/$1 && mv $REMOTO/$1.subiendo/quant.safetensors $REMOTO/$1/ && \
          { [ -f $REMOTO/$1/meta.json ] || mv $REMOTO/$1.subiendo/meta.json $REMOTO/$1/ ; } ; rm -rf $REMOTO/$1.subiendo"
}

mkdir -p "$HOME/.ssh"
remoto "mkdir -p $REMOTO" || { echo "no pude conectarme a $DEST"; exit 1; }
echo "[$(ahora)] subiendo los meta.json (segundos): cola_eval.py lee de ahí la versión de cada modelo"
(cd "$LOCAL" && tar cf - */meta.json) | $SSH "$DEST" "cd $REMOTO && tar xf -" || exit 1

for M in "$@"; do
  pendientes=""; falta_kb=0
  for suf in $ORDEN; do
    f="${M}_gptq_${suf}"
    [ -f "$LOCAL/$f/quant.safetensors" ] || { echo "[$(ahora)] aviso: no está $LOCAL/$f/quant.safetensors"; continue; }
    estado=$(remoto "if [ -f $REMOTO/$f/quant.safetensors ]; then echo hay; \
                     elif ls $REMOTO/$f/*_samples.jsonl.gz >/dev/null 2>&1; then echo evaluado; else echo falta; fi")
    if [ "$estado" = "falta" ]; then
      pendientes="$pendientes $f"
      falta_kb=$((falta_kb + $(du -sk "$LOCAL/$f/quant.safetensors" | cut -f1)))
    fi
  done
  if [ -z "$pendientes" ]; then
    echo "[$(ahora)] $M: nada que subir (ya está en el servidor o ya se evaluó)"; continue
  fi
  avisado=0
  while :; do
    # se recalcula en cada vuelta: si cola_eval.py ya descargó la base, no hay que reservarle espacio
    necesita=$((falta_kb / 1000000 + 1 + $(base_pendiente_gb "$M") + MARGEN_GB))
    libre=$(libre_gb)
    [ -n "$libre" ] && [ "$libre" -ge "$necesita" ] && break
    if [ $avisado -eq 0 ] || [ $((avisado % 6)) -eq 0 ]; then
      echo "[$(ahora)] $M: necesito $necesita GB libres en el servidor (checkpoints + base + margen), hay ${libre:-?}; espero"
    fi
    avisado=$((avisado + 1)); sleep "$ESPERA"
  done
  echo "[$(ahora)] $M: subiendo $((falta_kb / 1000000 + 1)) GB (libres: $libre GB)"
  for f in $pendientes; do
    subir_con_reintentos "$f"
    echo "[$(ahora)]   listo $f"
  done
done
echo "[$(ahora)] todo subido."
$SSH -O exit "$DEST" 2>/dev/null
