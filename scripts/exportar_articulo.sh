#!/usr/bin/env bash
# Copia al proyecto de LaTeX lo que escribe src/articulo.py (notebook 04, sección 7):
#   resultados/articulo/generado/*  -> <proyecto>/generado/
#   resultados/articulo/figuras/*   -> <proyecto>/figuras/
# Uso (desde la raíz del repositorio): bash scripts/exportar_articulo.sh <carpeta del proyecto LaTeX>
set -euo pipefail
DEST="${1:?uso: bash scripts/exportar_articulo.sh <carpeta del proyecto LaTeX>}"
mkdir -p "$DEST/generado" "$DEST/figuras"
cp resultados/articulo/generado/* "$DEST/generado/"
cp resultados/articulo/figuras/* "$DEST/figuras/"
echo "copiado a $DEST: $(ls resultados/articulo/generado | wc -l | tr -d ' ') archivos generados, $(ls resultados/articulo/figuras | wc -l | tr -d ' ') figuras"
