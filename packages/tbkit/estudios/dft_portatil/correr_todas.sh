#!/usr/bin/env bash
# Corre todas las carpetas de esta solicitud, en orden, y al final el análisis.
#
#   bash correr_todas.sh                  # 4 procesos MPI, el python del sistema
#   NP=6 GPAW_PYTHON=~/gpaw/bin/python bash correr_todas.sh
#
# Se puede interrumpir (Ctrl-C) y relanzar: cada carpeta sigue donde quedó y las
# terminadas se saltan. Cada carpeta deja su salida en correr.log.
set -u
cd "$(dirname "$0")"
NP=${NP:-4}
PY=${GPAW_PYTHON:-python3}
export OMP_NUM_THREADS=1
ORDER="h2_molecula h2_grafeno h2_grafenoB h2_grafeno_con_H2 h2_grafenoB_con_H2
       bandas_tagami_8-4-2-p bandas_tagami_6-1-1-p bandas_tagami_6-1-2-p bandas_tagami_6-1-3-p
       bandas_goldberg_P_GC11 bandas_goldberg_P_GC20"
ORDER="$ORDER $(ls -d boro_* 2>/dev/null)"
"$PY" -c "import gpaw, ase" || { echo "GPAW no está en $PY: usa GPAW_PYTHON=..."; exit 1; }
"$PY" -c "import dftd3" 2>/dev/null || echo "aviso: sin dftd3 las carpetas h2_* fallarán (pip install dftd3)"
for d in $ORDER; do
  [ -f "$d/solicitud.json" ] || continue
  if [ -f "$d/resultado.json" ] && grep -q '"terminado": true' "$d/resultado.json"; then
    echo "== $d: terminada"; continue
  fi
  echo "== $d: $(date '+%F %T')"
  (cd "$d" && mpiexec -n "$NP" "$PY" run_dft.py >> correr.log 2>&1) \
    || echo "   $d falló: mira $d/correr.log"
done
if command -v uv >/dev/null; then
  (cd ../.. && uv run python estudios/dft_portatil_analizar.py estudios/dft_portatil)
fi
