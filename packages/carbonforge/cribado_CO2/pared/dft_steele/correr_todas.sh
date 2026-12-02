#!/usr/bin/env bash
# Corre todas las carpetas (GPAW, PBE-D3(BJ), ondas planas): paredes y CO2 solos primero.
#
#   NP=4 GPAW_PYTHON=~/gpaw-env/bin/python nohup bash correr_todas.sh > todas.log 2>&1 &
#
# Se puede interrumpir y relanzar: cada carpeta sigue donde quedó y las terminadas se saltan.
# Necesita el paquete dftd3 junto a GPAW (pip install dftd3).
set -u
cd "$(dirname "$0")"
NP=${NP:-4}
PY=${GPAW_PYTHON:-python3}
export OMP_NUM_THREADS=1
"$PY" -c "import gpaw, ase, dftd3" || { echo "Falta GPAW o dftd3 en $PY: usa GPAW_PYTHON=..."; exit 1; }
ORDER="$(ls -d *_co2 *_pared 2>/dev/null) $(ls -d *_sitio* 2>/dev/null)"
for d in $ORDER; do
  [ -f "$d/solicitud.json" ] || continue
  if [ -f "$d/resultado.json" ] && grep -q '"terminado": true' "$d/resultado.json"; then
    echo "== $d: terminada"; continue
  fi
  echo "== $d: $(date '+%F %T')"
  (cd "$d" && mpiexec -n "$NP" "$PY" run_dft.py >> correr.log 2>&1) \
    || echo "   $d falló: mira $d/correr.log"
done
