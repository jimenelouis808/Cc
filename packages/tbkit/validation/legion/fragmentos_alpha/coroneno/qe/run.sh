#!/bin/bash
# F3-2b: α y dα/dQ del coroneno con Quantum ESPRESSO (ver qe_coroneno.py). Reanudable: cada SCF
# que ya tiene dipolo.json se salta. Nunca a la vez que GPAW (lo lanza cola_fase3.sh en serie).
#   PY=~/gpaw-env/bin/python bash run.sh
# PY necesita ase y numpy (el de GPAW sirve). pw.x y pp.x se toman del PATH o, si no están, del
# entorno conda QE_ENV (simcodes por omisión).
set -e
cd "$(dirname "$0")"
export NP=${NP:-2} OMP_NUM_THREADS=1      # MPI puro (la cola exporta 2 para GPAW)
PY=${PY:-python}

# --- Programas de QE: del PATH o del entorno conda ---------------------------------------
if command -v pw.x > /dev/null; then
  PRE=""
else
  PRE="conda run --no-capture-output -n ${QE_ENV:-simcodes}"
fi
PW=${PW:-"$PRE mpirun -np $NP pw.x"}
PP=${PP:-"$PRE mpirun -np $NP pp.x"}

# --- Entradas (una vez) ------------------------------------------------------------------
[ -f runs.txt ] || $PY qe_coroneno.py preparar

# --- Cada SCF: pw.x, cubo de densidad con pp.x, dipolo y limpieza ------------------------
# (stdin de /dev/null: mpirun leería runs.txt y se comería las líneas siguientes)
while read -r d; do
  [ -f "$d/dipolo.json" ] && continue
  echo "== QE $d $(date '+%F %H:%M')"
  (cd "$d" && $PW -in pw.in > pw.out && $PP -in pp.in > pp.out) < /dev/null
  $PY qe_coroneno.py dipolo "$d" < /dev/null
  rm -rf "$d/tmp" "$d/rho.dat"
done < runs.txt

# --- Comparación: QE (tres variantes), GPAW (si ya está) y tbkit -------------------------
$PY qe_coroneno.py junta
