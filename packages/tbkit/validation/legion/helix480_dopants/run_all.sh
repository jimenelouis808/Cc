#!/bin/bash
# GPAW (PBE, LCAO dzp) en la hélice de 480 dopada: un SCF con fuerzas por sitio, en orden de
# prioridad (el mejor de cada motivo primero). Uno a la vez: cada uno usa ~19 GB con NP=2.
# Se reanuda: un sitio con ground.json se salta; uno con ground.gpw solo repite las fuerzas.
cd "$(dirname "$0")"
NP=${NP:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
for site in g024 a031_h037 p037_038 q029_034_030 g027 a037_h031 p026_113 q028_027_023 g017; do
  [ -f "$site/ground.json" ] && continue
  echo "== $site  $(date '+%F %H:%M')"
  (cd "$site" && $RUN gpaw_helix.py ground) || { echo "falló $site" >&2; exit 1; }
  python compare.py || true
done
