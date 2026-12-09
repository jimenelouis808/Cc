#!/bin/bash
# ΔSCF de la hélice dopada, en orden de prioridad; se reanuda (cada resultado
# lleva la huella de su geometría y se salta si ya está).
set -e
cd "$(dirname "$0")"
NP=${NP:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
# Setups con hueco 1s de C y N (una vez, sin MPI).
PY=${PY:-python}            # el python del entorno de GPAW
$PY gpaw_dscf.py setups
# Bloque 1: N 1s (estado base de cada estructura y el hueco en su N).
(cd g024 && $RUN ../gpaw_dscf.py ground)
(cd g024 && $RUN ../gpaw_dscf.py site 24)
(cd a031_h037 && $RUN ../gpaw_dscf.py ground)
(cd a031_h037 && $RUN ../gpaw_dscf.py site 480)
(cd q029_034_030 && $RUN ../gpaw_dscf.py ground)
(cd q029_034_030 && $RUN ../gpaw_dscf.py site 33)
(cd p037_038 && $RUN ../gpaw_dscf.py ground)
(cd p037_038 && $RUN ../gpaw_dscf.py site 31)
(cd p037_038 && $RUN ../gpaw_dscf.py site 40)
$PY compare.py || true
# Bloque 2: C 1s (pristine y el C más desplazado de tres dopantes).
(cd pristine && $RUN ../gpaw_dscf.py ground)
(cd pristine && $RUN ../gpaw_dscf.py site 2)
(cd pristine && $RUN ../gpaw_dscf.py site 38)
(cd q029_034_030 && $RUN ../gpaw_dscf.py site 29)
(cd a031_h037 && $RUN ../gpaw_dscf.py site 31)
(cd p037_038 && $RUN ../gpaw_dscf.py site 27)
$PY compare.py
