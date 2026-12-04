#!/bin/bash
# GPAW de la hélice de 480 C: SCF y bandas (se reanuda)
set -e
cd "$(dirname "$0")"
NP=${NP:-4}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
$RUN gpaw_helix.py ground
$RUN gpaw_helix.py bands
python compare.py
