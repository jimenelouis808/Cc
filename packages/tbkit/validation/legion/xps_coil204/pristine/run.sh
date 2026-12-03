#!/bin/bash
# ΔSCF of the chosen sites, one after another (resumable)
set -e
cd "$(dirname "$0")"
NP=${NP:-4}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
python gpaw_dscf.py setups
[ -f ground.json ] || $RUN gpaw_dscf.py ground
$RUN gpaw_dscf.py site 11
$RUN gpaw_dscf.py site 13
$RUN gpaw_dscf.py site 14
$RUN gpaw_dscf.py site 30
$RUN gpaw_dscf.py site 37
$RUN gpaw_dscf.py site 38
$RUN gpaw_dscf.py site 56
$RUN gpaw_dscf.py site 61
$RUN gpaw_dscf.py site 64
python gpaw_dscf.py report
