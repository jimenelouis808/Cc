#!/bin/bash
# ΔSCF of the chosen sites, one after another (resumable)
set -e
cd "$(dirname "$0")"
NP=${NP:-4}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
python gpaw_dscf.py setups
[ -f ground.json ] || $RUN gpaw_dscf.py ground
$RUN gpaw_dscf.py site 0
$RUN gpaw_dscf.py site 1
$RUN gpaw_dscf.py site 5
$RUN gpaw_dscf.py site 11
$RUN gpaw_dscf.py site 14
$RUN gpaw_dscf.py site 20
$RUN gpaw_dscf.py site 31
$RUN gpaw_dscf.py site 43
$RUN gpaw_dscf.py site 101
$RUN gpaw_dscf.py site 198
python gpaw_dscf.py report
