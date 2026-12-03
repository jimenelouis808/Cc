#!/bin/bash
# ΔSCF of the chosen sites, one after another (resumable)
set -e
cd "$(dirname "$0")"
NP=${NP:-4}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
python gpaw_dscf.py setups
[ -f ground.json ] || $RUN gpaw_dscf.py ground
$RUN gpaw_dscf.py site 14
$RUN gpaw_dscf.py site 37
$RUN gpaw_dscf.py site 48
$RUN gpaw_dscf.py site 58
$RUN gpaw_dscf.py site 80
$RUN gpaw_dscf.py site 102
$RUN gpaw_dscf.py site 155
$RUN gpaw_dscf.py site 169
$RUN gpaw_dscf.py site 201
$RUN gpaw_dscf.py site 204
python gpaw_dscf.py report
