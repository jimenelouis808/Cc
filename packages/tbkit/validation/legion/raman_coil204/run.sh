#!/bin/bash
# dipolos con campo en cada geometría desplazada (se reanuda)
set -e
cd "$(dirname "$0")"
NP=${NP:-4}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
$RUN gpaw_alpha.py run mode_606_p
$RUN gpaw_alpha.py run mode_606_m
$RUN gpaw_alpha.py run mode_588_p
$RUN gpaw_alpha.py run mode_588_m
$RUN gpaw_alpha.py run mode_585_p
$RUN gpaw_alpha.py run mode_585_m
$RUN gpaw_alpha.py run mode_589_p
$RUN gpaw_alpha.py run mode_589_m
$RUN gpaw_alpha.py run mode_429_p
$RUN gpaw_alpha.py run mode_429_m
$RUN gpaw_alpha.py run mode_435_p
$RUN gpaw_alpha.py run mode_435_m
$RUN gpaw_alpha.py run mode_411_p
$RUN gpaw_alpha.py run mode_411_m
python compare.py
