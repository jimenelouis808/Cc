#!/bin/bash
# DFT del contacto carbono-NbSe2 en la Legion. Reanudable: relanzar con el mismo comando.
#   GPAW=~/gpaw-env/bin NP=4 nohup bash correr_todas.sh > todas.log 2>&1 &
set -e
cd "$(dirname "$0")"
[ -n "$GPAW" ] && export PATH="$GPAW:$PATH"
export OMP_NUM_THREADS=1
R="mpiexec -n ${NP:-4} gpaw python contacto_gpaw.py"   # con 16 GB, la Janus solo cabe con NP=2
# --- Si hay otro GPAW corriendo en la máquina, se espera a que acabe ---
while ps -eo args | grep -v grep | grep -q "gpaw python"; do sleep 300; done
# --- Primero la calibración con grafeno, después la cinta; una altura por cálculo
#     (y por proceso: GPAW no devuelve la memoria de la altura anterior) ---
for h in 3.5 3.3 3.7; do
    $R grafeno $h
    $R janus $h
done
# --- El salto, con los estados del NbSe2 aislado ---
for s in grafeno janus; do
    mpiexec -n ${NP:-4} gpaw python fragmentos.py $s metal
    OMP_NUM_THREADS=${NP:-4} python fragmentos.py $s
done
echo "== fin $(date '+%F %H:%M')"
