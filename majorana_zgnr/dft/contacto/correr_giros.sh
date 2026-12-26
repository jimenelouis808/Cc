#!/bin/bash
# El nivel que deja el contacto a 7.6°, 5.8° y 4.7° (los giros del codo). Reanudable.
#   GPAW=~/gpaw-env/bin NP=2 HILOS=2 bash correr_giros.sh
# Memoria: unos 25 GB en janus7; en una máquina de 16 GB hace falta espacio de intercambio.
set -e
cd "$(dirname "$0")"
[ -n "$GPAW" ] && export PATH="$GPAW:$PATH"
corre() { OMP_NUM_THREADS=${HILOS:-1} mpiexec --allow-run-as-root --bind-to none -n "${NP:-2}" gpaw python "$@"; }
# --- Un cálculo por proceso. Primero 7.6° a dos alturas; después los otros giros a una ---
corre contacto_gpaw.py janus7 3.5
corre contacto_gpaw.py janus7 3.3
corre contacto_gpaw.py janus6 3.5
corre contacto_gpaw.py janus5 3.5
