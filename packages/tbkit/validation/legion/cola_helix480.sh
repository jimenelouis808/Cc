#!/bin/bash
# Cola de GPAW de la hélice 480 en la Legion: L3 → L4 → L5, uno detrás de otro (con 31 GB no
# caben dos a la vez). Cada etapa se reanuda sola: relanzar este script tras un corte repite
# solo el cálculo que estaba en marcha. Antes de L5 se hace git pull, porque sus modos se
# añaden al repo según termina el Raman de tbkit de cada dopante.
#   PY=~/gpaw-env/bin/python nohup bash cola_helix480.sh > cola.log 2>&1 &
set -e
cd "$(dirname "$0")"
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

# --- Si ya hay un GPAW de L3 corriendo (lanzado a mano), se espera a que acabe ---------------
while ps -eo args | grep -q '[g]paw_helix.py'; do sleep 300; done
# --- L3: estado base y fuerzas de PBE en los nueve sitios dopados ----------------------------
echo "== L3 $(date '+%F %H:%M')"; bash helix480_dopants/run_all.sh
# --- L4: XPS por ΔSCF (N 1s primero, luego C 1s) ---------------------------------------------
echo "== L4 $(date '+%F %H:%M')"; bash helix480_xps/run_all.sh
# --- L5: α por campo finito en los modos elegidos (la cola más reciente del repo) -------------
echo "== L5 $(date '+%F %H:%M')"; git pull --ff-only || true
[ -f helix480_raman/run_all.sh ] && bash helix480_raman/run_all.sh
echo "== fin $(date '+%F %H:%M')"
