#!/bin/bash
# Fase 2 de la Legion (hélice 480): L5 Ronda 2 y tres sitios C 1s más de la pristine (L4).
# Se reanuda: cada resultado se guarda al terminar (mode_*.json, site_*.json) y se salta si ya
# está. Al final la cola se detiene sola (freno): no hay nada después.
#   PY=~/gpaw-env/bin/python nohup bash cola_fase2.sh > fase2.log 2>&1 &
set -e
cd "$(dirname "$0")"
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}

# --- Etapa A: L5 Ronda 2, los modos más intensos de cada dopante (~24 h cada uno) -------------
# Prueban si el factor de escala de tbkit apantallado (~2.2-2.7x en la Ronda 1) se mantiene en
# los modos de la red (bandas fuertes), que son los que deciden el uso de las intensidades Raman.
echo "== L5 Ronda 2 $(date '+%F %H:%M')"
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha.py mode_1388)
(cd helix480_raman/grafitico_g024 && $RUN ../gpaw_alpha.py mode_1252)
(cd helix480_raman/pentagono_q029_034_030 && $RUN ../gpaw_alpha.py mode_1378)
(cd helix480_raman && $PY compare.py) || true

# --- Etapa B: L4, tres C 1s más de la pristine (~5 h cada uno; el estado base ya está) -------
# C36 (hexágonos, poco curvado), C8 (heptágono) y C22 (pentágono): ¿sigue PBE la relación
# desplazamiento-curvatura de tbkit? Con C2 y C38 ya hechos son cinco puntos.
echo "== L4 pristine extra $(date '+%F %H:%M')"
(cd helix480_xps/pristine && $RUN ../gpaw_dscf.py site 36)
(cd helix480_xps/pristine && $RUN ../gpaw_dscf.py site 8)
(cd helix480_xps/pristine && $RUN ../gpaw_dscf.py site 22)
(cd helix480_xps && $PY compare.py) || true

# --- Freno: fin de la fase 2 ------------------------------------------------------------------
echo "== FIN fase 2 $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
