#!/bin/bash
# Fase 3 de la Legion (hélice 480, L5): barras de error de la referencia GPAW, fragmentos en dos
# bases y la Ronda 3 como prueba a ciegas de tbkit con bordes abiertos. Criterios fijados antes:
# helix480_raman/CRITERIOS_F3.md. Se reanuda (cada SCF guarda su dipolo y se salta si ya está).
# Al final la cola se detiene sola (freno).
#   PY=~/gpaw-env/bin/python nohup bash cola_fase3.sh > fase3.log 2>&1 &
set -e
cd "$(dirname "$0")"
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}

# --- F3-2: fragmentos (coroneno, coranuleno, anilina), LCAO dzp, FD y tzp (horas) -------------
# Error de la base de la referencia (dzp frente a la rejilla FD) y tbkit frente a cada una, con
# la predicción de tbkit guardada antes (fragmentos_alpha/*/prediccion_tbkit.json, con hash).
echo "== F3-2 fragmentos $(date '+%F %H:%M')"
for f in coroneno coranuleno anilina; do
  for b in dzp fd tzp; do
    (cd fragmentos_alpha && $RUN gpaw_fragmento.py $f $b)
  done
done
(cd fragmentos_alpha && $PY compare.py) || true

# --- F3-1: barras de error de GPAW en L5 (~2-2.5 días) ---------------------------------------
# Linealidad en el desplazamiento (±2s) en un modo activo (amina 1259) y en el inactivo (1388),
# y en el campo (mitad, solo +s, 3 SCF).
echo "== F3-1 barras de error $(date '+%F %H:%M')"
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1388 escala 2)
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1259 escala 2)
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1388 campo 0.0025)
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1259 campo 0.0025)
(cd helix480_raman && $PY compare_f3.py) || true

# --- F3-4: Ronda 3, prueba a ciegas (~3 días) -------------------------------------------------
# Predicción de tbkit commiteada antes, con el SHA-256 de cada geometría:
# helix480_raman/prediccion_ronda3.json. Comprobar el hash antes de lanzar.
echo "== F3-4 Ronda 3 $(date '+%F %H:%M')"
(cd helix480_raman && $PY -c "
import hashlib, json, sys
p = json.load(open('prediccion_ronda3.json'))
for k, v in p['modos'].items():
    for g, h in v['sha256'].items():
        f = f\"{v['dopante']}/mode_{v['modo']:04d}_{g}.extxyz\"
        if hashlib.sha256(open(f, 'rb').read()).hexdigest() != h:
            sys.exit(f'geometría cambiada desde la predicción: {f}')
print('hashes de la Ronda 3 comprobados')")
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha.py mode_1143)
(cd helix480_raman/grafitico_g024 && $RUN ../gpaw_alpha.py mode_0976)
(cd helix480_raman/pentagono_q029_034_030 && $RUN ../gpaw_alpha.py mode_1325)
(cd helix480_raman && $PY compare.py) || true

# --- F3-3: convergencia en el vacío, un modo activo (~1 día) ---------------------------------
echo "== F3-3 vacío $(date '+%F %H:%M')"
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1259 vacio 5)
(cd helix480_raman && $PY compare_f3.py) || true

# --- Freno: fin de la fase 3 ------------------------------------------------------------------
echo "== FIN fase 3 $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
