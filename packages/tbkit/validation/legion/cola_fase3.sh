#!/bin/bash
# Fase 3 de la Legion (hélice 480, L5): barras de error de la referencia GPAW, fragmentos (dzp,
# FD, FD fina, QE en el coroneno) y la Ronda 3 como prueba a ciegas de tbkit con bordes abiertos. Criterios fijados antes:
# helix480_raman/CRITERIOS_F3.md. Se reanuda (cada SCF guarda su dipolo y se salta si ya está).
# Al final la cola se detiene sola (freno).
#   PY=~/gpaw-env/bin/python nohup bash cola_fase3.sh > fase3.log 2>&1 &
set -e
cd "$(dirname "$0")"
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}

# --- F3-2: fragmentos (coroneno, coranuleno, anilina), LCAO dzp y rejilla FD (horas) -----------
# Error de la base de la referencia (dzp frente a la rejilla FD) y tbkit frente a cada una, con
# la predicción de tbkit guardada antes (fragmentos_alpha/*/prediccion_tbkit.json, con hash).
# La tzp salió de la cola (22-dic): generada con los ajustes por defecto, no toca la cola de los
# orbitales, que es el error de α en una LCAO confinada; dzp ≈ tzp no probaría convergencia.
echo "== F3-2 fragmentos $(date '+%F %H:%M')"
for f in coroneno coranuleno anilina; do
  for b in dzp fd; do
    (cd fragmentos_alpha && $RUN gpaw_fragmento.py $f $b)
  done
done
# Rejilla fina en el coroneno (h 0.15 frente a 0.18, resto idéntico): ¿está FD convergida?
# No detiene la cola si falla (memoria): se dice y se sigue.
(cd fragmentos_alpha && $RUN gpaw_fragmento.py coroneno fd15) || echo "!! coroneno fd15 falló"
(cd fragmentos_alpha && $PY compare.py) || true

# --- F3-2b: Quantum ESPRESSO en el coroneno (segundo código; ~8 h, 48 SCF) ------------------
# Campo finito PBE con el protocolo de GPAW (sierra + corrección de dipolo en el vacío), con
# convergencia en el corte (60/80 Ry) y control de la caja (+8 Å). pw.x/pp.x del PATH o del
# entorno conda simcodes; pseudos SSSP 1.3 efficiency (PSEUDO_DIR para cambiarlos). En serie
# con GPAW, nunca a la vez. No detiene la cola si falla.
echo "== F3-2b QE coroneno $(date '+%F %H:%M')"
(cd fragmentos_alpha/coroneno/qe && PY=$PY bash run.sh) || echo "!! QE coroneno falló"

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

# --- F3-1 (reducido, 23-dic): barras de error de GPAW en el pentágono 1378 (~1 día) ----------
# Linealidad en el desplazamiento (±2s) y en el campo (mitad, solo +s, 3 SCF) del modo débil cuyo
# valor de GPAW decide la única prueba a ciegas (A_GPAW 93 frente a tbkit ×20). La amina 1259
# (fuerte, bien comportada) y la 1388 (inactiva en los dos códigos con kT 0.01) salieron: un 10 %
# de error de GPAW en ellas no cambia ningún veredicto. Va después de la Ronda 3.
echo "== F3-1 barras de error (pentágono 1378) $(date '+%F %H:%M')"
(cd helix480_raman/pentagono_q029_034_030 && $RUN ../gpaw_alpha_f3.py mode_1378 escala 2)
(cd helix480_raman/pentagono_q029_034_030 && $RUN ../gpaw_alpha_f3.py mode_1378 campo 0.0025)
(cd helix480_raman && $PY compare_f3.py) || true

# --- Freno: fin de la fase 3 ------------------------------------------------------------------
echo "== FIN fase 3 $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
[ "${F3_VACIO:-0}" = 1 ] || exit 0

# --- F3-3 (opcional, después del freno): convergencia en el vacío, un modo activo (~1 día) ---
# Solo con F3_VACIO=1. El efecto de la caja es de pocos % frente a errores de tbkit de ×3 a ×20;
# hace falta solo para publicar la referencia GPAW por sí sola.
echo "== F3-3 vacío $(date '+%F %H:%M')"
(cd helix480_raman/amina_a031_h037 && $RUN ../gpaw_alpha_f3.py mode_1259 vacio 5)
(cd helix480_raman && $PY compare_f3.py) || true
