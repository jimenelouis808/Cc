#!/bin/bash
# Ronda 4 de L5 (prueba a ciegas de los criterios 1 y 2): piridínico 1219 y 1376 con GPAW, los
# mismos ajustes que las rondas anteriores (gpaw_alpha.py). ~24-28 h por modo. Aprobada por Luis
# el 28-dic; diseño y predicción fijados antes: helix480_raman/CRITERIOS_F3.md y
# prediccion_ronda4.json (con el SHA-256 de cada geometría). Se lanza después de "== FIN espín",
# nunca a la vez que otro cálculo. Reanudable (cada SCF guarda su dipolo). Misma guarda de
# memoria que cola_espin.sh.
#   PY=~/gpaw-env/bin/python nohup bash cola_ronda4.sh > ronda4.log 2>&1 &
set -e
cd "$(dirname "$0")"
# --- Retirada (28-dic, decisión de Luis: la Legión solo para lo imprescindible) ------------------
# Esta cola no se corre; queda como registro. Para correrla algún día: RETIRADA_OK=1.
if [ "${RETIRADA_OK:-0}" != 1 ]; then
  echo "== RETIRADA $(basename "$0") $(date '+%F %H:%M'): no se corre (CRITERIOS_F3.md, 28-dic)"
  exit 0
fi
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
LIMITE_GB=${LIMITE_GB:-26}
MEMLOG=$PWD/ronda4_memoria.log

# --- Memoria usada de toda la máquina (MemTotal − MemAvailable), en kB -------------------------
usada_kb() { awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t-a}' /proc/meminfo; }
gb() { awk -v k="$1" 'BEGIN{printf "%.1f", k / 1048576}'; }

# --- Correr un paso con la guarda: en su propio grupo de procesos, muestreo cada 5 s -----------
con_guarda() {
  local pico=0 u
  setsid bash -c "$1" &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    u=$(usada_kb)
    [ "$u" -gt "$pico" ] && pico=$u
    if [ "$u" -gt $((LIMITE_GB * 1024 * 1024)) ]; then
      kill -TERM -- -"$pid" 2>/dev/null || true
      sleep 10
      kill -KILL -- -"$pid" 2>/dev/null || true
      echo "$(date '+%F %H:%M') PARADA: memoria usada $(gb "$u") GB > $LIMITE_GB GB" | tee -a "$MEMLOG"
      echo "== PARADA ronda4 por memoria $(date '+%F %H:%M'): no se sigue; avisar a la Nube"
      exit 3
    fi
    sleep 5
  done
  echo "$(date '+%F %H:%M') pico de memoria usada $(gb "$pico") GB" | tee -a "$MEMLOG"
  wait "$pid"
}

echo "== Ronda 4 $(date '+%F %H:%M'); memoria usada al inicio $(gb "$(usada_kb)") GB" | tee -a "$MEMLOG"

# --- Comprobar que las geometrías son las de la predicción --------------------------------------
(cd helix480_raman && $PY -c "
import hashlib, json, sys
p = json.load(open('prediccion_ronda4.json'))
for k, v in p['modos'].items():
    for g, h in v['sha256'].items():
        f = f\"{v['dopante']}/mode_{v['modo']:04d}_{g}.extxyz\"
        if hashlib.sha256(open(f, 'rb').read()).hexdigest() != h:
            sys.exit(f'geometría cambiada desde la predicción: {f}')
print('hashes de la Ronda 4 comprobados')")

# --- Los dos modos, con la guarda ----------------------------------------------------------------
con_guarda "cd helix480_raman/piridinico_p037_038 && $RUN ../gpaw_alpha.py mode_1219"
con_guarda "cd helix480_raman/piridinico_p037_038 && $RUN ../gpaw_alpha.py mode_1376"
(cd helix480_raman && $PY compare.py) || true

# --- Freno ---------------------------------------------------------------------------------------
echo "== FIN ronda4 $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
