#!/bin/bash
# Cola del SCF con espín libre del pentágono 1378 (L5): 6 SCF (±s × campo 0, x, y), ajustes
# idénticos a mode_1378.json salvo spinpol=True. Se lanza después de "== FIN fase 3". Reanudable
# por SCF (mode_1378_espin.json). Criterios fijados antes: helix480_raman/CRITERIOS_ESPIN.md.
# Guarda de memoria: si la memoria usada de la máquina pasa de LIMITE_GB, mata el cálculo y la
# cola se detiene (no sigue). El pico se escribe en espin_memoria.log.
#   PY=~/gpaw-env/bin/python nohup bash cola_espin.sh > espin.log 2>&1 &
set -e
cd "$(dirname "$0")"
export PY=${PY:-python} NP=${NP:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
LIMITE_GB=${LIMITE_GB:-26}
MEMLOG=$PWD/espin_memoria.log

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
      echo "== PARADA espín por memoria $(date '+%F %H:%M'): no se sigue; avisar a la Nube"
      exit 3
    fi
    sleep 5
  done
  echo "$(date '+%F %H:%M') pico de memoria usada $(gb "$pico") GB" | tee -a "$MEMLOG"
  wait "$pid"
}

# --- Antes de empezar: memoria ya ocupada por otros procesos -----------------------------------
echo "== Espín pentágono 1378 $(date '+%F %H:%M'); memoria usada al inicio $(gb "$(usada_kb)") GB" | tee -a "$MEMLOG"

# --- Los 6 SCF con espín: el primero (p_0) es también la prueba de memoria ---------------------
# La memoria se reserva al montar el cálculo, en las primeras iteraciones: si el p_0 pasa de
# LIMITE_GB, la guarda lo corta ahí, antes de horas de SCF. La guarda sigue activa todo el tiempo.
con_guarda "cd helix480_raman/pentagono_q029_034_030 && $RUN ../gpaw_alpha_espin.py mode_1378"

# --- Freno: fin de la cola de espín --------------------------------------------------------------
echo "== FIN espín $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
