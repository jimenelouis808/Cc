#!/bin/bash
# QE del coroneno con 16 Å más de vacío (variante caja+16, modo 79 = G): tercer tamaño de caja
# para extrapolar α y dα/dQ en 1/L frente a GPAW FD. 12 SCF, ~1.5-2 h cada uno (~1 día).
# Aprobado por Luis el 24-dic. Se lanza después de "== FIN ronda4", nunca a la vez que GPAW.
# Reanudable (run.sh salta los SCF con dipolo.json). Misma guarda de memoria que cola_espin.sh.
#   PY=~/gpaw-env/bin/python nohup bash cola_caja16.sh > caja16.log 2>&1 &
set -e
cd "$(dirname "$0")"
# --- Retirada (28-dic, decisión de Luis: la Legión solo para lo imprescindible) ------------------
# Esta cola no se corre; queda como registro. Para correrla algún día: RETIRADA_OK=1.
if [ "${RETIRADA_OK:-0}" != 1 ]; then
  echo "== RETIRADA $(basename "$0") $(date '+%F %H:%M'): no se corre (CRITERIOS_F3.md, 28-dic)"
  exit 0
fi
export PY=${PY:-python} NP=${NP:-2}
LIMITE_GB=${LIMITE_GB:-26}
MEMLOG=$PWD/caja16_memoria.log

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
      echo "== PARADA caja16 por memoria $(date '+%F %H:%M'): no se sigue; avisar a la Nube"
      exit 3
    fi
    sleep 5
  done
  echo "$(date '+%F %H:%M') pico de memoria usada $(gb "$pico") GB" | tee -a "$MEMLOG"
  wait "$pid"
}

echo "== QE caja+16 coroneno $(date '+%F %H:%M'); memoria usada al inicio $(gb "$(usada_kb)") GB" | tee -a "$MEMLOG"

# --- Entradas: preparar de nuevo para añadir caja+16 a runs.txt (lo hecho se salta) -------------
(cd fragmentos_alpha/coroneno/qe && $PY qe_coroneno.py preparar)

# --- Los SCF que faltan (solo los de caja+16) y la comparación, con la guarda --------------------
con_guarda "cd fragmentos_alpha/coroneno/qe && PY=$PY bash run.sh"

# --- Tabla con la extrapolación en la caja ------------------------------------------------------
(cd fragmentos_alpha && $PY tabla_coroneno.py) || true

# --- Freno ---------------------------------------------------------------------------------------
echo "== FIN caja16 $(date '+%F %H:%M'): cola detenida, esperar instrucciones"
