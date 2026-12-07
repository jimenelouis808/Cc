#!/bin/bash
# Vigilante de trabajos largos para las sesiones en la nube.
#
# Problema que resuelve:
#   - el contenedor se recicla cuando la sesión no tiene ninguna tarea de fondo propia, y
#     con él mueren los procesos lanzados con nohup;
#   - una tarea de fondo dura como mucho 2 h (timeout 7200000 ms);
#   - tras un reinicio del contenedor nadie relanza lo que murió.
#
# Cómo:
#   - cada trabajo se registra una vez (add) en $VIG_DIR (por omisión .vigilante/ en la raíz
#     del repo, fuera de git; el disco sobrevive a los reinicios del contenedor);
#   - "watch" corre como tarea de fondo de la sesión (run_in_background, timeout 7200000):
#     mantiene viva la sesión, relanza cada minuto lo que no corre y termina sola antes de
#     las 2 h o cuando todo acabó; al volver a armarlo, sigue donde estaba;
#   - "once" hace una sola pasada (la usa el hook SessionStart tras un reinicio).
#
# Los trabajos deben ser reanudables (saltarse lo ya hecho): el vigilante solo los relanza.
# Un trabajo que sale con código 0 queda hecho; uno que falla se reintenta hasta
# VIG_MAX_FALLOS veces; uno que muere sin código (reinicio, kill) se relanza sin contar fallo.
#
# Uso:
#   herramientas/vigilante.sh add NOMBRE DIRECTORIO 'COMANDO'   # registrar (no lanza)
#   herramientas/vigilante.sh watch                             # vigilar (tarea de fondo)
#   herramientas/vigilante.sh once                              # una pasada
#   herramientas/vigilante.sh status                            # estado de cada trabajo
#   herramientas/vigilante.sh adopt NOMBRE PID                  # adoptar un proceso ya en marcha
#   herramientas/vigilante.sh forget NOMBRE                     # quitar del registro
set -u

# --- Ajustes ------------------------------------------------------------------------------
SELF=$(readlink -f "$0")
ROOT=$(dirname "$(dirname "$SELF")")
VIG_DIR=${VIG_DIR:-$ROOT/.vigilante}
VIG_INTERVAL=${VIG_INTERVAL:-60}         # s entre pasadas
VIG_DEADLINE=${VIG_DEADLINE:-7080}       # s: sale antes del límite de 2 h de la tarea de fondo
VIG_MAX_FALLOS=${VIG_MAX_FALLOS:-3}
mkdir -p "$VIG_DIR"
now() { date -u +%H:%M:%S; }

# --- ¿Está vivo el proceso de un trabajo? (por PID y nombre, a prueba de PID reciclados) ---
alive() {
  local name=$1 pid
  [ -f "$VIG_DIR/$name.pid" ] || return 1
  pid=$(cat "$VIG_DIR/$name.pid")
  [ -r "/proc/$pid/cmdline" ] || return 1
  # Lanzado por el vigilante: argv0 es "vigilante:NOMBRE". Adoptado: se guarda su cmdline.
  local cmd; cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
  if [ -f "$VIG_DIR/$name.adopted" ]; then
    [ "$cmd" = "$(cat "$VIG_DIR/$name.adopted")" ]
  else
    [ "${cmd%% *}" = "vigilante:$name" ]
  fi
}

# --- Estado de un trabajo: hecho, fallido, corriendo o pendiente -------------------------
state() {
  local name=$1
  if [ -f "$VIG_DIR/$name.done" ]; then echo hecho
  elif [ -f "$VIG_DIR/$name.failed" ]; then echo fallido
  elif alive "$name"; then echo corriendo
  else echo pendiente; fi
}

# --- Ejecutor de un trabajo (se llama a sí mismo con argv0 = vigilante:NOMBRE) -----------
run_job() {
  local name=$1 code
  bash "$VIG_DIR/$name.job" >> "$VIG_DIR/$name.log" 2>&1 < /dev/null
  code=$?
  echo "$code" > "$VIG_DIR/$name.exit"
}

# --- Una pasada: recoge salidas y lanza lo pendiente -------------------------------------
pass() {
  local job name n code
  for job in "$VIG_DIR"/*.job; do
    [ -e "$job" ] || continue
    name=$(basename "$job" .job)
    # Recoger el código de salida de una corrida que terminó.
    if [ -f "$VIG_DIR/$name.exit" ] && ! alive "$name"; then
      code=$(cat "$VIG_DIR/$name.exit"); rm -f "$VIG_DIR/$name.exit" "$VIG_DIR/$name.pid"
      if [ "$code" = 0 ]; then
        touch "$VIG_DIR/$name.done"; echo "$(now) hecho $name"
      else
        n=$(( $(cat "$VIG_DIR/$name.fails" 2>/dev/null || echo 0) + 1 ))
        echo "$n" > "$VIG_DIR/$name.fails"
        echo "$(now) falló $name (código $code, fallo $n de $VIG_MAX_FALLOS; ver $VIG_DIR/$name.log)"
        [ "$n" -ge "$VIG_MAX_FALLOS" ] && touch "$VIG_DIR/$name.failed"
      fi
    fi
    # Un adoptado que ya no corre: no hay código de salida; se da por hecho si su
    # comprobación lo dice, si no se relanza con su comando registrado.
    if [ -f "$VIG_DIR/$name.adopted" ] && ! alive "$name"; then
      rm -f "$VIG_DIR/$name.adopted" "$VIG_DIR/$name.pid"
    fi
    # Lanzar lo pendiente, en su propia sesión (setsid) para que no dependa de este shell.
    if [ "$(state "$name")" = pendiente ]; then
      if [ -f "$VIG_DIR/$name.check" ] && bash "$VIG_DIR/$name.check" > /dev/null 2>&1; then
        touch "$VIG_DIR/$name.done"; echo "$(now) hecho $name (comprobación)"; continue
      fi
      setsid nohup bash -c 'exec -a "vigilante:$1" bash "$0" _run "$1"' "$SELF" "$name" \
        > /dev/null 2>&1 < /dev/null 9>&- &
      echo $! > "$VIG_DIR/$name.pid"; rm -f "$VIG_DIR/$name.adopted"
      echo "$(now) lanzado $name"
    fi
  done
}

# --- Resumen: cuántos trabajos en cada estado --------------------------------------------
summary() {
  local job h=0 f=0 c=0 p=0
  for job in "$VIG_DIR"/*.job; do
    [ -e "$job" ] || continue
    case $(state "$(basename "$job" .job)") in
      hecho) h=$((h+1));; fallido) f=$((f+1));; corriendo) c=$((c+1));; *) p=$((p+1));;
    esac
  done
  echo "$h hechos, $c corriendo, $p pendientes, $f fallidos"
  [ $((c + p)) -eq 0 ]
}

# --- Órdenes -------------------------------------------------------------------------------
cmd=${1:-watch}; shift || true
case $cmd in
  add)
    name=$1 dir=$2; shift 2
    printf 'cd %q || exit 97\n%s\n' "$dir" "$*" > "$VIG_DIR/$name.job"
    rm -f "$VIG_DIR/$name".{done,failed,fails,exit}
    echo "registrado $name";;
  check)   # comprobación opcional de "ya hecho" (código 0 = hecho), p. ej. 'test -f X'
    name=$1; shift
    printf 'cd %q || exit 1\n%s\n' "$(sed -n 's/^cd \(.*\) || exit 97$/\1/p' "$VIG_DIR/$name.job")" "$*" \
      > "$VIG_DIR/$name.check";;
  adopt)
    name=$1 pid=$2
    tr '\0' ' ' < "/proc/$pid/cmdline" > "$VIG_DIR/$name.adopted"
    echo "$pid" > "$VIG_DIR/$name.pid"; echo "adoptado $name (PID $pid)";;
  forget)
    rm -f "$VIG_DIR/$1".{job,check,pid,done,failed,fails,exit,adopted}; echo "olvidado $1";;
  _run) run_job "$1";;
  once)
    exec 9> "$VIG_DIR/.lock"; flock -w 30 9 || exit 0
    pass; summary > /dev/null; true;;
  status)
    for job in "$VIG_DIR"/*.job; do
      [ -e "$job" ] || continue; n=$(basename "$job" .job); echo "$n: $(state "$n")"
    done
    summary || true;;
  watch)
    start=$(date +%s)
    # Un solo vigilante a la vez: si otro tiene el cerrojo, se espera a que lo suelte
    # (esta tarea de fondo ya mantiene viva la sesión mientras espera).
    exec 9> "$VIG_DIR/.lock"
    until flock -w 60 9; do
      [ $(( $(date +%s) - start )) -ge "$VIG_DEADLINE" ] && { echo "otro vigilante sigue activo"; exit 0; }
    done
    while :; do
      pass
      if s=$(summary); then echo "$(now) TODO TERMINADO: $s"; exit 0; fi
      if [ $(( $(date +%s) - start + VIG_INTERVAL )) -ge "$VIG_DEADLINE" ]; then
        echo "$(now) fin del turno del vigilante (rearmar): $s"; exit 0
      fi
      sleep "$VIG_INTERVAL"
    done;;
  *) sed -n '2,30p' "$SELF"; exit 2;;
esac
