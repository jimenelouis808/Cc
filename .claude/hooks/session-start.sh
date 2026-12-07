#!/bin/bash
# Al empezar o reanudar una sesión (también tras un reinicio del contenedor): relanza los
# trabajos largos registrados en el vigilante que hayan muerto, y recuerda a Claude que
# rearme el vigilante como tarea de fondo para que la sesión no se recicle.
set -u
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
V=herramientas/vigilante.sh
# Sin trabajos registrados no hay nada que hacer (lo normal en una sesión nueva).
ls .vigilante/*.job > /dev/null 2>&1 || exit 0
# Una pasada: relanza lo que no corre; no espera más de unos segundos.
out=$(timeout 40 bash "$V" once 2>&1)
st=$(bash "$V" status 2>/dev/null | tail -1)
case "$st" in
  *" 0 corriendo, 0 pendientes"*) exit 0;;
esac
echo "Vigilante de trabajos largos: $st"
[ -n "$out" ] && echo "$out"
echo "Rearma el vigilante ya: Bash con run_in_background=true y timeout 7200000, comando 'bash herramientas/vigilante.sh watch' (regla «Trabajos largos» de CLAUDE.md)."
