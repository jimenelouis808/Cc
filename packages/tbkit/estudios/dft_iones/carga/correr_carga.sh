#!/usr/bin/env bash
# Corre las solicitudes de carga creciente (iones_carga.py) en el orden de orden.txt: las de Na de
# esta carpeta, o las de otra carpeta (carga_K) si se da como argumento.
# Reanudable: cada carpeta terminada se salta y una a medias sigue donde quedó (run_dft.py
# guarda cada tarea). Pensado para el vigilante.
#
#   NP=3 bash correr_carga.sh              # Na, esta carpeta
#   NP=3 bash correr_carga.sh ../carga_K   # K
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
# Carpeta de las solicitudes: el argumento, o la del script.
HERE="$(cd "${1:-$SCRIPT_DIR}" && pwd)"
NP="${NP:-3}"

# GPAW: instalarlo si el contenedor es nuevo, y activar su entorno.
bash "$ROOT/herramientas/instalar_gpaw.sh" >/dev/null
# shellcheck disable=SC1091
source /home/user/gpaw-env/bin/activate
export OMP_NUM_THREADS=1

# Una carpeta está hecha cuando su resultado.json dice terminado.
done_folder() { python -c "import json,sys;sys.exit(0 if json.load(open('$1/resultado.json')).get('terminado') else 1)" 2>/dev/null; }

# Cada carpeta en orden; un fallo no para las demás, pero el script sale con error.
# mpiexec lee stdin: sin < /dev/null se come el resto de orden.txt y el bucle acaba tras la primera.
failed=0
while read -r name; do
  folder="$HERE/$name"
  [ -f "$folder/solicitud.json" ] || continue
  if done_folder "$folder"; then continue; fi
  echo "$(date +%H:%M:%S) empieza $name"
  if (cd "$folder" && mpiexec --allow-run-as-root --oversubscribe -n "$NP" \
        gpaw python run_dft.py > tareas.log 2>&1 < /dev/null); then
    echo "$(date +%H:%M:%S) terminada $name"
  else
    echo "$(date +%H:%M:%S) FALLÓ $name (ver tareas.log)"
    failed=1
  fi
done < "$HERE/orden.txt"
exit "$failed"
