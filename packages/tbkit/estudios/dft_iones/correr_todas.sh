#!/usr/bin/env bash
# Corre todas las solicitudes de dft_iones en orden: referencias, grafeno y después los
# anfitriones de menor a mayor. Se puede matar y relanzar: cada carpeta terminada se salta y
# una a medias sigue donde quedó (run_dft.py guarda cada tarea). Pensado para el vigilante.
#
#   bash correr_todas.sh            # 4 procesos MPI (o NP=2 bash correr_todas.sh)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
NP="${NP:-4}"

# GPAW: instalarlo si el contenedor es nuevo, y activar su entorno.
bash "$ROOT/herramientas/instalar_gpaw.sh" >/dev/null
# shellcheck disable=SC1091
source /home/user/gpaw-env/bin/activate
export OMP_NUM_THREADS=1

# Orden: referencias del metal, validación en grafeno y la celda curva pequeña (fase 0).
# P_GC11, P_GC20 y D_GC10 (144-225 átomos) quedan para después de la fase 1: en este contenedor
# (4 núcleos, 15 GB) cada paso de relajación lleva horas. ORDER="..." bash correr_todas.sh los incluye.
# Na y K antes que Ca en P GC(1,0): son los que deciden la fase 1 (Ca ya falla en TB).
# P_GC10_dist (el anfitrión desde el armazón que distorsiona el Na) va justo después del Na:
# es la referencia de las energías de inserción en esa celda. El K se quedó en el armazón
# simétrico: P_GC10_K_s1_dist y P_GC10_Ca_s1_dist (../ion_en_armazon.py, el metal sobre el
# armazón distorsionado) van antes que el K y el Ca simétricos, que siguen donde quedaron.
read -r -a ORDER <<< "${ORDER:-ref_ grafeno_4x4 P_GC10_Na P_GC10_dist P_GC10_K_s1_dist P_GC10_Ca_s1_dist P_GC10}"
done_folder() { python -c "import json,sys;sys.exit(0 if json.load(open('$1/resultado.json')).get('terminado') else 1)" 2>/dev/null; }

failed=0
for prefix in "${ORDER[@]}"; do
  for folder in "$HERE"/"$prefix"*/; do
    folder="${folder%/}"
    [ -f "$folder/solicitud.json" ] || continue
    if done_folder "$folder"; then continue; fi
    echo "$(date +%H:%M:%S) empieza $(basename "$folder")"
    if (cd "$folder" && mpiexec --allow-run-as-root --oversubscribe -n "$NP" \
          gpaw python run_dft.py > tareas.log 2>&1); then
      echo "$(date +%H:%M:%S) terminada $(basename "$folder")"
    else
      echo "$(date +%H:%M:%S) FALLÓ $(basename "$folder") (ver tareas.log)"
      failed=1
    fi
  done
done
exit $failed
