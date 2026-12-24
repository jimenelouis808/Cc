#!/usr/bin/env bash
# Instala GPAW en un entorno aparte (/home/user/gpaw-env) para correr las solicitudes
# nanocarbon-dft/1 en el contenedor de la nube. Idempotente: si ya funciona, no hace nada.
#
#   bash herramientas/instalar_gpaw.sh
#   source /home/user/gpaw-env/bin/activate
#   mpiexec --allow-run-as-root -n 4 gpaw python run_dft.py
#
# Los datos PAW y las bases dzp vienen del paquete gpaw-data de PyPI (el servidor de DTU no
# es accesible desde el contenedor). D3 de Grimme: paquete dftd3.
set -euo pipefail
ENV=/home/user/gpaw-env

# Ya instalado: comprobar que importa con MPI y salir.
if [ -x "$ENV/bin/gpaw" ] && "$ENV/bin/gpaw" info 2>/dev/null | grep -q "MPI enabled *yes"; then
  echo "GPAW ya está en $ENV"
  exit 0
fi

# Bibliotecas del sistema: libxc, OpenBLAS, OpenMPI.
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libxc-dev libopenblas-dev \
  libopenmpi-dev openmpi-bin pkg-config

# Entorno de Python propio (GPAW no entra en el lockfile del espacio de trabajo).
uv venv -q --python 3.11 "$ENV"
# shellcheck disable=SC1091
source "$ENV/bin/activate"
uv pip install -q numpy scipy ase mpi4py dftd3 setuptools wheel pybind11

# Configuración de compilación: libstdc++ (la extensión usa pybind11) y sin los enlaces C++
# de MPI, que OpenMPI 4 ya no trae.
cat > "$ENV/siteconfig.py" <<'EOF'
libraries = ['xc', 'openblas', 'stdc++']
mpi = True
compiler = 'mpicc'
define_macros += [('OMPI_SKIP_MPICXX', '1'), ('MPICH_SKIP_MPICXX', '1')]
EOF
GPAW_CONFIG="$ENV/siteconfig.py" uv pip install -q --no-build-isolation gpaw

# Comprobación final.
gpaw info | grep -E "gpaw-|MPI enabled|PAW-datasets"
