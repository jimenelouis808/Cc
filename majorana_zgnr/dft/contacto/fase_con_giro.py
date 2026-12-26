"""Sin puerta: fase y gap al nivel que deja el contacto (210 meV) según el giro de la cinta.

    uv run python majorana_zgnr/dft/contacto/fase_con_giro.py METAL T GAMMA PARTE PARTES
    ... METAL T GAMMA giros 5,6,7        (mapa fino: niveles de 150 a 250)

Si dos giros cercanos tienen fases opuestas, basta un codo de la cinta para hacer la frontera.
Da también los niveles vecinos (190 y 230) porque el del contacto tiene su propio error.
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
argumentos, sys.argv = sys.argv[1:], sys.argv[:1]     # el otro guion no debe leer estos giros
with redirect_stdout(io.StringIO()):
    from fase_con_banda_dft import cinta  # la Janus con la banda del DFT

from tbkit.majorana import nambu  # noqa: E402
from tbkit.majorana.superconductor import Salto, Superconductor  # noqa: E402

metal = argumentos[0]
t, gamma = map(float, argumentos[1:3])
if argumentos[3] == "giros":
    giros, niveles = [float(g) for g in argumentos[4].split(",")], range(150, 251, 10)
else:
    parte, partes = map(int, argumentos[3:5])
    giros, niveles = np.arange(-30, 31, 2)[parte::partes], (190, 210, 230)
salto = Salto(Superconductor.cargar(metal), t)

# --- Todos los giros distintos: la red del NbSe2 se repite cada 120° y cambia de signo cada 60 ---
for giro in giros:
    f = nambu.completo(cinta, salto, float(giro), 300, gamma=1e-3 * gamma, ny=901)
    print(f"{metal} giro {giro:+.0f}: " + "  ".join(
        f"{d}:{f.enrollamiento(d / 1e3)[0]:+d}·{f.gap(d / 1e3):.2f}" for d in niveles),
        flush=True)
