"""Qué giro del tramo -1 del codo aguanta mejor un error en el nivel de contacto.

    uv run python majorana_zgnr/dft/contacto/giro_optimo.py METAL T GAMMA GIRO...

Imprime fase y gap (en Δ) de la cinta infinita entre 185 y 225 meV; el DFT da de 194 a 215.
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
argumentos, sys.argv = sys.argv[1:], sys.argv[:1]     # el otro guion no debe leer estos giros
with redirect_stdout(io.StringIO()):
    from fase_con_banda_dft import cinta  # la Janus con la banda del DFT

from tbkit.majorana import nambu  # noqa: E402
from tbkit.majorana.superconductor import Salto, Superconductor  # noqa: E402

salto = Salto(Superconductor.cargar(argumentos[0]), float(argumentos[1]))
for giro in map(float, argumentos[3:]):
    # --- El metal se integra una vez por giro; después se recorre el nivel ---
    m = nambu.completo(cinta, salto, giro, 600, gamma=1e-3 * float(argumentos[2]), ny=1001)
    print(f"{argumentos[0]} giro {giro:4.1f}: " + "  ".join(
        f"{d}:{m.enrollamiento(d / 1e3)[0]:+d}·{m.gap(d / 1e3):.2f}" for d in range(185, 226, 5)),
        flush=True)
