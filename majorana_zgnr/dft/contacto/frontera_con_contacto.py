"""La cinta finita con dos tramos: ¿hay un par de niveles a cero en la frontera?

    uv run python majorana_zgnr/dft/contacto/frontera_con_contacto.py METAL T GAMMA D1 D2 [CELDAS]

METAL es la clave del archivo de superconductores; T, GAMMA, D1 y D2 van en meV; giro de 4°.
Imprime los niveles en unidades de Δ y dónde está cada uno (nm desde el centro). Con D1 = D2 es
el control: no debe quedar nada en el centro. Un nivel a cero, por sí solo, no es la prueba.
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

from tbkit.majorana import nambu, wall  # noqa: E402
from tbkit.majorana.superconductor import Salto, Superconductor  # noqa: E402

metal = argumentos[0]
t, gamma, d1, d2 = map(float, argumentos[1:5])
celdas = int(argumentos[5]) if len(argumentos) > 5 else 300

# --- El metal integrado en toda la zona y la cinta con sus dos tramos ---
f = nambu.completo(cinta, Salto(Superconductor.cargar(metal), t), 4.0, 2 * celdas,
                   gamma=1e-3 * gamma)
fases = [f.enrollamiento(1e-3 * d)[0] for d in (d1, d2)]
r = wall.pared(f, 1e-3 * d1, 1e-3 * d2, celdas)

# --- Cada nivel: energía y fracción del estado en el tercio central ---
x = np.asarray(r.x)
centro = np.abs(x) < (x[-1] - x[0]) / 6
print(f"{metal} t {t:g} Γ {gamma:g} {d1:g}/{d2:g} meV, {x[-1] - x[0]:.0f} nm, fases {fases}: "
      + " ".join(f"{e:.4f}({100 * p[centro].sum() / p.sum():.0f}%)"
                 for e, p in zip(r.niveles, r.densidad, strict=True)))
