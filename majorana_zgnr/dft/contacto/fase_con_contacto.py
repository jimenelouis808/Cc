"""Fases de la Janus con lo que da el DFT del contacto: banda, acoplamiento y nivel de Fermi.

    uv run python majorana_zgnr/dft/contacto/fase_con_contacto.py T GAMMA GIRO [ALCANCE VPI [METAL [MU]]]

T y GAMMA en meV, GIRO en grados. Imprime, para cada nivel bajo el tope de la banda, la fase
(enrollamiento) y el hueco en unidades de Δ. El contacto deja el nivel de Fermi a unos 210 meV.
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

from tbkit.majorana import tasks  # noqa: E402

t, gamma, giro = map(float, argumentos[:3])
alcance, vpi = map(float, argumentos[3:5]) if len(argumentos) > 3 else (0.45, 0.0)
caso = tasks.completa({"cinta": {"t": 2.5, "U": 2.5}})
sc = caso["superconductor"]
# METAL es la clave del archivo de superconductores; MU desplaza su nivel de Fermi (eV).
sc["clave"] = argumentos[5] if len(argumentos) > 5 else "NbSe2"
sc["mu"] = float(argumentos[6]) if len(argumentos) > 6 else None
for nombre, valor in (("t_meV", t), ("gamma_meV", gamma), ("alcance", alcance), ("vpi", vpi)):
    lugar = next(v for v in caso.values() if isinstance(v, dict) and nombre in v)
    lugar[nombre] = valor
f = tasks.completo(cinta, caso, giro, 600, 701)
niveles = np.arange(20, 341, 20)
r = [(f.enrollamiento(x / 1e3)[0], f.gap(x / 1e3)) for x in niveles]
print(f"t {t:.0f} Γ {gamma:.0f} giro {giro:.0f}° forma {alcance}/{vpi} {sc['clave']} {sc['mu'] or 0:+g}: "
      + " ".join(f"{x}:{a:+d}·{g:.2f}" for x, (a, g) in zip(niveles, r, strict=True)))
