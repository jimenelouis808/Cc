"""Una sola puerta: la mitad izquierda de la cinta barre su nivel y la derecha queda como la
deja el contacto (210 meV bajo el tope de la banda, según el DFT).

    uv run python majorana_zgnr/dft/contacto/barrido_puerta.py METAL T GAMMA [DESORDEN SORTEOS]

T, GAMMA y DESORDEN (energía al azar uniforme en ±DESORDEN por celda) en meV; giro de 4°.
Para cada nivel de la izquierda da la fase y el gap de una cinta infinita, y los niveles de la
cinta finita de dos tramos con la parte de cada uno que está en la frontera. Guarda un JSON en
salida/. Lo que se busca: la fase cambia y vuelve, el gap se cierra dos veces y el nivel de la
frontera solo está a cero entre los dos cierres.
"""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
argumentos, sys.argv = sys.argv[1:], sys.argv[:1]     # el otro guion no debe leer estos giros
with redirect_stdout(io.StringIO()):
    from fase_con_banda_dft import cinta  # la Janus con la banda del DFT

from tbkit.majorana import nambu, wall  # noqa: E402
from tbkit.majorana.superconductor import Salto, Superconductor  # noqa: E402

metal = argumentos[0]
t, gamma = map(float, argumentos[1:3])
desorden = float(argumentos[3]) if len(argumentos) > 3 else 0.0
sorteos = int(argumentos[4]) if len(argumentos) > 4 else 1
CONTACTO, CELDAS = 0.210, 300

# --- El metal integrado: se calcula una vez y vale para todo el barrido ---
f = nambu.completo(cinta, Salto(Superconductor.cargar(metal), t), 4.0, 2 * CELDAS,
                   gamma=1e-3 * gamma, ny=1201)
fase0, gap0 = f.enrollamiento(CONTACTO)[0], f.gap(CONTACTO)
print(f"{metal} t {t:g} Γ {gamma:g} desorden {desorden:g}: contacto (210) fase {fase0:+d}, "
      f"gap {gap0:.2f}")

# --- El barrido de la puerta ---
filas = []
for d in np.arange(40, 281, 10) / 1e3:
    fila = {"d": 1e3 * d, "fase": f.enrollamiento(d)[0], "gap": f.gap(d), "sorteos": []}
    banda = f.banda((d + CONTACTO) / 2)
    for semilla in range(sorteos):
        r = wall.pared(banda, d, CONTACTO, CELDAS, desorden=1e-3 * desorden, semilla=semilla)
        fila["sorteos"].append({"E": r.niveles.tolist(), "centro": r.peso_pared.tolist(),
                                "modos": r.modos(), "en_pared": r.en_pared})
    filas.append(fila)
    e = np.array([s["E"][:3] for s in fila["sorteos"]])
    par = np.mean([s["modos"] == 2 and s["en_pared"] > 1.5 for s in fila["sorteos"]])
    print(f"  {1e3 * d:3.0f}: fase {fila['fase']:+d} gap {fila['gap']:.2f} | niveles (mediana) "
          + " ".join(f"{x:.3f}" for x in np.median(e, 0)) + f" | con par {100 * par:.0f} %")

(AQUI / "salida" / f"barrido_{metal}_{t:g}_{gamma:g}_{desorden:g}.json").write_text(json.dumps(
    {"metal": metal, "t": t, "gamma": gamma, "desorden": desorden, "contacto": 210,
     "gap_contacto": gap0, "fase_contacto": fase0, "filas": filas}))
