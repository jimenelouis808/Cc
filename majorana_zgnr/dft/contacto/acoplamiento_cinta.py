"""El acoplamiento de la cinta Janus con el NbSe2, en la unidad del modelo (meV).

    uv run python majorana_zgnr/dft/contacto/acoplamiento_cinta.py

Para cada estado de la banda útil (la del espín mayoritario que cruza el nivel de Fermi):
t = 20 meV · W(DFT) / W(modelo), con W la raíz de Σ|V|² sobre la banda metálica del NbSe2.
También imprime dónde queda el nivel de Fermi dentro de esa banda y la banda del otro espín.
"""

import json
from pathlib import Path

import numpy as np
from analiza import FORMAS, GIRO, banda_metalica, modelo
from ase import Atoms
from ase.io import read

from tbkit.majorana import wire

AQUI = Path(__file__).parent

# --- La cinta del modelo, con t y U ajustados al DFT de la cinta aislada ---
r = json.loads((AQUI.parent / "resultados" / "janus4.json").read_text())
cinta = wire.resuelve(Atoms(r["simbolos"], r["posiciones"], cell=[r["largo"], 40, 20],
                            pbc=[True, False, False]), t=2.5, U=2.5, puntos_k=24)
_, espin, banda = cinta.valencia()
celda = read(AQUI / "geometrias" / "janus.extxyz")
nb = int(np.sum(np.array(celda.get_chemical_symbols()) == "Nb"))
xy = np.array([[x + n * cinta.largo, y] for n in (0, 1) for x, y in zip(cinta.x, cinta.y,
                                                                      strict=True)])


def w_modelo(x, rama, altura, forma):
    """W del modelo en el momento x de la celda doble; rama 0 o 1 es K = πx o πx + π."""
    K = np.pi * x + np.pi * rama
    v = np.linalg.eigh(cinta.h(K, espin))[1][0, :, banda]
    estado = np.r_[v, v * np.exp(1j * K)] / np.sqrt(2)
    return modelo(celda, [x, 0], estado, xy, altura, *forma, GIRO["janus"])


for archivo in sorted((AQUI / "salida").glob("fragmentos_janus_*.json")):
    altura = float(archivo.stem.split("_")[-1])
    estados = json.loads(archivo.read_text())["salto"]
    print(f"\nJanus a {altura} Å")
    # --- Dónde está el nivel de Fermi en cada espín ---
    for s, nombre in ((0, "mayoritario"), (1, "minoritario")):
        E = np.array([e["E"] for e in estados if e["espin"] == s])
        lleno, vacio = E[E < 0].max(), E[E > 0].min()
        print(f"  espín {nombre}: el estado lleno más alto a {lleno:+.2f} eV y el vacío más bajo "
              f"a {vacio:+.2f} eV")
    # --- El acoplamiento de los estados de la banda útil ---
    ts = []
    for e in estados:
        if e["espin"] or not -0.5 < e["E"] < 0.5:
            continue
        x = e["k"][0]
        # De las dos ramas plegadas, la que está más cerca en energía (mismo orden).
        ramas = [cinta.bandas(np.pi * x + np.pi * j, espin)[0, banda] for j in (0, 1)]
        juntos = [q["E"] for q in estados if q["espin"] == 0 and q["k"] == e["k"]
                  and -0.5 < q["E"] < 0.5]
        rama = int(np.argsort(ramas)[sorted(juntos).index(e["E"])])
        W = np.sqrt(np.array(e["V2"])[banda_metalica(e["E_metal"], nb)].sum())
        t = [20 * W / w_modelo(x, rama, altura, f) for f in FORMAS]
        ts.append(t)
        print(f"  k {x:.1f} E {e['E']:+.2f} eV  W = {1e3 * W:.0f} meV -> t = "
              + ", ".join(f"{v:.1f}" for v in t) + " meV")
    ts = np.array(ts)
    print("  media por forma del salto:", ts.mean(0).round(1), " extremos:",
          ts.min().round(1), ts.max().round(1))
