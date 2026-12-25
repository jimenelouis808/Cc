"""Del DFT del contacto al parámetro del modelo: el acoplamiento, en meV.

    uv run python majorana_zgnr/dft/contacto/analiza.py      (desde el entorno de tbkit)

Se compara la misma magnitud en los dos: W = raíz de Σ|V|² entre un estado π del carbono y
los estados de la banda metálica del NbSe2 (la que cruza el nivel de Fermi). Sumar toda la
banda evita depender de cómo caen los niveles en una celda pequeña. En el modelo W es
proporcional al acoplamiento, así que t = 20 meV · W(DFT) / W(modelo).
"""

import json
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.majorana.superconductor import Salto, Superconductor

AQUI = Path(__file__).parent
MEDIO_ESPESOR = 1.67


def modelo(atoms, k, estado, posiciones, altura, alcance, vpi, giro):
    """W (eV) con el salto del modelo para un estado del carbono, en la misma supercelda."""
    sc = Superconductor.cargar("NbSe2")
    sc.height = altura + MEDIO_ESPESOR
    sa = Salto(sc, 20.0, alcance, vpi)
    celda = atoms.cell[:2, :2]
    area, rec = abs(np.linalg.det(celda)), 2 * np.pi * np.linalg.inv(celda).T
    c, s = np.cos(giro), np.sin(giro)
    # Vectores k + G de la supercelda. Los que difieren en un vector de la red del NbSe2 llegan
    # al mismo estado del metal, así que sus amplitudes se suman antes de elevar al cuadrado.
    n = np.arange(-25, 26)
    G = (np.array(np.meshgrid(n, n)).reshape(2, -1).T + np.array(k[:2])) @ rec
    G = G[np.hypot(*G.T) < 4.5]
    px, py = c * G[:, 0] + s * G[:, 1], -s * G[:, 0] + c * G[:, 1]
    amplitud = sa.momento(px, py) * (np.exp(-1j * G @ posiciones.T) @ estado)[:, None]
    b = 2 * np.pi / sc.a * np.array([[1, -1 / np.sqrt(3)], [0, 2 / np.sqrt(3)]])
    f = np.linalg.solve(b.T, np.array([px, py])).T
    clave = np.round(f - np.floor(f + 1e-6), 4) % 1
    total = 0.0
    for q in np.unique(clave, axis=0):
        mismo = np.all(clave == q, axis=1)
        _, v = np.linalg.eigh(sc.h(*(q @ b), 1))
        total += abs(np.vdot(v[:, sc.band], amplitud[mismo].sum(0))) ** 2
    return float(np.sqrt(total / (area * sc.area)))


def banda_metalica(E):
    """Los estados de la banda del nivel de Fermi: sin huecos de más de 0.25 eV en medio."""
    E = np.asarray(E)
    orden = np.sort(E)
    i = np.searchsorted(orden, 0)
    a = b = min(i, len(orden) - 1)
    while a > 0 and orden[a] - orden[a - 1] < 0.25:
        a -= 1
    while b < len(orden) - 1 and orden[b + 1] - orden[b] < 0.25:
        b += 1
    return (E >= orden[a]) & (E <= orden[b])


def grafeno_modelo(atoms, altura, alcance, vpi):
    """W del modelo para los dos estados de Dirac del grafeno (uno por subred)."""
    s = np.array(atoms.get_chemical_symbols())
    xy = atoms.positions[s == "C"][:, :2]
    K = np.array([4 * np.pi / 3 / 2.46, 0])
    k = atoms.cell[:2, :2] @ K / (2 * np.pi)           # K del grafeno, plegado en la celda
    lados = np.arange(len(xy)) % 2
    return [modelo(atoms, k - np.floor(k), np.where(lados == i, np.exp(1j * xy @ K), 0)
                   / np.sqrt(len(xy) / 2), xy, altura, alcance, vpi, GIRO["grafeno"])
            for i in (0, 1)]


#: Ángulo de la fila de Nb con el eje x de cada celda (geometrias.py), en radianes.
GIRO = {"grafeno": -np.arctan2(np.sqrt(3) / 2, 3.5), "janus": -np.arctan2(np.sqrt(3), 4.0)}
FORMAS = ((0.45, 0), (0.9, 0), (0.45, -0.5))

for archivo in sorted((AQUI / "salida").glob("*.json")):
    d = json.loads(archivo.read_text())
    if d["sistema"] == "prueba":
        continue
    atoms = read(AQUI / "geometrias" / f"{d['sistema']}.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    carbono = s == "C"
    print(f"\n{archivo.stem}: E = {d['energia']:.3f} eV, momento del carbono "
          f"{d['momento_carbono']:+.2f} μB, electrones que gana "
          f"{d['electrones_carbono'] - d['electrones_carbono_neutro']:+.2f} (Mulliken)")
    for x in d["salto"]:
        m = banda_metalica(x["E_metal"])
        W = np.sqrt(np.array(x["V2"])[m].sum())
        print(f"  espín {x['espin']} k {np.round(x['k'][:2], 2)} E {x['E']:+.2f} eV  "
              f"W = {1e3 * W:.1f} meV ({m.sum()} estados del metal, "
              f"{np.array(x['E_metal'])[m].min():+.2f} a {np.array(x['E_metal'])[m].max():+.2f})")
    if d["sistema"] == "grafeno":
        for al, vp in FORMAS:
            W = grafeno_modelo(atoms, d["altura"], al, vp)
            print(f"  modelo con t = 20 meV, alcance {al}, Vπ/Vσ {vp}: W = {1e3 * W[0]:.1f} y "
                  f"{1e3 * W[1]:.1f} meV")
