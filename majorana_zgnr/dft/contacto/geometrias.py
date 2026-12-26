"""Geometrías del contacto carbono-NbSe2, pequeñas para que quepan en una máquina de 31 GB.

    python geometrias.py

- grafeno: 5×5 de grafeno sobre √13×√13 de NbSe2. Es la calibración: para ella hay un valor
  publicado del acoplamiento (20 meV).
- janus: dos celdas de la cinta Janus (4,2) sobre una celda alargada de NbSe2, a 23.4° de la
  fila de Nb. No es el giro del dispositivo (0°), que pediría cientos de átomos: sirve para
  medir el salto carbono-metal, que luego se usa a cualquier giro.

- janus7, janus6 y janus5: tres, cuatro y cinco celdas de la cinta a 7.6°, 5.8° y 4.7°, los giros
  del codo. Dicen si el nivel que deja el contacto cambia con el giro. De 216 a unos 330 átomos;
  janus7 lleva casi la misma deformación que ``janus`` (-2.0 % frente a -1.7 %).

El NbSe2 absorbe toda la diferencia de tamaño; el carbono conserva la suya.
"""

import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

AQUI = Path(__file__).parent
A_NBSE2, MEDIO_ESPESOR = 3.445, 1.67       # Å; distancia Nb-Se en vertical
A_GRAFENO = 2.46
ALTURA = 3.5                               # Å entre el plano de Se y el carbono (de partida)


def nbse2(v1, v2, largo):
    """Capa 1H con vectores ``v1`` y ``v2`` (enteros en su red), v1 a lo largo de x.

    Se escala por igual en las dos direcciones para que |v1| = ``largo``.
    """
    red = A_NBSE2 * np.array([[1, 0], [0.5, np.sqrt(3) / 2]])
    c1, c2 = np.array(v1) @ red, np.array(v2) @ red
    escala, ang = largo / np.linalg.norm(c1), -np.arctan2(c1[1], c1[0])
    giro = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    celda = np.array([giro @ c1, giro @ c2]) * escala
    red = (giro @ red.T).T * escala
    # Átomos de todas las celdas que caen dentro de la supercelda.
    xy, simbolos, z = [], [], []
    hueco = (red[0] + red[1]) / 3
    for i in range(-30, 31):
        for j in range(-30, 31):
            f = np.linalg.solve(celda.T, i * red[0] + j * red[1]) + 1e-6
            if np.all((f >= 0) & (f < 1)):
                r = i * red[0] + j * red[1]
                xy += [r, r + hueco, r + hueco]
                simbolos += ["Nb", "Se", "Se"]
                z += [0, MEDIO_ESPESOR, -MEDIO_ESPESOR]
    return Atoms(simbolos, np.c_[xy, z], cell=[[*celda[0], 0], [*celda[1], 0], [0, 0, 1]],
                 pbc=[True, True, False]), escala


def junta(metal, carbono, desplaza=(0.0, 0.0)):
    """Carbono sobre el metal a ``ALTURA``, con vacío arriba y abajo."""
    c = carbono.copy()
    c.positions[:, :2] += desplaza
    c.positions[:, 2] = MEDIO_ESPESOR + ALTURA
    todo = metal + c
    todo.arrays["m0"] = np.r_[np.zeros(len(metal)), carbono.arrays["m0"]]
    todo.cell[2] = [0, 0, np.ptp(todo.positions[:, 2]) + 12]
    todo.positions[:, 2] += 6 - todo.positions[:, 2].min()
    todo.wrap()
    return todo


if __name__ == "__main__":
    destino = AQUI / "geometrias"
    destino.mkdir(exist_ok=True)
    # --- Calibración: grafeno ---
    metal, e = nbse2((3, 1), (-1, 4), 5 * A_GRAFENO)
    grafeno = Atoms([], cell=metal.cell, pbc=metal.pbc)
    a1, a2 = A_GRAFENO * np.array([1, 0]), A_GRAFENO * np.array([0.5, np.sqrt(3) / 2])
    for i in range(5):
        for j in range(5):
            for s in (np.zeros(2), (a1 + a2) / 3):
                grafeno += Atoms("C", [[*(i * a1 + j * a2 + s), 0]])
    grafeno.arrays["m0"] = np.zeros(len(grafeno))
    g = junta(metal, grafeno)
    write(destino / "grafeno.extxyz", g)
    print("grafeno", len(g), f"NbSe2 estirado {100 * (e - 1):+.1f} %")
    # --- La cinta Janus relajada en DFT, dos periodos ---
    d = json.loads((AQUI.parent / "resultados" / "janus4.json").read_text())
    cinta = Atoms(d["simbolos"], d["posiciones"], cell=[d["largo"], 0, 0], pbc=[True, 0, 0])
    cinta.positions -= cinta.positions.min(0) * [0, 1, 1]
    cinta.arrays["m0"] = np.array(d["momentos"])
    for nombre, n, v1, v2 in (
            ("janus", 2, (3, 2), (-4, 7)), ("janus7", 3, (6, 1), (-2, 6)),
            ("janus6", 4, (8, 1), (-2, 6)), ("janus5", 5, (10, 1), (2, 6))):
        larga = cinta.repeat((n, 1, 1))
        metal, e = nbse2(v1, v2, n * d["largo"])
        j = junta(metal, larga, (0, 3))
        write(destino / f"{nombre}.extxyz", j)
        ancho = metal.cell[1, 1]
        print(nombre, len(j), f"NbSe2 estirado {100 * (e - 1):+.1f} %, separación entre cintas "
              f"{ancho - np.ptp(larga.positions[:, 1]):.1f} Å", metal.cell[1])
