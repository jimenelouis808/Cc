"""Reajusta el NbSe2 de tres orbitales a las bandas del DFT con espín-órbita.

    uv run python majorana_zgnr/dft/contacto/ajusta_nbse2.py ARCHIVO.json [RETENCION]

Parte de los parámetros publicados (arXiv:1906.01922) y los mueve lo mínimo para reproducir la
banda que cruza el nivel de Fermi y su desdoblamiento de espín. Imprime el error antes y
después, y los parámetros nuevos.
"""

import json
import sys
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from tbkit.majorana.superconductor import Superconductor

d = json.loads(open(sys.argv[1]).read())
RETENCION = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
sc = Superconductor.cargar("NbSe2")

# --- Todos los momentos del DFT: líneas, círculo del grafeno y malla de la zona irreducible ---
kg, x = 4 * np.pi / 3 / 2.46, np.linspace(0, 1, 41)
g = -np.radians(d["giros"])
k = np.concatenate([np.c_[kg * np.cos(g), kg * np.sin(g)],
                    np.c_[x * 4 * np.pi / 3 / sc.a, 0 * x],
                    np.c_[0 * x, x * 2 * np.pi / np.sqrt(3) / sc.a],
                    np.array(d["malla"])[:, :2]])
ref = np.sort(np.concatenate([d["circulo"], d["gk"], d["gm"], d["par_malla"]]), 1)
media, abre = ref.mean(1), ref[:, 1] - ref[:, 0]
#: Pesa lo cercano al nivel de Fermi, que es lo que induce el apareamiento.
peso = np.exp(-(media / 0.25) ** 2) + 0.05
nombres = list(sc.hoppings)
p0 = np.array([sc.hoppings[n] for n in nombres] + [sc.soc])


def metal(p):
    m = deepcopy(sc)
    m.hoppings, m.soc = dict(zip(nombres, p[:-1], strict=True)), p[-1]
    return m


def estados(p):
    """Los estados de la banda activa: con ellos se acopla el carbono, no solo con su energía."""
    return np.linalg.eigh(metal(p).h(k[:, 0], k[:, 1], 1))[1][..., 0]


def bandas(p):
    m = metal(p)
    e = np.sort([np.linalg.eigvalsh(m.h(k[:, 0], k[:, 1], s))[:, 0] for s in (1, -1)], 0)
    return e.mean(0), e[1] - e[0]


def residuo(p):
    m, a = bandas(p)
    # El último término retiene los parámetros cerca de los publicados.
    return np.r_[peso * (m - media), 2 * peso * (a - abre), RETENCION * (p - p0)]


def informe(p, titulo):
    m, a = bandas(p)
    cerca = np.abs(media) < 0.2
    print(f"{titulo}: error a menos de 0.2 eV de E_F, {1e3 * np.std((m - media)[cerca]):.0f} meV "
          f"(sesgo {1e3 * np.mean((m - media)[cerca]):+.0f}); desdoblamiento, "
          f"{1e3 * np.sqrt(np.mean((a - abre)[cerca] ** 2)):.0f} meV")
    print("   círculo del grafeno, error por giro (meV):",
          dict(zip(d["giros"], np.round(1e3 * (m - media)[:16]).astype(int).tolist(), strict=True)))


informe(p0, "publicado")
p = least_squares(residuo, p0).x
informe(p, "reajustado")
parecido = np.abs((estados(p0).conj() * estados(p)).sum(1)) ** 2
print(f"mayor cambio de un parámetro, {np.abs(p - p0).max():.2f} eV; parecido de los estados cerca "
      f"de E_F, media {parecido[np.abs(media) < 0.2].mean():.3f}, mínimo "
      f"{parecido[np.abs(media) < 0.2].min():.3f}")
print(json.dumps({"soc": round(p[-1], 4),
                  "hoppings": {n: round(v, 4) for n, v in zip(nombres, p, strict=False)}}))
