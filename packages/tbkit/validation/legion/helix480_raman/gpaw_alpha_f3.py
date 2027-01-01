"""Fase 3 de L5: barras de error de la referencia GPAW (desplazamiento, campo, vacío).

Mismo cálculo que gpaw_alpha.py (LCAO dzp, PBE, h 0.2, k (1,1,2), Fermi-Dirac 0.01 eV; dipolo
con E = 0, E x, E y en las geometrías ±), con una variante cada vez. Se corre dentro de la
carpeta del dopante:

    python ../gpaw_alpha_f3.py mode_1388 escala 2      # desplazamiento doble: ±2s
    python ../gpaw_alpha_f3.py mode_1388 campo 0.0025  # campo a la mitad, solo en +s
    python ../gpaw_alpha_f3.py mode_1259 vacio 5       # 5 Å más de vacío en x e y

Escribe mode_KKKK_<variante><valor>.json (las mismas claves que gpaw_alpha.py: p_0, p_x, p_y,
m_0, ...). Reanudable: cada dipolo se guarda en cuanto converge. Las geometrías de la variante
se construyen aquí a partir de mode_KKKK_p/m.extxyz (centro x0 = (p+m)/2, u = (p-m)/2).

Qué prueba cada una:
  escala  linealidad en el desplazamiento: dα/dQ con ±2s debe igualar el de ±s (en otro caso,
          el ±s está dominado por ruido numérico o por anarmonía).
  campo   linealidad en el campo: α(+s) con la mitad del campo debe igualar el de 0.005 V/Å.
  vacio   convergencia en el vacío de α y dα/dQ (bordes de la celda en x e y).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read
from gpaw import GPAW, FermiDirac
from gpaw.external import ConstantElectricField

# --- Ajustes: los de gpaw_alpha.py ---------------------------------------------------------
FIELD = 0.005
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 2),
                occupations=FermiDirac(0.01),
                convergence={"density": 1e-7, "eigenstates": 1e-10})
DIRECTIONS = {"0": [1, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0]}


# --- Geometrías de la variante ---------------------------------------------------------------
def geometrias(mode, variante, valor):
    p, m = read(f"{mode}_p.extxyz"), read(f"{mode}_m.extxyz")
    if variante == "escala":
        # Centro del modo y medio desplazamiento: ±valor·u.
        x0 = 0.5 * (p.positions + m.positions)
        u = 0.5 * (p.positions - m.positions)
        p.positions, m.positions = x0 + valor * u, x0 - valor * u
    elif variante == "vacio":
        # Celda más ancha en x e y; los átomos, recentrados en el plano.
        for a in (p, m):
            a.cell[0, 0] += valor
            a.cell[1, 1] += valor
            a.positions[:, :2] += 0.5 * valor
    geoms = {"p": p, "m": m}
    return {"p": p} if variante == "campo" else geoms


def campo_de(tag, valor, variante):
    # "0" es un campo nulo del mismo tipo que los otros dos (mismo hamiltoniano).
    fuerza = valor if variante == "campo" else FIELD
    return ConstantElectricField(0.0 if tag == "0" else fuerza, DIRECTIONS[tag])


# --- Un modo y una variante: para cada campo, +s desde cero y −s desde la densidad de +s ---
def run(mode, variante, valor):
    out = Path(f"{mode}_{variante}{valor:g}.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    data.setdefault("variante", {"tipo": variante, "valor": valor, "campo_base": FIELD})
    geoms = geometrias(mode, variante, valor)
    for tag in ("0", "x", "y"):
        atoms = None
        for g, new in geoms.items():
            key = f"{g}_{tag}"
            if key in data:
                continue
            if atoms is None:
                # Copia: sin ella, set_positions de −s movía geoms["p"] y los campos x, y de +s se
                # calculaban en la geometría −s (error de la variante escala, 29-dic).
                atoms = new.copy()
                atoms.calc = GPAW(txt=f"{out.stem}_{key}.txt",
                                  external=campo_de(tag, valor, variante), **SETTINGS)
            else:
                atoms.calc.set(txt=f"{out.stem}_{key}.txt")
                atoms.set_positions(new.positions)
            atoms.get_potential_energy()
            data[key] = [float(x) for x in atoms.calc.get_dipole_moment()]
            # −s debe ser un cálculo nuevo: su dipolo no puede ser idéntico al de +s.
            if g == "m" and data.get(f"p_{tag}") == data[key]:
                raise RuntimeError(f"{key}: dipolo idéntico al de p_{tag} (¿no recalculó?)")
            out.write_text(json.dumps(data))
            print(out.stem, key, data[key], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]))
