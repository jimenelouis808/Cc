"""DFT del contacto carbono-NbSe2: altura, imán, carga y salto entre los dos.

    mpiexec -n 4 gpaw python contacto_gpaw.py SISTEMA ALTURA [ALTURA...]

SISTEMA es ``grafeno`` o ``janus``; ALTURA, la distancia en Å entre el carbono y el plano de Se.
Reanudable: cada altura es un cálculo aparte y se salta si ya tiene resultado.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from ase.parallel import parprint, world
from gpaw import GPAW, FermiDirac
from gpaw.lcao.tools import get_lcao_hamiltonian
from scipy.linalg import eigh

AQUI = Path(__file__).parent
SALIDA = AQUI / "salida"

# --- Método: PBE con orbitales localizados (hacen falta para separar carbono y metal). La
#     dispersión (D3) se suma después, en analiza.py, porque no cambia los electrones. ---
METODO = dict(mode="lcao", basis=os.environ.get("BASE", "dzp"), xc="PBE", h=0.2,
              occupations=FermiDirac(0.02), convergence={"density": 1e-4}, maxiter=300,
              mixer={"backend": "pulay", "beta": 0.03, "nmaxold": 7, "weight": 50.0})
# --- Puntos k: la misma densidad, unos 0.03 1/Å, en las dos celdas ---
MALLA = {"prueba": (4, 4, 1), "grafeno": (3, 3, 1), "janus": (3, 2, 1)}


def orbitales(calc, atomos):
    """Índices de los orbitales de base de una lista de átomos."""
    n = [setup.nao for setup in calc.dft.setups]
    inicio = np.cumsum([0, *n])
    return np.concatenate([np.arange(inicio[a], inicio[a + 1]) for a in atomos])


def completa(m):
    """Matriz hermítica entera a partir del triángulo inferior, que es el que GPAW garantiza."""
    baja = np.tril(m, -1)
    return baja + baja.conj().T + np.diag(np.diag(m).real)


def salto(calc, atoms, sistema, spin_n):
    """Elementos |V|² entre los estados π útiles del carbono y los estados del metal.

    H y S en orbitales localizados se parten en carbono (C, H) y metal (Nb, Se). En cada parte
    se diagonaliza su bloque; V = <carbono| H - E S |metal> con E la energía del estado del
    carbono, que es el salto correcto cuando las dos bases se solapan.
    """
    simbolos = np.array(atoms.get_chemical_symbols())
    # --- Puntos k: el K del grafeno (plegado) o varios a lo largo de la cinta ---
    if sistema != "janus":
        ks = [[2 / 3, 1 / 3, 0], [1 / 3, 2 / 3, 0]]
    else:
        ks = [[x, 0, 0] for x in np.linspace(0, 0.5, 6)]
    fijo = calc.fixed_density(kpts=ks, symmetry="off", txt=None)
    H, S = get_lcao_hamiltonian(fijo)
    salida = []
    if world.rank == 0:
        fermi = fijo.get_fermi_level()
        c = orbitales(fijo, np.where((simbolos == "C") | (simbolos == "H"))[0])
        m = orbitales(fijo, np.where((simbolos == "Nb") | (simbolos == "Se"))[0])
        for s in range(spin_n):
            for q, k in enumerate(ks):
                h, o = completa(H[s, q]), completa(S[q])
                ec, vc = eigh(h[np.ix_(c, c)], o[np.ix_(c, c)])
                em, vm = eigh(h[np.ix_(m, m)], o[np.ix_(m, m)])
                cerca = np.where(abs(ec - fermi) < 1.2)[0]
                metal = np.where(abs(em - fermi) < 2.5)[0]
                for i in cerca:
                    v = vc[:, i].conj() @ (h[np.ix_(c, m)] - ec[i] * o[np.ix_(c, m)]) @ vm[:, metal]
                    salida.append({"espin": s, "k": k, "E": float(ec[i] - fermi),
                                   "E_metal": (em[metal] - fermi).tolist(),
                                   "V2": (abs(v) ** 2).tolist()})
    return salida


def mulliken(calc, atomos):
    """Electrones de valencia en ``atomos`` (Mulliken): Σ_k,s peso · Tr(ρ S)."""
    H, S = get_lcao_hamiltonian(calc)
    pesos, fermi = calc.get_k_point_weights(), calc.get_fermi_level()
    total = 0.0
    if world.rank == 0:
        i = orbitales(calc, atomos)
        for s in range(len(H)):
            for q in range(H.shape[1]):
                h, o = completa(H[s, q]), completa(S[q])
                e, v = eigh(h, o)
                f = 2 / len(H) / (np.exp(np.clip((e - fermi) / 0.02, -500, 500)) + 1)
                total += pesos[q] * float((f * (v[i].conj() * (o @ v)[i]).real.sum(0)).sum())
    return world.sum_scalar(total)


def calcula(sistema, altura):
    destino = SALIDA / f"{sistema}_{altura:.2f}{os.environ.get('SUFIJO', '')}.json"
    if destino.exists():
        parprint(destino.name, "ya está hecho")
        return
    # --- El carbono se mueve en bloque hasta la altura pedida ---
    atoms = read(AQUI / "geometrias" / f"{sistema}.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    carbono = (s == "C") | (s == "H")
    atoms.positions[carbono, 2] = atoms.positions[s == "Se", 2].max() + altura
    m0 = atoms.arrays.pop("m0")
    con_iman = np.abs(m0).max() > 0.01
    if con_iman:
        atoms.set_initial_magnetic_moments(1.5 * m0)
    # --- Densidad y energía ---
    guardado = destino.with_suffix(".gpw")
    if guardado.exists():
        calc = GPAW(str(guardado), txt=None)
        energia = calc.get_potential_energy()
    else:
        atoms.calc = calc = GPAW(**METODO, kpts=MALLA[sistema], spinpol=con_iman,
                                 txt=str(destino.with_suffix(".txt")))
        energia = atoms.get_potential_energy()
        calc.write(str(guardado))
    # --- Carga: potencial y carga por orbitales (Mulliken) del carbono ---
    suma = mulliken(calc, np.where(carbono)[0])
    momentos = calc.get_magnetic_moments() if con_iman else np.zeros(len(atoms))
    datos = {"sistema": sistema, "altura": altura, "energia": energia,
             "fermi": calc.get_fermi_level(), "electrones_carbono": suma,
             "electrones_carbono_neutro": float(4 * (s == "C").sum() + (s == "H").sum()),
             "momento": float(calc.get_magnetic_moment()) if con_iman else 0.0,
             "momento_carbono": float(momentos[carbono].sum()), "momentos": momentos.tolist()}
    # --- El salto ---
    datos["salto"] = salto(calc, atoms, sistema, 2 if con_iman else 1)
    if world.rank == 0:
        destino.write_text(json.dumps(datos))
    parprint(destino.name, f"E={energia:.3f} eV  m(carbono)={datos['momento_carbono']:.2f} μB")


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    for h in sys.argv[2:]:
        calcula(sys.argv[1], float(h))
