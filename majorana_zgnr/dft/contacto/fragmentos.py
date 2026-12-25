"""El salto carbono-metal con los estados del NbSe2 aislado.

    mpiexec -n 4 gpaw python fragmentos.py SISTEMA metal   # el NbSe2 solo (se guarda)
    python fragmentos.py SISTEMA                           # el salto, en un solo proceso

Va momento a momento para no guardar todas las matrices a la vez: en la Janus cada una son
112 MB.

``contacto_gpaw.py`` saca los estados del metal de su bloque en la celda conjunta. Ese bloque
trae estados falsos: los orbitales del Nb llegan hasta el carbono e imitan sus estados (en el
grafeno, una copia del punto de Dirac a +0.28 eV). Aquí los estados del metal salen de un
cálculo del NbSe2 solo, en la misma celda y con la misma base. Usa las densidades ya guardadas
en ``salida/*.gpw``; escribe ``salida/fragmentos_*.json``, que son los que valen.
"""

import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402
from ase.parallel import parprint, world  # noqa: E402
from contacto_gpaw import MALLA, METODO, SALIDA, completa, orbitales  # noqa: E402
from gpaw import GPAW  # noqa: E402
from gpaw.lcao.tools import get_lcao_hamiltonian  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

sistema = sys.argv[1]
ks = [[2 / 3, 1 / 3, 0]] if sistema == "grafeno" else [[x, 0, 0] for x in np.linspace(0, 0.5, 6)]

# --- El metal solo, en su sitio dentro de la celda conjunta ---
atoms = read(AQUI / "geometrias" / f"{sistema}.extxyz")
simbolos = np.array(atoms.get_chemical_symbols())
es_metal = (simbolos == "Nb") | (simbolos == "Se")
assert es_metal[:es_metal.sum()].all(), "el metal tiene que ir primero: comparte los índices"
guardado = SALIDA / f"metal_{sistema}.gpw"
if not guardado.exists():
    metal = atoms[es_metal]
    del metal.arrays["m0"]
    metal.calc = GPAW(**METODO, kpts=MALLA[sistema], txt=str(guardado.with_suffix(".txt")))
    metal.get_potential_energy()
    metal.calc.write(str(guardado))
if world.size > 1 or "metal" in sys.argv[2:]:
    parprint("metal listo; el salto se calcula en un solo proceso")
    sys.exit()
solo = GPAW(str(guardado), txt=None)


def matrices(calc, k):
    """H (por espín, eV) y S en un momento, con la densidad guardada."""
    f = calc.fixed_density(kpts=[k], symmetry="off", txt=None)
    H, S = get_lcao_hamiltonian(f)
    return [completa(h) for h in H[:, 0]], completa(S[0]), f


# --- El metal aislado: energías y estados en cada momento ---
metal_k = []
for k in ks:
    h, o, _ = matrices(solo, k)
    e, v = eigh(h[0], o)
    e -= solo.get_fermi_level()
    cerca = abs(e) < 2.5
    metal_k.append((e[cerca], v[:, cerca], o))

for archivo in sorted(SALIDA.glob(f"{sistema}_?.??.gpw")):
    conjunto = GPAW(str(archivo), txt=None)
    fermi = conjunto.get_fermi_level()
    # --- El salto: V = <c| H - (Ec+Em)/2 S |m>, con H y S de la celda conjunta ---
    salida = []
    for k, (em, vm, sm) in zip(ks, metal_k):
        H, o, f = matrices(conjunto, k)
        m, c = orbitales(f, np.where(es_metal)[0]), orbitales(f, np.where(~es_metal)[0])
        # El solape del metal cambia un poco al poner el carbono (corrección PAW de sus
        # núcleos): se comprueba que es pequeño y se renormaliza cada estado.
        smm = o[np.ix_(m, m)]
        assert abs(smm - sm).max() < 1e-2, "las bases del metal no coinciden"
        vm = vm / np.sqrt(np.einsum("in,in->n", vm.conj(), smm @ vm).real)
        for s, h in enumerate(H):
            ec, vc = eigh(h[np.ix_(c, c)], o[np.ix_(c, c)])
            cerca = np.where(abs(ec - fermi) < 1.2)[0]
            em_junto = np.einsum("in,in->n", vm.conj(), h[np.ix_(m, m)] @ vm).real
            hv = vc[:, cerca].conj().T @ h[np.ix_(c, m)] @ vm
            sv = vc[:, cerca].conj().T @ o[np.ix_(c, m)] @ vm
            v = hv - (ec[cerca][:, None] + em_junto[None]) / 2 * sv
            for i, n in enumerate(cerca):
                salida.append({"espin": s, "k": k, "E": float(ec[n] - fermi),
                               "E_metal": em.tolist(),
                               "E_metal_junto": (em_junto - fermi).tolist(),
                               "V2": (abs(v[i]) ** 2).tolist()})
    # --- Carga del carbono por orbitales (Mulliken): suma de peso · Tr(rho S) ---
    electrones = 0.0
    for k, peso in zip(conjunto.get_ibz_k_points(), conjunto.get_k_point_weights()):
        H, o, f = matrices(conjunto, list(k))
        c = orbitales(f, np.where(~es_metal)[0])
        for h in H:
            e, v = eigh(h, o)
            ocupa = 2 / len(H) / (np.exp(np.clip((e - fermi) / 0.02, -500, 500)) + 1)
            electrones += peso * float((ocupa * (v[c].conj() * (o[c] @ v)).real.sum(0)).sum())
    neutro = 4 * (simbolos == "C").sum() + (simbolos == "H").sum()
    (SALIDA / f"fragmentos_{archivo.stem}.json").write_text(
        json.dumps({"carga": electrones - float(neutro), "salto": salida}))
    print(archivo.stem, "hecho", flush=True)
