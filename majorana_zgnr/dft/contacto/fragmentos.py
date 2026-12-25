"""El salto carbono-metal con los estados del NbSe2 aislado.

    python fragmentos.py grafeno|janus     (o mpiexec -n 4 gpaw python ...)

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
solo = GPAW(str(guardado), txt=None)
fijo = solo.fixed_density(kpts=ks, symmetry="off", txt=None)
Hm, Sm = get_lcao_hamiltonian(fijo)
fermi_metal = fijo.get_fermi_level()

# --- El salto en cada altura: V = <c| H - (Ec+Em)/2 S |m>, con H y S de la celda conjunta ---
for archivo in sorted(SALIDA.glob(f"{sistema}_?.??.gpw")):
    conjunto = GPAW(str(archivo), txt=None)
    f = conjunto.fixed_density(kpts=ks, symmetry="off", txt=None)
    H, S = get_lcao_hamiltonian(f)
    fermi = f.get_fermi_level()
    if world.rank:
        continue
    m, c = orbitales(f, np.where(es_metal)[0]), orbitales(f, np.where(~es_metal)[0])
    salida = []
    for q, k in enumerate(ks):
        em, vm = eigh(completa(Hm[0, q]), completa(Sm[q]))
        for s in range(len(H)):
            h, o = completa(H[s, q]), completa(S[q])
            # El solape del metal cambia un poco al poner el carbono (corrección PAW de sus
            # núcleos): se comprueba que es pequeño y se renormaliza cada estado.
            smm = o[np.ix_(m, m)]
            parprint("  cambio máximo del solape", f"{abs(smm - completa(Sm[q])).max():.1e}")
            vm = vm / np.sqrt(np.einsum("in,ij,jn->n", vm.conj(), smm, vm).real)
            ec, vc = eigh(h[np.ix_(c, c)], o[np.ix_(c, c)])
            # Energía de cada estado del metal dentro de la celda conjunta.
            em_junto = np.einsum("in,ij,jn->n", vm.conj(), h[np.ix_(m, m)], vm).real
            cerca, nm = np.where(abs(ec - fermi) < 1.2)[0], np.where(abs(em - fermi_metal) < 2.5)[0]
            hv = vc[:, cerca].conj().T @ h[np.ix_(c, m)] @ vm[:, nm]
            sv = vc[:, cerca].conj().T @ o[np.ix_(c, m)] @ vm[:, nm]
            v = hv - (ec[cerca][:, None] + em_junto[nm][None]) / 2 * sv
            for i, n in enumerate(cerca):
                salida.append({"espin": s, "k": k, "E": float(ec[n] - fermi),
                               "E_metal": (em[nm] - fermi_metal).tolist(),
                               "E_metal_junto": (em_junto[nm] - fermi).tolist(),
                               "V2": (abs(v[i]) ** 2).tolist()})
    (SALIDA / f"fragmentos_{archivo.stem}.json").write_text(json.dumps(salida))
    parprint(archivo.stem, "hecho")
    # --- Resumen del grafeno: |V| por grupo de estados del metal ---
    if sistema == "grafeno":
        E, Ej = np.array(salida[0]["E_metal"]), np.array(salida[0]["E_metal_junto"])
        V2 = np.mean([x["V2"] for x in salida], axis=0)
        for e in np.unique(np.round(E, 1)):
            g = abs(E - e) < 0.05
            if V2[g].sum() > 1e-5:
                parprint(f"  metal {E[g].mean():+.2f} (en contacto {Ej[g].mean():+.2f}) eV: "
                         f"acoplamiento {1e3 * np.sqrt(V2[g].sum() / 3):.1f} meV")
