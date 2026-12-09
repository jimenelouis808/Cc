# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""Divacancia piridínica (4 N) p037_038 de la hélice de 480 en un fragmento: ¿es la geometría
de tbkit un mínimo de PBE?

L3 dio fuerzas PBE de 7.9 eV/Å en N40 sobre la geometría de tbkit: en ella N33–N40 = 1.97 Å y
N40–C37 = 1.90 Å (la relajación de tbkit los acercó desde 2.29–2.48 Å). Se recorta la pared
alrededor de los cuatro N (6 enlaces por el grafo, sin contactos con otras vueltas), se tapan
los enlaces cortados con H y se relaja el centro con GPAW y con tbkit, desde la geometría de
tbkit. Se comparan las distancias N–N y N–C que definen la divacancia.

Uso, desde packages/tbkit:
    python out/helix480/piridinico_fragmento/fragmento.py cortar
    python out/helix480/piridinico_fragmento/fragmento.py punto tb|gpaw
    python out/helix480/piridinico_fragmento/fragmento.py relajar tb|gpaw
    python out/helix480/piridinico_fragmento/fragmento.py informe
Cada paso deja su archivo y se salta si ya existe; la relajación se reanuda desde su
trayectoria.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.neighborlist import neighbor_list

# --- Rutas y ajustes ---------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent
HELICE = Path("validation/legion/helix480_dopants/p037_038")   # geometría de tbkit y L3
RADIO = 6               # enlaces desde cualquier N que entran en el fragmento
LIBRES = 3              # enlaces desde algún N que se relajan; el resto queda fijo
CH_TAPA = 1.09          # Å
# Enlaces del grafo: C–N hasta 1.7 Å, así N40···C37 (1.90) y N33···N40 (1.97) no cuentan.
CORTES = {("C", "C"): 1.75, ("C", "N"): 1.7, ("C", "H"): 1.25}
FMAX = {"tb": 0.01, "gpaw": 0.03}
VACIO = 6.0
PARES = [(33, 40), (31, 72), (40, 72), (31, 33), (40, 37), (33, 34), (27, 63)]


def gpaw_calc(txt):
    from gpaw import GPAW, FermiDirac
    return GPAW(mode="lcao", basis="dzp", xc="PBE", h=0.2, occupations=FermiDirac(0.05),
                convergence={"density": 1e-6}, txt=str(AQUI / txt))


def tb_calc():
    from tbkit.calculator import TBCalculator
    from tbkit.params import load_parameters
    return TBCalculator(load_parameters("xu_chn"), kT=0.05)


def calc(metodo, txt):
    return tb_calc() if metodo == "tb" else gpaw_calc(txt)


# --- Paso 1: recortar la pared alrededor de los cuatro N ------------------------------------
def cortar():
    out = AQUI / "fragmento.extxyz"
    if out.exists():
        return
    a = read(HELICE / "structure.extxyz")
    nitro = [i for i in range(len(a)) if a[i].symbol == "N"]
    i, j, D = neighbor_list("ijD", a, CORTES)
    vecinos = {}
    for ii, jj, dd in zip(i, j, D):
        vecinos.setdefault(int(ii), []).append((int(jj), dd))
    # Búsqueda en anchura desde los cuatro N a la vez, desenrollando la periodicidad del eje
    # (posiciones relativas a N40 por imagen mínima).
    ref = a.positions[nitro[0]]
    pos, dist, cola = {}, {}, deque()
    for n in nitro:
        pos[n] = ref + a.get_distance(nitro[0], n, mic=True, vector=True)
        dist[n] = 0
        cola.append(n)
    while cola:
        k = cola.popleft()
        if dist[k] == RADIO:
            continue
        for m, dd in vecinos.get(k, []):
            if m not in dist:
                dist[m], pos[m] = dist[k] + 1, pos[k] + dd
                cola.append(m)
    # Un átomo de fuera unido a dos o más del fragmento entra (si no, sus dos tapas chocan).
    while True:
        cuenta = {}
        for k in dist:
            for m, dd in vecinos.get(k, []):
                if m not in dist:
                    cuenta.setdefault(m, []).append(pos[k] + dd)
        extra = {m: p[0] for m, p in cuenta.items() if len(p) >= 2}
        if not extra:
            break
        for m, p in extra.items():
            dist[m], pos[m] = RADIO + 1, p
    sel = sorted(dist)
    # Tapas: un H por enlace cortado.
    simbolos, posiciones = [a[k].symbol for k in sel], [pos[k] for k in sel]
    for k in sel:
        for m, dd in vecinos.get(k, []):
            if m not in dist:
                simbolos.append("H")
                posiciones.append(pos[k] + CH_TAPA * dd / np.linalg.norm(dd))
    frag = Atoms(simbolos, positions=posiciones)
    frag.center(vacuum=VACIO)
    # Comprobación: ningún par de átomos del fragmento más cerca que 1.0 Å (vueltas ajenas).
    d = frag.get_all_distances()
    np.fill_diagonal(d, 9)
    assert d.min() > 0.95, d.min()
    centro = [n for n, k in enumerate(sel) if dist[k] <= LIBRES]
    frag.info["indices_helice"] = json.dumps(sel)
    frag.info["libres"] = json.dumps(centro)
    write(out, frag)
    print("fragmento:", frag.get_chemical_formula(), len(centro), "libres")


def fragmento():
    f = read(AQUI / "fragmento.extxyz")
    libres = json.loads(f.info["libres"])
    f.set_constraint(FixAtoms([n for n in range(len(f)) if n not in libres]))
    return f, libres


# --- Paso 2: fuerzas en la geometría de tbkit (valida el recorte frente a L3) ----------------
def punto(metodo):
    out = AQUI / f"punto_{metodo}.json"
    if out.exists():
        return
    f, libres = fragmento()
    f.calc = calc(metodo, f"punto_{metodo}.txt")
    F = np.linalg.norm(f.get_forces(apply_constraint=False), axis=1)
    sel = json.loads(f.info["indices_helice"])
    out.write_text(json.dumps({
        "energia_eV": float(f.get_potential_energy()),
        "fuerza_centro_max": float(F[libres].max()),
        "fuerzas_N_y_C37": {str(k): float(F[sel.index(k)]) for k in (31, 33, 40, 72, 37)}},
        indent=1))
    print(metodo, out.read_text())


# --- Paso 3: relajar el centro --------------------------------------------------------------
def relajar(metodo):
    out = AQUI / f"relajado_{metodo}.extxyz"
    if out.exists():
        return
    from ase.optimize import BFGS
    f, _ = fragmento()
    traj = AQUI / f"relajar_{metodo}.traj"
    if traj.exists() and traj.stat().st_size > 0:
        try:
            f.positions = read(traj, index=-1).positions
        except Exception:
            pass
    f.calc = calc(metodo, f"relajar_{metodo}.txt")
    opt = BFGS(f, trajectory=str(traj), append_trajectory=True,
               logfile=str(AQUI / f"relajar_{metodo}.log"))
    opt.run(fmax=FMAX[metodo], steps=400)
    write(out, f)


# --- Paso 4: informe: distancias de la divacancia -------------------------------------------
def informe():
    base = read(AQUI / "fragmento.extxyz")
    sel = json.loads(base.info["indices_helice"])
    geo = lambda f: {f"{x}-{y}": float(f.get_distance(sel.index(x), sel.index(y)))
                     for x, y in PARES}
    res = {"geometria": {"helice_tbkit": geo(base)}}
    for m in ("tb", "gpaw"):
        p = AQUI / f"relajado_{m}.extxyz"
        if p.exists():
            res["geometria"][f"fragmento_{m}"] = geo(read(p))
        q = AQUI / f"punto_{m}.json"
        if q.exists():
            res[f"punto_{m}"] = json.loads(q.read_text())
    (AQUI / "comparacion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    paso = sys.argv[1]
    if paso in ("cortar", "informe"):
        {"cortar": cortar, "informe": informe}[paso]()
    else:
        {"punto": punto, "relajar": relajar}[paso](sys.argv[2])
