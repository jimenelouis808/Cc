# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""Enlace C–N de la amina (a031_h037) en un fragmento de la pared: GPAW frente a tbkit.

L3 dio fuerzas PBE de ~2 eV/Å en C31 y N480 sobre la geometría de tbkit, frente a un
fondo de 0.78 eV/Å en la hélice sin dopar. La hélice de 480 átomos no se puede relajar
con GPAW aquí, así que se recorta la pared alrededor del sitio (6 enlaces desde C31 por el
grafo, sin contactos con otras vueltas), se tapan los enlaces cortados con H y se relaja
solo el centro con los dos métodos. Se comparan longitudes, ángulos y los modos del grupo.

Uso, desde packages/tbkit:
    python out/helix480/amina_fragmento/fragmento.py cortar        # fragmento.extxyz
    python out/helix480/amina_fragmento/fragmento.py punto tb|gpaw # fuerzas sin relajar
    python out/helix480/amina_fragmento/fragmento.py relajar tb|gpaw
    python out/helix480/amina_fragmento/fragmento.py modos tb|gpaw # hessiana del centro
    python out/helix480/amina_fragmento/fragmento.py informe       # comparacion.json
Cada paso deja su archivo y se salta si ya existe; la relajación se reanuda desde su
trayectoria y los modos desde la caché de ase.vibrations.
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
HELICE = Path("validation/legion/helix480_dopants/a031_h037")   # geometría de tbkit y L3
SEMILLA = 31            # C unido al N
RADIO = 6               # enlaces desde la semilla que entran en el fragmento
LIBRES = 3              # enlaces desde C31/C37 que se relajan; el resto queda fijo
CH_TAPA = 1.09          # Å, longitud de los C–H de tapa
CORTES = {("C", "C"): 1.75, ("C", "N"): 1.7, ("N", "H"): 1.2, ("C", "H"): 1.25}
FMAX = {"tb": 0.01, "gpaw": 0.03}          # eV/Å
DELTA = 0.01                               # Å, desplazamiento de los modos
# GPAW como en L3 (LCAO dzp, PBE, h 0.2) pero sin periodicidad (molécula con vacío).
VACIO = 6.0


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


# --- Paso 1: recortar la pared alrededor de la amina -----------------------------------
def cortar():
    out = AQUI / "fragmento.extxyz"
    if out.exists():
        return
    a = read(HELICE / "structure.extxyz")
    i, j, D = neighbor_list("ijD", a, CORTES)
    vecinos = {}
    for ii, jj, dd in zip(i, j, D):
        vecinos.setdefault(int(ii), []).append((int(jj), dd))
    # Búsqueda en anchura por el grafo de enlaces, desenrollando la periodicidad del eje.
    pos, dist, cola = {SEMILLA: a.positions[SEMILLA].copy()}, {SEMILLA: 0}, deque([SEMILLA])
    while cola:
        k = cola.popleft()
        if dist[k] == RADIO:
            continue
        for m, dd in vecinos[k]:
            if m not in dist:
                dist[m], pos[m] = dist[k] + 1, pos[k] + dd
                cola.append(m)
    sel = sorted(dist)
    # Tapas: un H por enlace cortado, a 1.09 Å en la dirección del C que falta.
    simbolos, posiciones, tapas = [a[k].symbol for k in sel], [pos[k] for k in sel], []
    for k in sel:
        for m, dd in vecinos[k]:
            if m not in dist:
                simbolos.append("H")
                posiciones.append(pos[k] + CH_TAPA * dd / np.linalg.norm(dd))
                tapas.append(sel.index(k))
    frag = Atoms(simbolos, positions=posiciones)
    frag.center(vacuum=VACIO)
    # Centro libre: a ≤ LIBRES enlaces de C31 o C37, más el N y sus H; lo demás fijo.
    centro = [n for n, k in enumerate(sel)
              if dist[k] <= LIBRES or a[k].symbol in ("N", "H")]
    frag.info["indices_helice"] = json.dumps(sel)
    frag.info["libres"] = json.dumps(centro)
    write(out, frag)
    print("fragmento:", frag.get_chemical_formula(), len(centro), "libres,",
          len(tapas), "tapas")


def fragmento():
    f = read(AQUI / "fragmento.extxyz")
    libres = json.loads(f.info["libres"])
    f.set_constraint(FixAtoms([n for n in range(len(f)) if n not in libres]))
    return f, libres


# --- Paso 2: fuerzas en la geometría de tbkit (valida el recorte) --------------------------
# Si el fragmento representa bien la hélice, tbkit da fuerzas ~0 en el centro (estaba
# relajado) y GPAW las mismas ~2 eV/Å de L3 en C31 y N.
def punto(metodo):
    out = AQUI / f"punto_{metodo}.json"
    if out.exists():
        return
    f, libres = fragmento()
    f.calc = calc(metodo, f"punto_{metodo}.txt")
    F = f.get_forces(apply_constraint=False)
    norma = np.linalg.norm(F, axis=1)
    sel = json.loads(f.info["indices_helice"])
    out.write_text(json.dumps({
        "energia_eV": float(f.get_potential_energy()),
        "fuerza_centro_rms": float(np.sqrt((norma[libres] ** 2).mean())),
        "fuerza_centro_max": float(norma[libres].max()),
        "fuerzas_centro": {str(sel[n]): float(norma[n]) for n in libres}}, indent=1))
    print(metodo, out.read_text()[:400])


# --- Paso 3: relajar el centro --------------------------------------------------------------
def relajar(metodo):
    out = AQUI / f"relajado_{metodo}.extxyz"
    if out.exists():
        return
    from ase.optimize import BFGS
    f, _ = fragmento()
    traj = AQUI / f"relajar_{metodo}.traj"
    # Reanudar: última geometría de la trayectoria si existe.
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


# --- Paso 4: modos del grupo (hessiana del centro por diferencias finitas) ------------------
def modos(metodo):
    out = AQUI / f"modos_{metodo}.json"
    if out.exists():
        return
    from ase.vibrations import Vibrations
    f = read(AQUI / f"relajado_{metodo}.extxyz")
    libres = json.loads(read(AQUI / "fragmento.extxyz").info["libres"])
    f.calc = calc(metodo, f"modos_{metodo}.txt")
    vib = Vibrations(f, indices=libres, delta=DELTA, name=str(AQUI / f"vib_{metodo}"))
    vib.run()
    e = vib.get_energies()
    freq = np.real(e) / 1.239841984e-4 * np.sign(np.real(e) + 1e-12)
    # Peso de cada modo en el NH2 y el C–N: identifica los modos de la amina.
    sel = json.loads(read(AQUI / "fragmento.extxyz").info["indices_helice"])
    grupo = [n for n, k in enumerate(sel) if k in (480, 481, 482, 31)]
    pesos = []
    for m in range(len(freq)):
        L = vib.get_mode(m)
        w = (L ** 2).sum(axis=1)
        pesos.append(float(w[grupo].sum() / w.sum()))
    out.write_text(json.dumps({"frecuencias_cm1": [float(x) for x in freq],
                               "peso_NH2_CN": pesos}, indent=1))


# --- Paso 5: informe -----------------------------------------------------------------------
def geometria(f, sel):
    n = {k: sel.index(k) for k in (480, 481, 482, 483, 31, 37, 27, 65)}
    d = lambda x, y: float(f.get_distance(n[x], n[y]))
    ang = lambda x, y, z: float(f.get_angle(n[x], n[y], n[z]))
    return {"C31-N": d(31, 480), "N-H481": d(480, 481), "N-H482": d(480, 482),
            "C31-C37": d(31, 37), "C37-H483": d(37, 483), "C31-C27": d(31, 27),
            "C31-C65": d(31, 65), "H-N-H": ang(481, 480, 482), "C31-N-H481": ang(31, 480, 481),
            "C37-C31-N": ang(37, 31, 480),
            "piramidal_N": float(360 - ang(481, 480, 482) - ang(31, 480, 481)
                                 - ang(31, 480, 482))}


def informe():
    base = read(AQUI / "fragmento.extxyz")
    sel = json.loads(base.info["indices_helice"])
    res = {"geometria": {"helice_tbkit": geometria(base, sel)}}
    for m in ("tb", "gpaw"):
        p = AQUI / f"relajado_{m}.extxyz"
        if p.exists():
            res["geometria"][f"fragmento_{m}"] = geometria(read(p), sel)
        for paso in ("punto", "modos"):
            q = AQUI / f"{paso}_{m}.json"
            if q.exists():
                data = json.loads(q.read_text())
                if paso == "modos":
                    # Solo los modos con ≥ 30 % en el NH2 + C31: los de la amina.
                    data = [(round(fq, 1), round(w, 2)) for fq, w in
                            zip(data["frecuencias_cm1"], data["peso_NH2_CN"]) if w >= 0.3]
                res[f"{paso}_{m}"] = data
    (AQUI / "comparacion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False)[:3000])


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    paso = sys.argv[1]
    if paso == "cortar":
        cortar()
    elif paso == "informe":
        informe()
    else:
        {"punto": punto, "relajar": relajar, "modos": modos}[paso](sys.argv[2])
