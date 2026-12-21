"""Fragmentos de la fase 3 de L5: coroneno, coranuleno (pentágono curvado) y anilina.

Para separar el error de tbkit del de la referencia GPAW (base dzp frente a tzp y a la rejilla
FD) en moléculas donde todo es barato, con el mismo protocolo que la hélice:
  - geometría relajada con xu_chn (tbkit), modos de su hessiana;
  - modos elegidos por carácter: el estiramiento C=C tipo G (1450-1750 cm⁻¹, peso en C > 0.7;
    entre esos, el de mayor actividad de tbkit, porque en coroneno el más alto es inactivo por
    simetría y daría cero en los dos métodos), la respiración radial, y en la anilina la tijera
    del NH₂ y el estiramiento C–N;
  - geometrías x0 ± s·L con 0.01 Å de desplazamiento atómico máximo (las de la hélice);
  - predicción de tbkit (α y dα/dQ, tensor completo, molécula aislada) guardada ANTES de que
    GPAW calcule nada, con el SHA-256 de cada archivo en prediccion_tbkit.json.

Escribe validation/legion/fragmentos_alpha/NOMBRE/{relajado.extxyz, modes.json,
mode_KKKK_p/m.extxyz, prediccion_tbkit.json}.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/fragmentos_f3.py
"""
# --- Módulos ---------------------------------------------------------------------------
import hashlib
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import graphene, molecule
from ase.io import write

from tbkit.dipoles import polarizability_finite_field
from tbkit.hamiltonian import System
from tbkit.modes import vibrations
from tbkit.params import load_parameters
from tbkit.tasks import relax

# --- Ajustes ----------------------------------------------------------------------------
MODELO = "xu_chn"
SALIDA = Path("validation/legion/fragmentos_alpha")
MAX_DESPLAZAMIENTO = 0.01      # Å, el de la hélice y la coil
CAMPO = 0.002                  # V/Å, campo finito de tbkit (lineal; el de sus tests)
KT = 0.01
CH, NH = 1.09, 1.01            # Å, enlaces iniciales (la relajación los fija)


# --- Constructores: estructuras iniciales, luego relajadas con tbkit ------------------------
def _hidrogenar(carbonos: Atoms) -> Atoms:
    # Un H en cada C con dos vecinos, hacia fuera (bisectriz opuesta a sus vecinos).
    pos = carbonos.positions
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    hs = []
    for i in range(len(pos)):
        vec = np.flatnonzero((d[i] > 0.1) & (d[i] < 1.7))
        if len(vec) == 2:
            fuera = 2 * pos[i] - pos[vec].sum(axis=0)
            hs.append(pos[i] + CH * fuera / np.linalg.norm(fuera))
    return carbonos + Atoms("H" * len(hs), positions=hs)


def coroneno() -> Atoms:
    # Siete hexágonos de grafeno alrededor del centro de uno: 24 C.
    g = graphene(size=(8, 8, 1), vacuum=0.0)
    g.pbc = False
    centro = None
    # Centro de un hexágono: promedio de un anillo cerca del centro de la lámina.
    medio = g.positions.mean(axis=0)
    cerca = np.argsort(np.linalg.norm(g.positions - medio, axis=1))[:30]
    d = np.linalg.norm(g.positions[cerca][:, None] - g.positions[cerca][None], axis=-1)
    for i in range(len(cerca)):
        anillo = cerca[np.flatnonzero(np.abs(d[i] - 2.84) < 0.05)]
        if len(anillo):
            centro = 0.5 * (g.positions[cerca[i]] + g.positions[anillo[0]])
            break
    r = np.linalg.norm(g.positions - centro, axis=1)
    c = g[np.argsort(r)[:24]]
    return _hidrogenar(Atoms("C24", positions=c.positions - c.positions.mean(axis=0)))


def coranuleno() -> Atoms:
    # Casquete de C60: un pentágono, sus 5 vecinos y los 10 siguientes (20 C, cuenco).
    c60 = molecule("C60")
    pos = c60.positions
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    vecinos = [set(np.flatnonzero((d[i] > 0.1) & (d[i] < 1.6))) for i in range(60)]
    # Pentágono que contiene al átomo 0: ciclo de 5 por sus vecinos.
    pent = None
    for a in vecinos[0]:
        for b in vecinos[a] - {0}:
            for c in vecinos[b] - {0, a}:
                for e in vecinos[c] - {0, a, b}:
                    if 0 in vecinos[e]:
                        pent = [0, a, b, c, e]
    eje = pos[pent].mean(axis=0)
    eje /= np.linalg.norm(eje)
    orden = np.argsort(-(pos @ eje))[:20]
    return _hidrogenar(Atoms("C20", positions=pos[orden] - pos[orden].mean(axis=0)))


def anilina() -> Atoms:
    # Benceno con un H cambiado por NH₂ (piramidal; la relajación lo ajusta).
    b = molecule("C6H6")
    h = [a.index for a in b if a.symbol == "H"][0]
    c = int(np.argmin([np.linalg.norm(b.positions[h] - p) if s == "C" else 9
                       for s, p in zip(b.get_chemical_symbols(), b.positions, strict=True)]))
    u = b.positions[h] - b.positions[c]
    u /= np.linalg.norm(u)
    n = b.positions[c] + 1.40 * u
    perp = np.cross(u, [0, 0, 1.0])
    perp /= np.linalg.norm(perp)
    h1 = n + NH * (0.4 * u + 0.8 * perp + 0.45 * np.array([0, 0, 1]))
    h2 = n + NH * (0.4 * u - 0.8 * perp + 0.45 * np.array([0, 0, 1]))
    del b[h]
    return b + Atoms("NHH", positions=[n, h1, h2])


# --- Elección de modos por carácter ----------------------------------------------------------
def elegir(vib, atoms, nombre):
    f = vib.frequencies
    L = vib.modes                                        # (modos, N, 3), L = e/√m
    w = np.sum(L ** 2, axis=2)
    w = w / w.sum(axis=1, keepdims=True)
    sym = np.array(atoms.get_chemical_symbols())
    c = sym == "C"
    centro = atoms.positions[c].mean(axis=0)
    radial = atoms.positions - centro
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    elegidos = {}
    # G: candidatos C=C en 1450-1750 con casi todo el peso en C; se elige luego, entre ellos,
    # el de mayor actividad (los demás son inactivos por simetría en coroneno, D6h).
    g = [k for k in range(len(f)) if 1450 < f[k] < 1750 and w[k, c].sum() > 0.7]
    if g:
        elegidos["G"] = g
    # Respiración: máxima proyección radial y en fase de los C, 200-1100 cm⁻¹.
    proy = np.array([np.sum(np.einsum("ax,ax->a", L[k][c], radial[c])) /
                     np.sqrt(np.sum(L[k][c] ** 2) * c.sum()) for k in range(len(f))])
    rb = [k for k in range(len(f)) if 200 < f[k] < 1100]
    elegidos["respiracion"] = max(rb, key=lambda k: abs(proy[k]))
    if nombre == "anilina":
        nh = (sym == "H") & (np.min(np.linalg.norm(
            atoms.positions[:, None] - atoms.positions[sym == "N"][None], axis=-1), axis=1) < 1.2)
        tij = [k for k in range(len(f)) if 1400 < f[k] < 1800]
        elegidos["tijera_NH2"] = max(tij, key=lambda k: w[k, nh].sum())
        n = int(np.flatnonzero(sym == "N")[0])
        cn = [k for k in range(len(f)) if 1000 < f[k] < 1450]
        elegidos["C-N"] = max(cn, key=lambda k: w[k, n])
    return elegidos


def plano(a):
    return {k: float(a[i, j]) for k, (i, j) in
            {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2),
             "yz": (1, 2)}.items()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- Programa: construir, relajar, modos, geometrías ± y predicción de tbkit -----------------
if __name__ == "__main__":
    model = load_parameters(MODELO)
    for nombre, build in (("coroneno", coroneno), ("coranuleno", coranuleno),
                          ("anilina", anilina)):
        carpeta = SALIDA / nombre
        carpeta.mkdir(parents=True, exist_ok=True)
        atoms = build()
        atoms.center(vacuum=8.0)
        atoms.pbc = False
        info, rel = relax(atoms, model, kT=KT, fmax=0.005)
        if not info["converged"]:
            raise RuntimeError(f"{nombre}: la relajación no convergió ({info}).")
        rel.calc = None
        write(carpeta / "relajado.extxyz", rel)
        vib = vibrations(rel, model, kT=KT)
        modos = elegir(vib, rel, nombre)
        filas, pred = [], {"modelo": MODELO, "campo_V_A": CAMPO, "kT_eV": KT, "modos": {}}
        alpha0 = polarizability_finite_field(System.build(rel, model), field=CAMPO, kT=KT)
        pred["alpha_equilibrio"] = plano(alpha0)
        if "G" in modos:
            # El candidato G de mayor actividad en el plano y fuera de él (traza del tensor²).
            def actividad(k):
                L = vib.modes[k]
                s = MAX_DESPLAZAMIENTO / float(np.linalg.norm(L, axis=1).max())
                a = [polarizability_finite_field(System.build(Atoms(rel.symbols,
                     positions=rel.positions + sg * s * L, cell=rel.cell), model),
                     field=CAMPO, kT=KT) for sg in (1, -1)]
                return float(np.sum(((a[0] - a[1]) / (2 * s)) ** 2))
            pred["candidatos_G"] = {int(k): round(float(vib.frequencies[k]), 1)
                                    for k in modos["G"]}
            modos["G"] = max(modos["G"], key=actividad)
        for etiqueta, k in modos.items():
            L = vib.modes[k]
            s = MAX_DESPLAZAMIENTO / float(np.linalg.norm(L, axis=1).max())
            alphas = {}
            for g, signo in (("p", 1), ("m", -1)):
                a = rel.copy()
                a.positions = rel.positions + signo * s * L
                path = carpeta / f"mode_{k:04d}_{g}.extxyz"
                write(path, a)
                alphas[g] = polarizability_finite_field(System.build(a, model), field=CAMPO,
                                                        kT=KT)
            d = (alphas["p"] - alphas["m"]) / (2 * s)
            filas.append({"mode": int(k), "etiqueta": etiqueta,
                          "cm1": round(float(vib.frequencies[k]), 1), "step_Q": s})
            pred["modos"][f"mode_{k:04d}"] = {
                "etiqueta": etiqueta, "dalpha_dQ": plano(d),
                "sha256": {g: sha(carpeta / f"mode_{k:04d}_{g}.extxyz") for g in "pm"}}
            print(nombre, etiqueta, k, round(float(vib.frequencies[k]), 1), plano(d), flush=True)
        (carpeta / "modes.json").write_text(json.dumps(
            {"max_displacement_A": MAX_DESPLAZAMIENTO, "modes": filas}, indent=1))
        (carpeta / "prediccion_tbkit.json").write_text(json.dumps(pred, indent=1))
