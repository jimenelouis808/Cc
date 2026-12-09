"""Banda G del grafeno con el modelo de la hélice (xu_chn, C–C de Xu) y con GPAW PBE (LCAO dzp,
los ajustes de la Legion): da el factor de escala de frecuencias para presentar el Raman de la
hélice frente a la G experimental del grafeno (1582 cm⁻¹), calibrado en un sistema
independiente y nunca en una muestra propia. El factor se reporta al lado de las frecuencias
sin escalar; no se aplica en silencio.

Uso, desde packages/tbkit:
    python out/helix480/calibracion_G/grafeno_G.py tb       # a de equilibrio y G con k 24/48/64
    python out/helix480/calibracion_G/grafeno_G.py gpaw     # lo mismo con GPAW (k 24 y 36)
    python out/helix480/calibracion_G/grafeno_G.py informe  # calibracion_G.json
La G es el modo óptico doble en Γ de la celda primitiva (dos átomos): no hace falta supercelda.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

# --- Ajustes ---------------------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent
G_EXPERIMENTAL = 1582.0     # cm⁻¹, grafeno (Ferrari et al., PRL 97, 187401 (2006))
KT_TB = 0.05                # eV, el de la hélice (helix_study.KT)
DELTA = 0.005               # Å, desplazamiento de las diferencias finitas
VACIO = 15.0                # Å entre capas (GPAW)


def grafeno(a, vacio=VACIO):
    # Celda primitiva hexagonal, dos átomos.
    cell = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, vacio]]
    return Atoms("C2", scaled_positions=[[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]],
                 cell=cell, pbc=[True, True, False])


def frecuencia_G(atoms, nombre):
    # Γ por diferencias finitas; la G es el par óptico en el plano (los dos modos más altos).
    from ase.vibrations import Vibrations
    vib = Vibrations(atoms, delta=DELTA, name=str(AQUI / nombre))
    vib.run()
    f = np.sort(np.real(vib.get_frequencies()))
    vib.clean()
    return float(f[-1]), float(f[-2])


def parametro_red(calc_de_a, a0, paso=0.01, n=5):
    # a de equilibrio: parábola por n puntos alrededor de a0 (energía por celda).
    a = a0 + paso * (np.arange(n) - n // 2)
    e = []
    for x in a:
        at = grafeno(x)
        at.calc = calc_de_a()
        e.append(at.get_potential_energy())
    c = np.polyfit(a, e, 2)
    return float(-c[1] / (2 * c[0]))


# --- tbkit: xu_chn (para C puro = Xu) -----------------------------------------------------
def tb():
    out = AQUI / "tb.json"
    if out.exists():
        return
    from tbkit.calculator import TBCalculator
    from tbkit.params import load_parameters
    model = load_parameters("xu_chn")
    res = {"modelo": "xu_chn (C–C de Xu)", "kT_eV": KT_TB, "G": {}}
    # Parámetro de red con la malla más fina; las frecuencias, a ese a.
    a = parametro_red(lambda: TBCalculator(model, kpts=(64, 64, 1), kT=KT_TB), 1.42 * np.sqrt(3))
    res["a_A"] = a
    for k in (24, 48, 64):
        at = grafeno(a)
        at.calc = TBCalculator(model, kpts=(k, k, 1), kT=KT_TB)
        res["G"][str(k)] = frecuencia_G(at, f"vib_tb_{k}")
        print("tb k", k, res["G"][str(k)], flush=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


# --- GPAW PBE, LCAO dzp como en la Legion ------------------------------------------------------
def gpaw():
    out = AQUI / "gpaw.json"
    if out.exists():
        return
    from gpaw import GPAW, FermiDirac

    def calc(k, txt):
        return GPAW(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(k, k, 1),
                    occupations=FermiDirac(0.05), convergence={"density": 1e-6},
                    # Sin simetría puntual: los desplazamientos de las diferencias finitas
                    # la rompen (SymmetryBrokenError).
                    symmetry={"point_group": False}, txt=str(AQUI / txt))
    res = {"ajustes": "LCAO dzp, PBE, h 0.2 Å, Fermi-Dirac 0.05 eV", "G": {}}
    a = parametro_red(lambda: calc(24, "red_gpaw.txt"), 2.467)
    res["a_A"] = a
    for k in (24, 36):
        at = grafeno(a)
        at.calc = calc(k, f"G_gpaw_{k}.txt")
        res["G"][str(k)] = frecuencia_G(at, f"vib_gpaw_{k}")
        print("gpaw k", k, res["G"][str(k)], flush=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


# --- Informe: factores de escala ------------------------------------------------------------
def informe():
    tbr = json.loads((AQUI / "tb.json").read_text())
    g_tb = max(tbr["G"][max(tbr["G"], key=int)])
    res = {"G_experimental_cm1": G_EXPERIMENTAL, "G_tbkit_cm1": g_tb, "a_tbkit_A": tbr["a_A"],
           "factor_experimento_sobre_tbkit": G_EXPERIMENTAL / g_tb,
           "convergencia_tbkit_k": tbr["G"]}
    if (AQUI / "gpaw.json").exists():
        gp = json.loads((AQUI / "gpaw.json").read_text())
        g_gp = max(gp["G"][max(gp["G"], key=int)])
        res.update({"G_gpaw_cm1": g_gp, "a_gpaw_A": gp["a_A"],
                    "factor_gpaw_sobre_tbkit": g_gp / g_tb,
                    "convergencia_gpaw_k": gp["G"]})
    (AQUI / "calibracion_G.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    {"tb": tb, "gpaw": gpaw, "informe": informe}[sys.argv[1]]()
