"""Control de la columna z incrustada: ∂μ/∂Q exacto, modo a modo, en los picos z mayores.

En los dopados, la columna z de las cargas de Born sale de la incrustación a RADIO = 6 Å
(ir_axial.py). En x, y la incrustación perdía hasta un 35 % de algunos picos frente al cálculo
por campo de la molécula entera. Aquí se mide el mismo error en z: la hélice entera se mueve a
lo largo de cada modo (±s·L, con un desplazamiento máximo por átomo de DELTA). μ_z sale de la
fase de Berry y μ_x, μ_y del dipolo abierto, en el mismo SCC que ir_axial.py. El cociente
I_incrustada / I_exacta de cada pico es el error de la incrustación.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/ir_axial_modos.py NOMBRE [N] [r/n]   # reanudable
Escribe out/.../ir_axial_modos/ (un archivo por desplazamiento) y
validation/helix480/ir_axial/NOMBRE_modos.json cuando están todos.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import ir_axial as A  # noqa: E402
import ir_hilo as I  # noqa: E402

from tbkit.infrared import (DEBYE_PER_EA, KM_PER_MOL, axial_dipole,  # noqa: E402
                            axial_dipole_difference, open_dipole)

# --- Ajustes ----------------------------------------------------------------------------
N_MODOS = 10         # los picos z mayores de la incrustación
DELTA = 0.005        # Å, desplazamiento máximo de un átomo a lo largo del modo


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    nombre = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else N_MODOS
    parte = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
    vib, atoms, _, carpeta = I.caso(nombre)
    keep = np.flatnonzero(vib.frequencies > I.E.IR_MIN_CM1)
    # Los picos z mayores con las cargas incrustadas (born_axial.npy de ir_axial.py junta)
    z = np.load(carpeta / "born_axial.npy")
    ir_z = A.intensidades(z, vib.modes[keep], [2])
    elegidos = [int(keep[t]) for t in np.argsort(ir_z)[::-1][:n]]
    fd = carpeta / "ir_axial_modos"
    fd.mkdir(exist_ok=True)
    base = atoms.get_positions()
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    eje = int(np.flatnonzero(pbc)[0])
    largo = float(np.linalg.norm(atoms.cell[eje]))
    calc = None

    # Cada modo ±: SCC de la hélice desplazada, μ abierto en x, y y de Berry en z
    trabajos = [(m, s) for m in elegidos for s in (1, -1)]
    for k, (m, signo) in enumerate(trabajos):
        if k % parte[1] != parte[0]:
            continue
        path = fd / f"mu_{m:04d}_{'p' if signo > 0 else 'm'}.npy"
        if path.exists():
            continue
        L = vib.modes[m]
        s = DELTA / np.linalg.norm(L, axis=1).max()
        sonda = atoms.copy()
        sonda.set_positions(base + signo * s * L)
        calc = calc or A.calculador()
        sonda.calc = calc
        sonda.get_potential_energy()
        mu = open_dipole(sonda, calc)
        mu[eje] = axial_dipole(calc.last_solution.system, calc._dq, nk=A.NK)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate([mu, [s]]))
        tmp.replace(path)

    # Juntar: ∂μ/∂Q exacto frente al de las cargas (z incrustada, x, y por campo)
    pares = [[fd / f"mu_{m:04d}_{t}.npy" for t in ("p", "m")] for m in elegidos]
    if not all(p.exists() for par in pares for p in par):
        sys.exit(0)
    k_ir = DEBYE_PER_EA ** 2 * KM_PER_MOL
    filas = []
    for m, (fp, fm) in zip(elegidos, pares):
        p, q = np.load(fp), np.load(fm)
        s = p[3]
        d = (p[:3] - q[:3]) / (2 * s)
        d[eje] = axial_dipole_difference(p[eje], q[eje], largo) / (2 * s)
        zc = z - z.sum(axis=0)[None] / len(z)          # misma regla de suma que mode_intensities
        dz = np.einsum("aij,ai->j", zc, vib.modes[m])
        filas.append({"modo": m, "cm1": float(vib.frequencies[m]),
                      "ir_z_exacta": float(d[eje] ** 2 * k_ir),
                      "ir_z_incrustada": float(dz[eje] ** 2 * k_ir),
                      "ir_xy_exacta": float(np.sum(np.delete(d, eje) ** 2) * k_ir),
                      "ir_xy_campo": float(np.sum(np.delete(dz, eje) ** 2) * k_ir),
                      "dmu_dQ_exacto": d.tolist(), "dmu_dQ_cargas": dz.tolist()})
    out = {"nombre": nombre, "delta_A": DELTA, "kT_eV": A.KT, "nk_berry": A.NK,
           "radio_A": A.RADIO, "modos": filas}
    (A.SALIDA / f"{nombre}_modos.json").write_text(json.dumps(out, indent=1))
    for f in filas:
        print(f"{f['cm1']:7.1f}  z exacta {f['ir_z_exacta']:7.2f}  incrustada "
              f"{f['ir_z_incrustada']:7.2f}   xy exacta {f['ir_xy_exacta']:7.2f}  campo "
              f"{f['ir_xy_campo']:7.2f}")
