"""IR de la hélice 480 con luz polarizada a lo largo del eje: cargas de Born completas
(columna axial por la fase de Berry, tbkit.infrared.axial_dipole) por desplazamientos.

Pristine: solo un átomo por órbita del tornillo C10 (48 átomos × 6 desplazamientos); el resto
se obtiene girando, Z*(g a) = R Z*(a) Rᵀ. Dopados: los átomos a menos de RADIO del heteroátomo
(los mismos que la hessiana incrustada); fuera, las cargas de la pristine (mismo orden de
átomos fuera de la región, comprobado como en hessiana_local). En los dopados, las columnas de
campo x, y se toman del cálculo por campo de la molécula entera (born_hilo_kt0.01.npy, exacto):
el dopante cambia las cargas mucho más allá de RADIO (hueco pequeño), y la incrustación a 6 Å
perdía hasta un 35 % en picos xy del grafítico. Solo la columna z sale de la incrustación; su
error se estima con el que la incrustación comete en x, y (error_incrustacion_xy). kT 0.01 eV (el ensanchamiento
de 0.05 entraba en la respuesta Raman; aquí, con el llenado a T = 0 de la fase de Berry, se
usa el mismo SCC que la referencia de GPAW).

Uso, desde packages/tbkit:
    python validation/helix480/scripts/ir_axial.py filas NOMBRE [r/n]   # reanudable, por partes
    python validation/helix480/scripts/ir_axial.py junta NOMBRE         # Z* completas e IR
Escribe out/helix480/.../born_axial.npy y validation/helix480/ir_axial/NOMBRE.json.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import ir_hilo as I  # noqa: E402

from tbkit.calculator import TBCalculator  # noqa: E402
from tbkit.infrared import born_rows, mode_intensities  # noqa: E402
from tbkit.params import load_parameters  # noqa: E402

# --- Ajustes ----------------------------------------------------------------------------
KT = 0.01            # eV, el de GPAW
NK = 4               # k de la cadena de Berry (4 y 8 dan el mismo Δμ a 10⁻⁶)
DELTA = 0.005        # Å, el desplazamiento de born_rows
RADIO = 6.0          # Å, la región de la hessiana incrustada
SALIDA = Path("validation/helix480/ir_axial")
hs = I.E.hs


def calculador():
    return TBCalculator(load_parameters(hs.MODEL), kpts=(1, 1, hs.KZ), kT=KT)


# --- Átomos con filas propias -----------------------------------------------------------
def filas_de(nombre, atoms):
    if nombre == "pristine":
        return hs.screw_of(atoms).representatives()
    centros = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "C"]
    d = atoms.get_all_distances(mic=True)[centros].min(axis=0)
    return sorted(int(i) for i in np.flatnonzero(d <= RADIO))


# --- Cargas completas: girar las de los representantes, o incrustar en la pristine ---------
def completas(nombre, atoms, carpeta):
    reg = filas_de(nombre, atoms)
    rows = born_rows(atoms, calculador, carpeta / "born_axial_fd", reg, DELTA, axial_nk=NK)
    if rows is None:
        return None
    if nombre == "pristine":
        screw = hs.screw_of(atoms)
        z = np.full((len(atoms), 3, 3), np.nan)
        for slot, r in enumerate(reg):
            for k in range(screw.order):
                rot = screw.rotation(k)
                z[int(screw.perms[k][r])] = rot @ rows[slot] @ rot.T
        if np.isnan(z).any():
            raise ValueError("las órbitas no cubren todos los átomos")
        return z
    _, quitados = I.E.STRUCTURES[nombre]
    zp = np.load(hs.folder("pristine") / "born_axial.npy")
    keep = [i for i in range(len(zp)) if i not in quitados]
    n = len(keep)
    fuera = [i for i in range(len(atoms)) if i not in set(reg)]
    if any(i >= n for i in fuera):
        raise ValueError("un átomo añadido queda fuera de la región")
    z = np.zeros((len(atoms), 3, 3))
    z[fuera] = zp[[keep[i] for i in fuera]]
    z[reg] = rows
    return z


# --- Dopados: columnas x, y exactas (por campo) y z incrustada; error de la incrustación --------
def con_campo_xy(z, carpeta, modos):
    zh = np.load(carpeta / "born_hilo_kt0.01.npy")
    if np.abs(z[:, :, :2] - zh[:, :, :2]).max() > 1.0:
        raise ValueError("born_hilo_kt0.01 no corresponde a esta estructura")
    zinc = z.copy()
    z = z.copy()
    z[:, :, :2] = zh[:, :, :2]
    ea = intensidades(zinc, modos, [0, 1])
    eh = intensidades(z, modos, [0, 1])
    top = np.argsort(eh)[::-1][:10]
    err = {"total_incrustada_sobre_exacta": float(ea.sum() / eh.sum()),
           "picos_10_mayores_cociente": [float(ea[t] / eh[t]) for t in top],
           "fila_max_diferencia_e": float(np.abs(zinc[:, :, :2] - zh[:, :, :2]).max())}
    return z, err


def intensidades(z, modos, columnas):
    zz = z.copy()
    zz[:, :, [c for c in range(3) if c not in columnas]] = np.nan
    return mode_intensities(zz, modos)[0]


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    paso, nombre = sys.argv[1], sys.argv[2]
    vib, atoms, _, carpeta = I.caso(nombre)
    if paso == "filas":
        parte = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
        reg = filas_de(nombre, atoms)
        born_rows(atoms, calculador, carpeta / "born_axial_fd", reg, DELTA, parte, axial_nk=NK)
        sys.exit(0)
    z = completas(nombre, atoms, carpeta)
    if z is None:
        sys.exit("faltan filas")
    keep = np.flatnonzero(vib.frequencies > I.E.IR_MIN_CM1)
    f = vib.frequencies[keep]
    err = None
    if nombre != "pristine":
        z, err = con_campo_xy(z, carpeta, vib.modes[keep])
    np.save(carpeta / "born_axial.npy", z)
    ir_xyz, info = mode_intensities(z, vib.modes[keep])
    zxy = z.copy()
    zxy[:, :, 2] = np.nan
    ir_xy, _ = mode_intensities(zxy, vib.modes[keep])
    zz = z.copy()
    zz[:, :, :2] = np.nan
    ir_z, _ = mode_intensities(zz, vib.modes[keep])
    out = {"nombre": nombre, "kT_eV": KT, "nk_berry": NK, "radio_A": RADIO,
           "residuo_regla_suma_e": info["sum_rule_residual_e"],
           "residuo_columna_z_e": [float(x) for x in z[:, :, 2].sum(axis=0)],
           "error_incrustacion_xy": err,
           "ir_total_xy_km_mol": float(ir_xy.sum()), "ir_total_z_km_mol": float(ir_z.sum()),
           "picos_xy": I.E.picos(f, ir_xy, 10)[2], "picos_z": I.E.picos(f, ir_z, 10)[2],
           "picos_isotropo": I.E.picos(f, ir_xyz, 10)[2]}
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savetxt(SALIDA / f"{nombre}_lineas.csv",
               np.column_stack([f, ir_xy, ir_z, ir_xyz]), delimiter=",",
               header="cm1,ir_xy_km_mol,ir_z_km_mol,ir_total_km_mol", comments="")
    (SALIDA / f"{nombre}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("picos")}, indent=1))
