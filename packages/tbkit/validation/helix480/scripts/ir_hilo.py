"""IR de la hélice 480 con cargas de Born de hilo (bordes abiertos) frente a las de la caja 3D.

Las cargas de Born del estudio (helix_study.born, espectros.born) se calcularon con el SCC
periódico, cuyo γ de Ewald trata el vacío alrededor de la hélice como una supercelda: en un
campo transversal cada hélice siente los dipolos inducidos de sus vecinas (tinfoil). Aquí se
repiten con born_by_field(wire=True), que usa el γ con imágenes solo a lo largo del eje
(dipoles.wire_gamma), y se comparan las intensidades IR modo a modo con los mismos modos.

Escribe validation/helix480/ir_hilo/NOMBRE.json; las cargas se guardan en out/ (reanudable:
cada fuerza ±E y cada born_hilo.npy se reutilizan).

Uso, desde packages/tbkit:
    python validation/helix480/scripts/ir_hilo.py [NOMBRE ...]   # por omisión, los cinco
"""
import json
import sys
from pathlib import Path

import numpy as np

# --- Rutas: los scripts del estudio (espectros, helix_study) dan geometrías y modos -----------
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import espectros as E  # noqa: E402

from tbkit.infrared import born_by_field, mode_intensities  # noqa: E402
from tbkit.params import load_parameters  # noqa: E402

SALIDA = Path("validation/helix480/ir_hilo")
NOMBRES = ("pristine", "grafitico_g024", "amina_a031_h037", "piridinico_p037_038",
           "pentagono_q029_034_030")
IMAGENES = 300       # imágenes a cada lado del eje en el γ del hilo (convergido: ver tests)


# --- Geometría, modos y cargas de la caja de cada estructura (las del estudio) ---------------
def caso(nombre):
    if nombre == "pristine":
        vib = E.hs.vibrations("pristine")
        return vib, E.hs.relaxed("pristine"), E.hs.born("pristine"), E.hs.folder("pristine")
    vib = E.vibraciones(nombre)
    return vib, vib.atoms, E.born(nombre), E.carpeta(nombre)


# --- Cargas de Born de hilo: mismo campo, k y kT que las de la caja ---------------------------
def born_hilo(nombre, atoms, carpeta):
    path = carpeta / "born_hilo.npy"
    if path.exists():
        return np.load(path)
    z = born_by_field(atoms, load_parameters(E.hs.MODEL), kmesh=E.hs.KZ, kT=E.hs.KT,
                      field=E.hs.FIELD, folder=carpeta / "born_field", wire=True,
                      images=IMAGENES)
    np.save(path, z)
    return z


def _rango(x):
    return np.argsort(np.argsort(x))


# --- Comparación modo a modo: intensidades, picos y totales ----------------------------------
def comparar(nombre):
    vib, atoms, z_caja, carpeta = caso(nombre)
    z_hilo = born_hilo(nombre, atoms, carpeta)
    f = vib.frequencies
    keep = np.flatnonzero(f > E.IR_MIN_CM1)
    ir_caja, _ = mode_intensities(z_caja, vib.modes[keep])
    ir_hilo, info = mode_intensities(z_hilo, vib.modes[keep])
    fuertes = np.argsort(ir_caja)[::-1][:15]
    out = {
        "nombre": nombre,
        "metodo": "born_by_field(wire=True) frente a born_by_field (γ de Ewald, caja 3D)",
        "imagenes": IMAGENES,
        "ir_total_caja_km_mol": float(ir_caja.sum()),
        "ir_total_hilo_km_mol": float(ir_hilo.sum()),
        "cociente_total_hilo_caja": float(ir_hilo.sum() / ir_caja.sum()),
        "pearson": float(np.corrcoef(ir_caja, ir_hilo)[0, 1]),
        "spearman": float(np.corrcoef(_rango(ir_caja), _rango(ir_hilo))[0, 1]),
        "z_medio_abs_caja": float(np.nanmean(np.abs(z_caja[:, :, :2]))),
        "z_medio_abs_hilo": float(np.nanmean(np.abs(z_hilo[:, :, :2]))),
        "residuo_regla_suma_hilo_e": info["sum_rule_residual_e"],
        "picos_caja": E.picos(f[keep], ir_caja, 10)[2],
        "picos_hilo": E.picos(f[keep], ir_hilo, 10)[2],
        "modos_fuertes_caja": [
            {"modo": int(keep[i]), "cm1": round(float(f[keep[i]]), 1),
             "ir_caja": round(float(ir_caja[i]), 2), "ir_hilo": round(float(ir_hilo[i]), 2),
             "cociente": round(float(ir_hilo[i] / ir_caja[i]), 3)} for i in fuertes],
    }
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"{nombre}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(("picos", "modos"))},
                     indent=1), flush=True)
    return out


# --- Programa: cada estructura pedida, o las cinco ------------------------------------------
if __name__ == "__main__":
    for nombre in sys.argv[1:] or NOMBRES:
        comparar(nombre)
