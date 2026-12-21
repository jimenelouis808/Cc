"""IR de la hélice con otro ensanchamiento kT, frente al de 0.05 eV (bordes abiertos).

En L5, kT decidió la amina 1388 (∂α/∂Q −32 con 0.05 eV, −2.1 con 0.01 eV; GPAW −1.0, con
0.01). Las cargas de Born del estudio también usan kT 0.05 eV: aquí se repiten con el kT pedido
y se comparan las intensidades modo a modo (mismos modos).

Uso, desde packages/tbkit:
    python validation/helix480/scripts/ir_kt.py NOMBRE KT
Escribe validation/helix480/ir_hilo/NOMBRE_ktKT.json; las cargas, en out/ (born_hilo_ktKT.npy).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import ir_hilo as I  # noqa: E402

from tbkit.infrared import born_by_field, mode_intensities  # noqa: E402
from tbkit.params import load_parameters  # noqa: E402

# --- Programa: cargas con el kT pedido y comparación con las de 0.05 eV ----------------------
if __name__ == "__main__":
    nombre, kT = sys.argv[1], float(sys.argv[2])
    vib, atoms, _, carpeta = I.caso(nombre)
    path = carpeta / f"born_hilo_kt{kT:g}.npy"
    if path.exists():
        z = np.load(path)
    else:
        z = born_by_field(atoms, load_parameters(I.E.hs.MODEL), kmesh=I.E.hs.KZ, kT=kT,
                          field=I.E.hs.FIELD, folder=carpeta / f"born_field_kt{kT:g}")
        np.save(path, z)
    z_ref = I.born_hilo(nombre, atoms, carpeta)
    keep = np.flatnonzero(vib.frequencies > I.E.IR_MIN_CM1)
    ir, _ = mode_intensities(z, vib.modes[keep])
    ir_ref, _ = mode_intensities(z_ref, vib.modes[keep])
    out = {"nombre": nombre, "kT_eV": kT, "kT_ref_eV": I.E.hs.KT,
           "ir_total": float(ir.sum()), "ir_total_ref": float(ir_ref.sum()),
           "pearson": float(np.corrcoef(ir, ir_ref)[0, 1]),
           "picos": I.E.picos(vib.frequencies[keep], ir, 10)[2],
           "picos_ref": I.E.picos(vib.frequencies[keep], ir_ref, 10)[2]}
    (I.SALIDA / f"{nombre}_kt{kT:g}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("picos")}, indent=1))
