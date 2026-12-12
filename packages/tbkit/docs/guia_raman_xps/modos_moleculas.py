"""Modos vibracionales de moléculas con su actividad Raman e intensidad IR, para la guía.

Los modos (frecuencias y vectores) son los de GPAW (PBE, LCAO dzp) guardados en las
referencias de tbkit: hessianas de las moléculas con O (gpaw_chno_hessians.json) y vectores
propios del IR de las moléculas C/H/N (gpaw_chn_ir.json). Sobre esos mismos modos, tbkit
(xu_chno, SCC) da la polarizabilidad estática (Raman) y el dipolo (IR): la ruta
``phonons=(frecuencias, L)`` de tbkit.raman y tbkit.infrared. Donde GPAW guardó su propia
intensidad IR, se añade al lado como control.

    cd packages/tbkit && python docs/guia_raman_xps/modos_moleculas.py

Escribe modos_moleculas.json junto a este archivo (unos segundos por molécula).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

TB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TB))
from tbkit.infrared import infrared  # noqa: E402
from tbkit.modes import Vibrations  # noqa: E402
from tbkit.params import load_parameters  # noqa: E402
from tbkit.raman import internal_modes, raman  # noqa: E402

# --- Entradas y salida ---------------------------------------------------------------------
REF = TB / "tbkit" / "parameters" / "references"
OUT = Path(__file__).with_name("modos_moleculas.json")
MODEL = "xu_chno"          # conjunto de tbkit que da α y μ (H, C, N de xu_chn; O ajustado)


# --- Modos de GPAW: de la hessiana guardada ---------------------------------------------
def from_hessians():
    data = json.loads((REF / "gpaw_chno_hessians.json").read_text())["molecules"]
    for name, m in data.items():
        atoms = Atoms(m["symbols"], positions=m["positions"])
        vib = Vibrations.from_hessian(atoms, np.array(m["hessian"]), source="GPAW")
        L = vib.eigenvectors / np.sqrt(vib.masses)[None, :, None]
        yield name, atoms, vib.frequencies, L, None


# --- Modos de GPAW: de los vectores propios del IR (e ortonormales, pesados con masas) ----
def from_ir():
    geo = {s["label"][:-3]: s for s in json.loads((REF / "gpaw_chn.json").read_text())
           ["structures"] if s["label"].endswith("/eq")}
    for e in json.loads((REF / "gpaw_chn_ir.json").read_text())["infrared"]:
        s = geo[e["group"]]
        assert s["symbols"] == e["symbols"], e["group"]
        atoms = Atoms(s["symbols"], positions=s["positions"])
        vec = np.array(e["eigenvectors"])
        L = vec / np.sqrt(atoms.get_masses())[None, :, None]
        yield e["group"], atoms, np.array(e["frequencies_cm1"]), L, e["intensities_km_mol"]


# --- ¿Tiene centro de inversión? (para la regla de exclusión mutua) ----------------------
def centrosymmetric(atoms, tol=0.05):
    p = atoms.positions - atoms.get_center_of_mass()
    sym = atoms.get_chemical_symbols()
    for i, q in enumerate(p):
        d = np.linalg.norm(p + q, axis=1)
        j = int(np.argmin(d))
        if d[j] > tol or sym[j] != sym[i]:
            return False
    return True


# --- Raman e IR de tbkit sobre los modos de GPAW, molécula a molécula --------------------
def main():
    model = load_parameters(MODEL)
    out = {"model": MODEL, "modes_from": "GPAW PBE LCAO dzp", "molecules": {}}
    for source in (from_ir(), from_hessians()):
        for name, atoms, freq, L, gpaw_ir in source:
            atoms.center(vacuum=6.0)
            ram = raman(atoms, model, phonons=(freq, L))
            ir = infrared(atoms, model, phonons=(freq, L))
            # Índices de los modos internos, con el mismo criterio que raman e infrared.
            internal = internal_modes(atoms, np.asarray(freq), [])
            assert np.allclose(np.asarray(freq)[internal], ram.frequencies)
            p = atoms.positions - atoms.get_center_of_mass()
            modes = []
            for k, idx in enumerate(internal):
                modes.append({
                    "f": round(float(freq[idx]), 1),
                    "L": np.round(L[idx], 3).tolist(),
                    "S": round(float(ram.activities[k]), 4),
                    "rho": round(float(ram.depolarization[k]), 3),
                    "ir": round(float(ir.intensities[k]), 3),
                    "ir_gpaw": None if gpaw_ir is None else round(float(gpaw_ir[idx]), 3),
                })
            out["molecules"][name] = {
                "sym": atoms.get_chemical_symbols(),
                "pos": np.round(p, 3).tolist(),
                "inversion": centrosymmetric(atoms),
                "modes": modes,
                "warnings": ram.warnings + ir.warnings,
            }
            print(f"{name:10s} {len(modes):3d} modos  centro: {centrosymmetric(atoms)}",
                  flush=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
