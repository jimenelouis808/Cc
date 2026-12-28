"""Predicción de tbkit para la Ronda 4 de L5, fijada con el hash de cada geometría.

Lee validation/helix480/l5_hilo/kt/DOPANTE_MODO_kt0.01.json (l5_kt_tbkit.py: bordes abiertos,
cargas, kT 0.01 eV como GPAW) de los modos de la Ronda 4 (CRITERIOS_F3.md: piridínico 1219 y 1376; el 0992 quedó fuera, A estática 3.7 < 0.05 · 166) y escribe
validation/legion/helix480_raman/prediccion_ronda4.json con dα/dQ (xx, yy, xy), el modelo y sus
ajustes, y el SHA-256 de mode_KKKK_p/m.extxyz. Se commitea antes de que la Legión calcule:
cola_ronda4.sh comprueba los hashes antes de lanzar GPAW.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/prediccion_ronda4.py
"""
# --- Módulos ---------------------------------------------------------------------------
import hashlib
import json
import subprocess
from pathlib import Path

# --- Ajustes: los modos de la Ronda 4 (diseño en CRITERIOS_F3.md) ---------------------------
L5 = Path("validation/legion/helix480_raman")
KT = Path("validation/helix480/l5_hilo/kt")
RONDA4 = (("piridinico_p037_038", 1219), ("piridinico_p037_038", 1376))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    out = {"modelo": "xu_chn", "metodo": "tbkit.dipoles.polarizability_wire, cargas, bordes "
           "abiertos (los dipolos cambian dα/dQ < 2 %)",
           "ajustes": {"kz": 2, "kT_eV": 0.01, "campo_V_A": 0.005},
           "codigo_tbkit_commit": commit, "criterios": "CRITERIOS_F3.md", "modos": {}}
    for dop, modo in RONDA4:
        r = json.loads((KT / f"{dop}_{modo:04d}_kt0.01.json").read_text())
        out["modos"][f"{dop}/mode_{modo:04d}"] = {
            "dopante": dop, "modo": modo,
            "dalpha_dQ": r["dalpha_dQ"], "alpha_p": r["p"],
            "sha256": {g: sha(L5 / dop / f"mode_{modo:04d}_{g}.extxyz") for g in "pm"}}
    (L5 / "prediccion_ronda4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
