"""Predicción de tbkit para la Ronda 3 de L5, fijada con el hash de cada geometría.

Lee validation/helix480/l5_hilo/DOPANTE_MODO.json (l5_hilo_tbkit.py: bordes abiertos, variante
completa) de los tres modos de la Ronda 3 y escribe
validation/legion/helix480_raman/prediccion_ronda3.json con dα/dQ (xx, yy, xy), el modelo y sus
ajustes, y el SHA-256 de mode_KKKK_p/m.extxyz. Se commitea antes de que la Legión calcule:
cola_fase3.sh comprueba los hashes antes de lanzar GPAW.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/prediccion_ronda3.py
"""
# --- Módulos ---------------------------------------------------------------------------
import hashlib
import json
import subprocess
from pathlib import Path

# --- Ajustes: los modos de la Ronda 3 (run_all.sh) ------------------------------------------
L5 = Path("validation/legion/helix480_raman")
HILO = Path("validation/helix480/l5_hilo")
RONDA3 = (("amina_a031_h037", 1143), ("grafitico_g024", 976), ("pentagono_q029_034_030", 1325))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    out = {"modelo": "xu_chn", "metodo": "tbkit.dipoles.polarizability_wire, completo (cargas, "
           "dipolos intraatómicos y polarizabilidad extra apantallados; bordes abiertos)",
           "ajustes": {"kz": 2, "kT_eV": 0.05, "campo_V_A": 0.005},
           "codigo_tbkit_commit": commit, "criterios": "CRITERIOS_F3.md", "modos": {}}
    for dop, modo in RONDA3:
        r = json.loads((HILO / f"{dop}_{modo:04d}.json").read_text())
        out["modos"][f"{dop}/mode_{modo:04d}"] = {
            "dopante": dop, "modo": modo,
            "dalpha_dQ_completo": r["dalpha_dQ_completo"],
            "dalpha_dQ_cargas": r["dalpha_dQ_cargas"],
            "alpha_p_completo": r["p_completo"],
            "sha256": {g: sha(L5 / dop / f"mode_{modo:04d}_{g}.extxyz") for g in "pm"}}
    (L5 / "prediccion_ronda3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
