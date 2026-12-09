"""tbkit against GPAW for the helix: gap, band edges along Γ→Z, forces at tbkit's
geometry. Run after gpaw_helix.py; writes compare.json and compare.png."""
import json
from pathlib import Path

import numpy as np

# --- Datos: bandas y gap de tbkit, energía/gap/fuerzas de GPAW ---------------------------
tb = json.loads(Path("tb_electronic.json").read_text())
g = json.loads(Path("ground.json").read_text())
# --- Gap de los dos y fuerzas PBE en la geometría de tbkit --------------------------------
out = {"gap_tb_eV": tb["gap_eV"], "gap_gpaw_eV": g["gap_eV"],
       "fmax_gpaw_at_tb_geometry_eV_A": g["fmax_eV_A"],
       "frms_gpaw_at_tb_geometry_eV_A": g["frms_eV_A"]}
# --- Si ya están las bandas de GPAW: gap en todo Γ→Z y figura de las dos bandas ---------
if Path("bands.json").exists():
    b = json.loads(Path("bands.json").read_text())
    out["gap_gpaw_path_eV"] = b["gap_eV"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 5))
    x = np.linspace(0, 1, 21)
    for e in np.array(b["bands_eV"]).T:
        ax.plot(x, e, color="#0b0b0b", lw=1.4)
    for e in np.array(tb["bands_eV"]).T:
        ax.plot(x, e, color="#2a78d6", lw=1.1)
    ax.set_ylim(-1.5, 1.5); ax.set_xticks([0, 1], ["Γ", "Z"])
    ax.set_ylabel("E − E_F (eV)"); ax.set_title("negro GPAW, azul tbkit", loc="left")
    fig.savefig("compare.png", dpi=150, bbox_inches="tight")
# --- Salida ------------------------------------------------------------------------------
Path("compare.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
