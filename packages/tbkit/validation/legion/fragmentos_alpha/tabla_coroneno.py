"""Tabla del coroneno: α y dα/dQ de QE (corte y caja), GPAW (dzp, FD, FD fina) y tbkit.

Lee coroneno/qe/compare_qe.json (QE y GPAW) y compare.json (tbkit) y escribe TABLA_CORONENO.md.
Uso, desde validation/legion/fragmentos_alpha:
    python tabla_coroneno.py
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

# --- Entradas --------------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent
QE = json.loads((AQUI / "coroneno/qe/compare_qe.json").read_text())
TB = json.loads((AQUI / "compare.json").read_text())["coroneno"]
MODOS = {"mode_0079": "G", "mode_0025": "respiración"}


# --- Una fila por cálculo: α(+s) xx/zz y dα/dQ xx/yy/zz, y el cociente frente a FD ------------
def filas(mode):
    fd = QE["gpaw"][mode]["fd"]
    out = []
    fuentes = [("GPAW FD h 0.18", fd), ("GPAW FD h 0.15", QE["gpaw"][mode]["fd15"]),
               ("GPAW LCAO dzp", QE["gpaw"][mode]["dzp"])]
    for var, nombre in (("e60", "QE 60 Ry"), ("e80", "QE 80 Ry"), ("caja+8", "QE 60 Ry, caja +8 Å")):
        if mode in QE["variantes"][var]:
            fuentes.append((nombre, QE["variantes"][var][mode]))
    tb = TB["modos"][mode]
    fuentes.append(("tbkit (α de equilibrio)",
                    {"alpha_p": TB["alpha_equilibrio_tbkit"], "dalpha_dQ": tb["tbkit"]}))
    for nombre, d in fuentes:
        a, da = d["alpha_p"], d["dalpha_dQ"]
        r = (da["xx"] + da["yy"]) / (fd["dalpha_dQ"]["xx"] + fd["dalpha_dQ"]["yy"])
        out.append(f"| {nombre} | {a['xx']:.1f} | {a['zz']:.1f} | {da['xx']:.2f} | {da['yy']:.2f} | "
                   f"{da['zz']:.2f} | {r:.2f} |")
    return out


# --- Programa ------------------------------------------------------------------------------
if __name__ == "__main__":
    md = ["# Coroneno: α (Å³) y dα/dQ (Å²/amu^½) por código y base", "",
          "Generado por `tabla_coroneno.py`; no editar a mano. Campo 0.005 V/Å. α de GPAW y QE en "
          "+s (tbkit: equilibrio). Última columna: (xx + yy) de dα/dQ frente a GPAW FD h 0.18.", ""]
    for mode, etiqueta in MODOS.items():
        md += [f"## {etiqueta} ({mode})", "",
               "| cálculo | α xx | α zz | dα/dQ xx | dα/dQ yy | dα/dQ zz | plano / FD |",
               "|---|---|---|---|---|---|---|"] + filas(mode) + [""]
    md += ["Solo hay dos tamaños de caja en QE: no se extrapola en 1/L. La caja +8 Å mueve α un 4 % "
           "y dα/dQ(G) un 6-10 %, hacia FD."]
    (AQUI / "TABLA_CORONENO.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
