"""Table and figure of the decorated walls: Henry, flue-gas GCMC and the DFT charge check.

    python analizar_pared.py

Reads ``henry_pared.json`` and ``gcmc_pared.json`` (``gcmc_pared.py``) and, from tbkit's
study, ``dft/*.json`` (``dft_cargas.py``) and ``dft/cargas_locales.json``
(``ajuste_local.py``). Writes ``tabla_pared.md`` and ``gcmc_pared.png``.

Per wall and charge set, CO2:N2 = 15:85 at 298 K: S0 and the CO2 isosteric heat at zero
loading, the mixture selectivity at 0.1 and 1 bar, the CO2 loading at 1 bar, the working
capacity dN = N(1 bar) - N(0.1 bar) and the isosteric heat at 0.1 bar. The DFT table
compares each charge set's electrostatic potential with PBE/def2-SVP on the shell points
within 4 A of the group: the RMS with the mean removed, since a neutral molecule feels
the field and not a constant.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
TB = HERE.parents[2] / "tbkit" / "estudios" / "pared_co2"
CHEM = ["limpia", "Npir", "OH", "COOH", "epoxi", "B"]
CHEM_LABEL = {"limpia": "limpia", "Npir": "N piridínico", "OH": "–OH", "COOH": "–COOH",
              "epoxi": "epóxido", "B": "B sustitucional"}
CHARGES = ["tabla", "tbkit", "dft"]
FRAMES = {"C168": "C168", "GoldbergP": "Goldberg P GC(2,0)"}


# Número con nd decimales, o «–» si falta.
def fmt(x, nd=1):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# --- Lectura de resultados: GCMC por (pared, cargas, presión) y Henry por (pared, cargas)
def gcmc_rows() -> dict:
    path = HERE / "gcmc_pared.json"
    out = {}
    for r in json.loads(path.read_text()) if path.exists() else []:
        out[(r["pared"], r["cargas"], r["bar"])] = r
    return out


def henry_rows() -> dict:
    path = HERE / "henry_pared.json"
    return {(r["pared"], r["cargas"]): r for r in json.loads(path.read_text())}


# Paredes presentes, ordenadas por marco, química y juego de cargas.
def walls(gcmc: dict, henry: dict) -> list[tuple[str, str, str]]:
    names = {(k[0], k[1]) for k in gcmc} | set(henry)
    def key(item):
        name, charges = item
        frame, chem = name.split("_")[:2]
        return (list(FRAMES).index(frame), CHEM.index(chem), CHARGES.index(charges))
    return sorted(names, key=key)


# --- Tabla principal: S0, q_st0, S a 0.1 y 1 bar, carga, ΔN y q_st ----------------------
def table(gcmc: dict, henry: dict) -> list[str]:
    lines = ["| pared | cargas | S0 | q_st0 | S 0.1 bar | S 1 bar | CO2 1 bar (mol/kg) "
             "| ΔN CO2 | q_st 0.1 bar |", "|---|---|---|---|---|---|---|---|---|"]
    for name, charges in walls(gcmc, henry):
        h = henry.get((name, charges))
        lo, hi = gcmc.get((name, charges, 0.1)), gcmc.get((name, charges, 1.0))
        s0 = h["S0"] if h else None
        q0 = h["CO2"]["q_st_kJ_mol"] if h else None
        s_lo = f"{lo['selectividad']:.1f} ± {lo['selectividad_error']:.1f}" if lo else "–"
        s_hi = f"{hi['selectividad']:.1f} ± {hi['selectividad_error']:.1f}" if hi else "–"
        n_hi = hi["mmol_g"][0] if hi else None
        dn = hi["mmol_g"][0] - lo["mmol_g"][0] if hi and lo else None
        q_lo = lo["q_st_kJ_mol"][0] if lo else None
        lines.append(f"| {name} | {charges} | {fmt(s0)} | {fmt(q0)} | {s_lo} | {s_hi} | "
                     f"{fmt(n_hi, 2)} | {fmt(dn, 2)} | {fmt(q_lo)} |")
    return lines


# --- Tabla del potencial: error RMS de cada juego de cargas frente a DFT ----------------
def dft_table() -> list[str]:
    path = TB / "dft" / "cargas_locales.json"
    local = json.loads(path.read_text()) if path.exists() else {}
    cols = ["tabla", "tbkit", "iao", "local", "esp", "ceros"]
    lines = ["| fragmento | tabla | tbkit | IAO | tbkit + ajuste local | ESP del fragmento "
             "| sin cargas |", "|---|---|---|---|---|---|---|"]
    for name, r in sorted(local.items()):
        rms = r["rms_centrado_kJ_mol_e"]
        lines.append(f"| {name} | " + " | ".join(fmt(rms.get(c)) for c in cols) + " |")
    return lines


# --- Figura: selectividad a 1 bar por química y juego de cargas, un panel por pared -------
def figure(gcmc: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = 0.27
    colours = {"tabla": "#c0504d", "tbkit": "#4f81bd", "dft": "#2e7d32"}
    for ax, frame in zip(axes, FRAMES):
        x = np.arange(len(CHEM))
        for k, charges in enumerate(CHARGES):
            ys, es = [], []
            for chem in CHEM:
                rows = [r for (n, c, b), r in gcmc.items()
                        if n.startswith(frame + "_") and n.split("_")[1] == chem
                        and b == 1.0 and (c == charges or (chem == "limpia" and c == "tabla"))]
                ys.append(rows[0]["selectividad"] if rows else np.nan)
                es.append(rows[0]["selectividad_error"] if rows else 0.0)
            ax.bar(x + (k - 1) * width, ys, width, yerr=es, color=colours[charges],
                   label=charges, capsize=2)
        ax.set_xticks(x, [CHEM_LABEL[c] for c in CHEM], rotation=25, ha="right")
        ax.set_title(FRAMES[frame])
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("S(CO2/N2), 15:85, 1 bar, 298 K")
    axes[0].legend(title="cargas")
    fig.tight_layout()
    fig.savefig(HERE / "gcmc_pared.png", dpi=150)


def main() -> None:
    gcmc, henry = gcmc_rows(), henry_rows()
    text = ["# Paredes decoradas: Henry y GCMC de humos (15:85, 298 K)", "",
            "Generado por `analizar_pared.py`. S0 y q_st0 a carga cero (Widom); S, carga y "
            "q_st del GCMC de mezcla; ΔN = N(1 bar) − N(0.1 bar). La pared limpia solo lleva "
            "la fila `tabla` (carbono sin cargas).", "", *table(gcmc, henry), "",
            "## Potencial electrostático frente a DFT (PBE/def2-SVP)", "",
            "RMS (kJ/mol/e) del potencial de cada juego de cargas frente al DFT en los puntos "
            "a menos de 4 Å del grupo, quitada la media.", "", *dft_table(), ""]
    (HERE / "tabla_pared.md").write_text("\n".join(text))
    figure(gcmc)
    print("\n".join(text))


if __name__ == "__main__":
    main()
