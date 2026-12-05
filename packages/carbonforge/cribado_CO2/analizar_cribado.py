"""Table and figure of the Henry screening (``henry_catalogo.jsonl``).

    python analizar_cribado.py

Writes ``tabla_cribado.md`` (every structure, sorted by the Steele Henry selectivity) and
``cribado_henry.png`` (S0 against the pore-limiting diameter, and K_H(CO2) against
q_st(CO2)) beside this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
#: CO2 kinetic diameter (A); a pore-limiting diameter below it is flagged.
CO2_KINETIC = 3.3


# Familia de cada estructura por el prefijo de su nombre (para los colores).
def family(name: str) -> str:
    for key in ("goldberg", "knee", "wythoff", "super"):
        if name.startswith(key):
            return key
    return "otro"


def main() -> None:
    # --- Tabla: todas las estructuras ordenadas por selectividad de Henry (Steele); ⚠ si el
    # poro limitante es más estrecho que el CO2 ---------------------------------------------
    rows = [json.loads(line) for line in
            (HERE / "henry_catalogo.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r: -r["S0_steele"])
    head = ("| # | estructura | ρ (g/cm³) | LCD / PLD (Å) | K_H CO₂ | q_st CO₂ | K_H N₂ | "
            "q_st N₂ | **S0 Steele** | S0 ab initio | bloqueado |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for i, r in enumerate(rows, 1):
        c, n = r["CO2"]["steele"], r["N2"]["steele"]
        flag = " ⚠" if r["PLD_A"] < CO2_KINETIC else ""
        blk = max(r["CO2"]["steele"]["bloqueado"], r["N2"]["steele"]["bloqueado"])
        lines.append(
            f"| {i} | {r['estructura']} | {r['densidad_g_cm3']:.3f} | "
            f"{r['LCD_A']:.1f} / {r['PLD_A']:.1f}{flag} | {c['K_H']:.3g} ± {c['K_H_err']:.1g} | "
            f"{c['q_st']:.1f} | {n['K_H']:.3g} | {n['q_st']:.1f} | **{r['S0_steele']:.1f}** | "
            f"{r['S0_ab_initio']:.0f} | {100 * blk:.0f} % |")
    (HERE / "tabla_cribado.md").write_text(head + "\n".join(lines) + "\n")

    # --- Figura: S0 frente al PLD, y K_H frente a q_st del CO2, por familia ---------------
    colours = {"goldberg": "#1b6ca8", "knee": "#c0392b", "wythoff": "#27ae60",
               "super": "#8e44ad", "otro": "#7f8c8d"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for fam, col in colours.items():
        sel = [r for r in rows if family(r["estructura"]) == fam]
        if not sel:
            continue
        a.scatter([r["PLD_A"] for r in sel], [r["S0_steele"] for r in sel], c=col,
                  label=fam, s=28)
        b.scatter([r["CO2"]["steele"]["q_st"] for r in sel],
                  [r["CO2"]["steele"]["K_H"] for r in sel], c=col, label=fam, s=28)
    a.axvline(CO2_KINETIC, color="0.5", ls=":", lw=1)
    a.set_xscale("log")
    a.set_xticks([3, 5, 10, 20, 40])
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("diámetro limitante de poro, PLD (Å)")
    a.set_ylabel("S0 = K_H(CO₂)/K_H(N₂), Steele")
    b.set_yscale("log")
    b.set_xlabel("q_st⁰ CO₂ (kJ/mol), Steele")
    b.set_ylabel("K_H CO₂ (mol kg⁻¹ kPa⁻¹)")
    a.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    T = rows[0]["T_K"]
    fig.suptitle(f"Cribado de Henry del catálogo, {T:g} K, potencial de Steele "
                 "(Jiang y Sandler 2005)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "cribado_henry.png", dpi=150)
    print(head + "\n".join(lines))


if __name__ == "__main__":
    main()
