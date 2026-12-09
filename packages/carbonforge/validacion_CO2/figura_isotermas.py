"""Plot this folder's C168 isotherms against Jiang and Sandler's figures.

    python figura_isotermas.py        # writes isotermas_jiang.png

Lines with markers: the chained runs (``isotermas_cadena.json``); crosses: the same
points from an empty box (``isotermas_jiang.json``); open symbols: the paper, read off
its Figs. 4 and 9 by eye.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from isotermas_jiang import PAPER  # noqa: E402

HERE = Path(__file__).resolve().parent
COLOURS = {"ab_initio": "C3", "steele": "C0"}


# Filas de un JSON de resultados (vacío si aún no existe).
def rows(name: str) -> list[dict]:
    path = HERE / name
    return json.loads(path.read_text()) if path.exists() else []


# Una curva (presión, carga o selectividad) de un caso y potencial.
def series(data, case, potential, index=0):
    pts = sorted((r["kpa"], r) for r in data if r["case"] == case
                 and r["potential"] == potential)
    return [p for p, _ in pts], [r["mmol_g"][index] if index is not None
                                 else r["selectivity"] for _, r in pts]


def main() -> None:
    chain, empty = rows("isotermas_cadena.json"), rows("isotermas_jiang.json")
    # Paneles 1 y 2: N2 y CO2 puros; en cada uno cadena, caja vacía y artículo.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    for ax, case, title in ((axes[0], "N2", "N₂ puro, 300 K"),
                            (axes[1], "CO2", "CO₂ puro, 300 K")):
        for pot, colour in COLOURS.items():
            x, y = series(chain, case, pot)
            ax.plot(x, y, "o-", color=colour, label=f"aquí, {pot.replace('_', ' ')}")
            x, y = series(empty, case, pot)
            ax.plot(x, y, "x", color=colour, ms=7)
            ref = PAPER[case, pot]
            ax.plot(list(ref), list(ref.values()), "s", mfc="none", color=colour,
                    label=f"Jiang y Sandler, {pot.replace('_', ' ')}")
        ax.set_xscale("log")
        ax.set_xlabel("P (kPa)")
        ax.set_ylabel("⟨N⟩ (mmol/g)")
        ax.set_title(title)
    # Panel 3: selectividad de la mezcla 21:79.
    ax = axes[2]
    for pot, colour in COLOURS.items():
        x, y = series(chain, "mezcla", pot, index=None)
        ax.plot(x, y, "o-", color=colour, label=f"aquí, {pot.replace('_', ' ')}")
        ref = PAPER["mezcla", pot]
        ax.plot(list(ref), [v[2] for v in ref.values()], "s", mfc="none", color=colour,
                label=f"Jiang y Sandler, {pot.replace('_', ' ')}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("P total (kPa)")
    ax.set_ylabel("S CO₂/N₂")
    ax.set_title("Mezcla CO₂:N₂ = 21:79")
    for a in axes:
        a.legend(fontsize=7)
    fig.text(0.5, 0.005, "×: mismos puntos desde la caja vacía · cuadros: leídos de las "
             "figuras del artículo (±0.3 mmol/g, ±10 % en S)", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "isotermas_jiang.png")


if __name__ == "__main__":
    main()
