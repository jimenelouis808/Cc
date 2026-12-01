"""Table and figure of the flue-gas GCMC (``gcmc_humos.json``).

    python analizar_humos.py

Writes ``tabla_humos.md`` and ``gcmc_humos.png`` beside this script. For each structure:
CO2 and N2 loadings at 0.1-1 bar total (CO2:N2 = 15:85, 298 K), the mixture selectivity
S = (x_CO2/x_N2)/(y_CO2/y_N2) against the Henry S0 of ``henry_catalogo.jsonl``, and the
vacuum-swing working capacity of the mixture, N_CO2(1 bar) - N_CO2(0.1 bar) (adsorption
at 1 bar, desorption at 0.1 bar; Bae and Snurr, Angew. Chem. Int. Ed. 50, 11586, 2011).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
#: Short labels for the figure and table.
SHORT = {
    "goldberg-diamond_m1n1": "C168 (catálogo)",
    "c168_vanderbilt_tersoff": "C168 (Vanderbilt-Tersoff)",
    "knee-schwarzite-diamond_k18_r5": "rodilla D k18",
    "goldberg-primitive_m2n0": "Goldberg P GC(2,0)",
    "super-bcc_m2n0_f3_r1_w1": "súper-bcc",
    "knee-schwarzite-lonsdaleite_k18_r5": "rodilla lonsdaleíta k18",
    "goldberg-diamond_m2n0": "Goldberg D GC(2,0)",
}


def load() -> tuple[dict[str, dict[float, dict]], dict[str, float]]:
    """Return {structure: {bar: row}} and {structure: Steele S0 at 298 K}."""
    runs: dict[str, dict[float, dict]] = {}
    for r in json.loads((HERE / "gcmc_humos.json").read_text()):
        runs.setdefault(r["estructura"], {})[r["bar"]] = r
    henry = {}
    for line in (HERE / "henry_catalogo.jsonl").read_text().splitlines():
        r = json.loads(line)
        henry[r["estructura"]] = r["S0_steele"]
    return runs, henry


def main() -> None:
    runs, henry = load()
    order = sorted(runs, key=lambda s: -(runs[s][1.0]["mmol_g"][0] - runs[s][0.1]["mmol_g"][0]))
    head = ("| estructura | S0 Henry | S 0.1 bar | S 1 bar | CO₂ 0.1 bar | CO₂ 1 bar | "
            "N₂ 1 bar | **ΔN CO₂ (1→0.1 bar)** | CO₂ por celda de simulación a 0.1 bar |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for s in order:
        lo, hi = runs[s][0.1], runs[s][1.0]
        wc = hi["mmol_g"][0] - lo["mmol_g"][0]
        wc_err = (hi["mmol_g_error"][0] ** 2 + lo["mmol_g_error"][0] ** 2) ** 0.5
        s0 = f"{henry[s]:.1f}" if s in henry else "—"
        lines.append(
            f"| {SHORT.get(s, s)} | {s0} | {lo['selectividad']:.1f} ± "
            f"{lo['selectividad_error']:.1f} | {hi['selectividad']:.1f} ± "
            f"{hi['selectividad_error']:.1f} | {lo['mmol_g'][0]:.2f} | {hi['mmol_g'][0]:.2f} | "
            f"{hi['mmol_g'][1]:.2f} | **{wc:.2f} ± {wc_err:.2f}** | {lo['moleculas'][0]:.1f} |")
    (HERE / "tabla_humos.md").write_text(
        "Cargas en mmol/g, CO₂:N₂ = 15:85, 298 K, potencial de Steele.\n\n"
        + head + "\n".join(lines) + "\n")

    colours = plt.get_cmap("tab10")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, s in enumerate(order):
        bars = sorted(runs[s])
        col = colours(i)
        style = "--" if s == "c168_vanderbilt_tersoff" else "-"
        co2 = [runs[s][p]["mmol_g"][0] for p in bars]
        co2e = [runs[s][p]["mmol_g_error"][0] for p in bars]
        sel = [runs[s][p]["selectividad"] for p in bars]
        sele = [runs[s][p]["selectividad_error"] for p in bars]
        a.errorbar(bars, co2, co2e, ls=style, marker="o", ms=4, color=col, capsize=2,
                   label=SHORT.get(s, s))
        b.errorbar(bars, sel, sele, ls=style, marker="o", ms=4, color=col, capsize=2)
        if s in henry:
            b.plot([0.07], [henry[s]], marker="<", color=col, ms=7, clip_on=False)
            wc = runs[s][1.0]["mmol_g"][0] - runs[s][0.1]["mmol_g"][0]
            c.scatter(henry[s], wc, color=col, s=40)
            c.annotate(SHORT.get(s, s), (henry[s], wc), fontsize=7,
                       xytext=(4, 3), textcoords="offset points")
    a.set(xlabel="P total (bar)", ylabel="CO₂ adsorbido (mmol/g)",
          title="CO₂ en la mezcla 15:85, 298 K")
    b.set(xlabel="P total (bar)", ylabel="S = (x_CO₂/x_N₂)/(y_CO₂/y_N₂)",
          title="Selectividad de mezcla (◄ = S0 de Henry)", xlim=(0.05, 1.05))
    c.set(xlabel="S0 de Henry (Steele)", ylabel="ΔN CO₂ 1→0.1 bar (mmol/g)",
          title="Capacidad de trabajo frente a S0")
    a.legend(fontsize=7)
    for ax in (a, b, c):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "gcmc_humos.png", dpi=150)


if __name__ == "__main__":
    main()
