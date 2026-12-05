"""Table and figure of the flue-gas GCMC (``gcmc_humos.json``).

    python analizar_humos.py

Writes ``tabla_humos.md`` and ``gcmc_humos.png`` beside this script. Rows of the same
structure and pressure from different seeds are independent replicas: the value quoted is
their mean and the error the standard error of the replicas (with one replica, its block
error). Per structure, CO2:N2 = 15:85, 298 K:

* loadings and the mixture selectivity S = (x_CO2/x_N2)/(y_CO2/y_N2), against the Henry S0
  of ``henry_catalogo.jsonl``;
* the vacuum-swing metrics of Bae and Snurr (Angew. Chem. Int. Ed. 50, 11586, 2011), with
  adsorption at 1 bar and desorption at 0.1 bar of the same gas: working capacity
  dN = N(1 bar) - N(0.1 bar), regenerability R = dN_CO2 / N_CO2(1 bar), and the sorbent
  selection parameter S_sp = (S_ads^2 / S_des) (dN_CO2 / dN_N2);
* the volumetric working capacity, dN times the framework density;
* the isosteric heat of CO2 at each loading (fluctuations; only in rows that carry it).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SHORT = {
    "goldberg-diamond_m1n1": "C168 (catálogo)",
    "c168_vanderbilt_tersoff": "C168 (Vanderbilt-Tersoff)",
    "knee-schwarzite-diamond_k18_r5": "rodilla D k18",
    "goldberg-primitive_m2n0": "Goldberg P GC(2,0)",
    "super-bcc_m2n0_f3_r1_w1": "súper-bcc",
    "knee-schwarzite-lonsdaleite_k18_r5": "rodilla lonsdaleíta k18",
    "goldberg-diamond_m2n0": "Goldberg D GC(2,0)",
}
#: Density of Vanderbilt and Tersoff's C168 (validacion_CO2/README.md), g/cm3.
RHO_VT = 1.294
Y = np.array([0.15, 0.85])


# Media de las réplicas y su error estándar (con una sola réplica, su error por bloques).
def mean_err(values, errors) -> tuple[float, float, int]:
    """Mean of replicas and its standard error; one replica keeps its own error."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), float(errors[0]), 1
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), len(v)


def load():
    """{structure: {bar: [rows]}} and {structure: (S0, density)}."""
    runs: dict[str, dict[float, list]] = defaultdict(lambda: defaultdict(list))
    for r in json.loads((HERE / "gcmc_humos.json").read_text()):
        runs[r["estructura"]][r["bar"]].append(r)
    henry = {}
    for line in (HERE / "henry_catalogo.jsonl").read_text().splitlines():
        r = json.loads(line)
        henry[r["estructura"]] = (r["S0_steele"], r["densidad_g_cm3"])
    henry.setdefault("c168_vanderbilt_tersoff", (float("nan"), RHO_VT))
    return runs, henry


# Promedios de réplicas en un punto (estructura, presión): cargas, S y q_st.
def point(rows: list[dict]) -> dict:
    """Replica-averaged quantities of one state point."""
    out = {}
    for k in (0, 1):
        out[f"N{k}"] = mean_err([r["mmol_g"][k] for r in rows],
                                [r["mmol_g_error"][k] for r in rows])
    out["S"] = mean_err([r["selectividad"] for r in rows],
                        [r["selectividad_error"] for r in rows])
    with_q = [r for r in rows if "q_st_kJ_mol" in r]
    out["q"] = mean_err([r["q_st_kJ_mol"][0] for r in with_q],
                        [r["q_st_error"][0] for r in with_q])
    out["mol"] = float(np.mean([r["moleculas"][0] for r in rows]))
    return out


def main() -> None:
    runs, henry = load()
    data = {s: {b: point(rows) for b, rows in by_bar.items()} for s, by_bar in runs.items()
            if 0.1 in by_bar and 1.0 in by_bar}
    # --- Métricas de ciclo de vacío (adsorción a 1 bar, desorción a 0.1 bar): capacidad de
    # trabajo ΔN, regenerabilidad R, parámetro de selección S_sp y ΔN por volumen -----------
    metrics = {}
    for s, d in data.items():
        lo, hi = d[0.1], d[1.0]
        dn = [hi[f"N{k}"][0] - lo[f"N{k}"][0] for k in (0, 1)]
        dn_err = float(np.hypot(hi["N0"][1], lo["N0"][1]))
        s_ads = hi["S"][0]
        s_des = lo["S"][0]
        metrics[s] = {
            "dN": dn[0], "dN_err": dn_err, "R": dn[0] / hi["N0"][0],
            "Ssp": s_ads ** 2 / s_des * dn[0] / dn[1],
            "dN_vol": dn[0] * henry[s][1], "n": hi["S"][2]}
    order = sorted(data, key=lambda s: -metrics[s]["dN"])

    # --- Tabla en Markdown, ordenada por capacidad de trabajo -----------------------------
    lines = ["Cargas en mmol/g, CO₂:N₂ = 15:85, 298 K, potencial de Steele. n es el número de "
             "réplicas independientes; el ± es el error estándar entre ellas (con n = 1, el "
             "error por bloques, que subestima).", "",
             "| estructura | n | S0 Henry | S 0.1 bar | S 1 bar | CO₂ 1 bar | "
             "**ΔN CO₂** | ΔN (mmol/cm³) | R | S_sp | q_st CO₂ 0.1 → 1 bar (kJ/mol) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in order:
        d, m = data[s], metrics[s]
        lo, hi = d[0.1], d[1.0]
        s0 = henry[s][0]
        q = (f"{lo['q'][0]:.1f} ± {lo['q'][1]:.1f} → {hi['q'][0]:.1f} ± {hi['q'][1]:.1f}"
             if lo["q"][2] else "—")
        lines.append(
            f"| {SHORT.get(s, s)} | {m['n']} | {'—' if np.isnan(s0) else f'{s0:.1f}'} | "
            f"{lo['S'][0]:.1f} ± {lo['S'][1]:.1f} | {hi['S'][0]:.1f} ± {hi['S'][1]:.1f} | "
            f"{hi['N0'][0]:.2f} | **{m['dN']:.2f} ± {m['dN_err']:.2f}** | "
            f"{m['dN_vol']:.2f} | {100 * m['R']:.0f} % | {m['Ssp']:.0f} | {q} |")
    (HERE / "tabla_humos.md").write_text("\n".join(lines) + "\n")

    # --- Figura de 4 paneles: carga, selectividad, ΔN frente a S0, y q_st con la presión --
    colours = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    (a, b), (c, e) = axes
    for i, s in enumerate(order):
        bars = sorted(data[s])
        col = colours(i)
        ls = "--" if s == "c168_vanderbilt_tersoff" else "-"
        lab = SHORT.get(s, s)
        for ax, key in ((a, "N0"), (b, "S"), (e, "q")):
            pts = [(p, data[s][p][key]) for p in bars if data[s][p][key][2]]
            if pts:
                ax.errorbar([p for p, _ in pts], [v[0] for _, v in pts],
                            [v[1] for _, v in pts], ls=ls, marker="o", ms=4,
                            color=col, capsize=2, label=lab)
        if not np.isnan(henry[s][0]):
            b.plot([0.07], [henry[s][0]], marker="<", color=col, ms=7, clip_on=False)
            c.errorbar(henry[s][0], metrics[s]["dN"], metrics[s]["dN_err"], marker="o",
                       color=col, capsize=2)
            c.annotate(lab, (henry[s][0], metrics[s]["dN"]), fontsize=7,
                       xytext=(4, 3), textcoords="offset points")
    a.set(xlabel="P total (bar)", ylabel="CO₂ adsorbido (mmol/g)",
          title="CO₂ en la mezcla 15:85, 298 K")
    b.set(xlabel="P total (bar)", ylabel="S = (x_CO₂/x_N₂)/(y_CO₂/y_N₂)",
          title="Selectividad de mezcla (◄ = S0 de Henry)", xlim=(0.05, 1.05))
    c.set(xlabel="S0 de Henry (Steele)", ylabel="ΔN CO₂ 1→0.1 bar (mmol/g)",
          title="Capacidad de trabajo frente a S0")
    e.set(xlabel="P total (bar)", ylabel="q_st CO₂ (kJ/mol)",
          title="Calor isostérico del CO₂ con carga (fluctuaciones)")
    a.legend(fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "gcmc_humos.png", dpi=150)


if __name__ == "__main__":
    main()
