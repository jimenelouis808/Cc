"""Tabla y figura de la capacitancia cuántica a partir de resultados/*.json (de cq.py).

    python tabla_cq.py          -> tabla_cq.md, cq.png

Columnas: átomos, gap π, C_Q a −1, −0.5, +0.5 y +1 V (µF/cm², por cara de átomo de
grafeno), capacitancia integral Q/V a ±1 V en F/g, y C_Q a +1 V por tipo de anillo
(promedio por átomo del anillo) donde se proyectó. Si existe el cribado de Henry de
carbonforge (cribado_CO2/henry_catalogo.jsonl, leído como archivo), se añade el diámetro
de la mayor cavidad (LCD) para cruzar C_Q con el tamaño de poro.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "resultados"
HENRY = HERE.parents[3] / "packages" / "carbonforge" / "cribado_CO2" / "henry_catalogo.jsonl"
FINALISTS = {"goldberg-diamond_m1n1": "C168", "goldberg-primitive_m2n0": "Goldberg P GC(2,0)",
             "knee-schwarzite-diamond_k18_r5": "rodilla D k18",
             "goldberg-diamond_m2n0": "Goldberg D GC(2,0)"}


# --- Lectura de resultados y del LCD del cribado de Henry (si existe) --------------------
def load() -> list[dict]:
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
    lcd = {}
    if HENRY.exists():
        for line in HENRY.read_text().splitlines():
            r = json.loads(line)
            lcd[r["estructura"]] = r["LCD_A"]
    for r in rows:
        r["LCD_A"] = lcd.get(r["estructura"])
    return rows


def at(r: dict, key: str, v: float) -> float:
    return r[key][r["V"].index(v)]


# --- Tabla en markdown ---------------------------------------------------------------------
def table(rows: list[dict]) -> str:
    head = ["| estructura | átomos | LCD (Å) | gap π (eV) | C_Q −1 V | C_Q −0.5 V | C_Q +0.5 V "
            "| C_Q +1 V | C_int ±1 V (F/g) | C_Q +1 V por anillo 5/6/7/8 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    lines = []
    for r in sorted(rows, key=lambda r: -(at(r, "Cint_F_g", 1.0) + at(r, "Cint_F_g", -1.0))):
        rings = r.get("anillos", {})
        by_ring = "/".join(f"{at(dict(rings[k], V=r['V']), 'CQ_uF_cm2', 1.0):.0f}"
                           if k in rings else "–" for k in
                           ("anillo_5", "anillo_6", "anillo_7", "anillo_8"))
        lcd = f"{r['LCD_A']:.1f}" if r.get("LCD_A") else "–"
        cint = (at(r, "Cint_F_g", 1.0) + at(r, "Cint_F_g", -1.0)) / 2
        lines.append(f"| {r['estructura']} | {r['atomos']} | {lcd} | {r['gap_eV']:.2f} | "
                     f"{at(r, 'CQ_uF_cm2', -1.0):.1f} | {at(r, 'CQ_uF_cm2', -0.5):.1f} | "
                     f"{at(r, 'CQ_uF_cm2', 0.5):.1f} | {at(r, 'CQ_uF_cm2', 1.0):.1f} | "
                     f"{cint:.0f} | {by_ring} |")
    text = ["# Capacitancia cuántica de los carbonos 3D (modelo π de tbkit)", "",
            "Generado por `tabla_cq.py`. C_Q en µF/cm² por cara (2.62 Å² por átomo); C_int = "
            "Q(V)/V, media de +1 y −1 V, en F/g; 300 K, σ = 0.05 eV, malla k de ~90 Å. "
            "Grafeno con el mismo modelo: 6.1 µF/cm² a 0.2 V y 15.5 a 0.5 V (fórmula 6.2 y "
            "15.4). Ordenadas por C_int.", "", *head, *lines, ""]
    return "\n".join(text)


# --- Figura: C_Q(V) de las finalistas y C_int frente al tamaño de poro ---------------------
def figure(rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    hvf = 3 * 2.7 * 1.42 / 2
    v = np.linspace(-1.5, 1.5, 301)
    ax1.plot(v, 2 * abs(v) / (np.pi * hvf ** 2) * 1.602e-19 * 1e22, "k--", lw=1,
             label="grafeno (fórmula)")
    for r in rows:
        if r["estructura"] in FINALISTS:
            ax1.plot(r["V"], r["CQ_uF_cm2"], lw=1.6, label=FINALISTS[r["estructura"]])
    ax1.set_xlabel("V (potencial químico desplazado, V)")
    ax1.set_ylabel("C_Q (µF/cm², por cara)")
    ax1.set_title("Capacitancia cuántica, modelo π, 300 K")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    xs = [r for r in rows if r.get("LCD_A")]
    cint = [(at(r, "Cint_F_g", 1.0) + at(r, "Cint_F_g", -1.0)) / 2 for r in xs]
    ax2.scatter([r["LCD_A"] for r in xs], cint, c=["C1" if r["gap_eV"] > 0.05 else "C0"
                                                   for r in xs], s=28)
    for r, c in zip(xs, cint, strict=True):
        if r["estructura"] in FINALISTS:
            ax2.annotate(FINALISTS[r["estructura"]], (r["LCD_A"], c), fontsize=8,
                         xytext=(4, 4), textcoords="offset points")
    ax2.set_xscale("log")
    # Marcas legibles en el eje logarítmico: valores enteros, sin marcas menores
    ax2.set_xticks([3, 5, 10, 20, 40, 70])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("LCD (Å)")
    ax2.set_ylabel("C_int a ±1 V (F/g)")
    ax2.set_title("Azul: sin gap π; naranja: con gap")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "cq.png", dpi=150)


def main() -> None:
    rows = load()
    (HERE / "tabla_cq.md").write_text(table(rows))
    figure(rows)
    print(table(rows))


if __name__ == "__main__":
    main()
