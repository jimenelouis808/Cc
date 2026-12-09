"""Raman and IR line lists of the rebuilt 204-atom coils, kept in validation/ with a summary.

``doped_raman`` (the record of the published numbers, not to be changed) leaves its line
lists in ``out/doped_raman/report.json``, which is not versioned. This recipe copies the
lines (frequencies, activity per laser, ring-breathing weight B, IR intensities) into
``validation/coil204_spectra_tb.json``, summarises them with the same quantities as
``validation/coil204_doped_raman.json`` and compares the two::

    python -m tbkit.recipes.coil_spectra persist

Summary definitions (they reproduce the stored summary of the first build to ~1 %):
spectra are Lorentzians of FWHM 10 cm⁻¹ weighted by (ν_L − ν)⁴/ν·[1 + n_B(300 K)] on a
900-3700 cm⁻¹ grid; G = 1500-1700 cm⁻¹ (centroid and share of the total); the D estimate
is the spectrum with each line weighted by its ring-breathing B, integrated over
1100-1450 cm⁻¹; D/G is that integral over the G one. First order at Γ only: no double
resonance, so the D estimate has no laser dispersion by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..settings import Param, add_arguments, apply

SOURCE = Path("out/doped_raman/report.json")
OUT = Path("validation/coil204_spectra_tb.json")
PREVIOUS = Path("validation/coil204_doped_raman.json")
NAMES = ("pristine", "N", "amine")
G_WINDOW = (1500.0, 1700.0)
D_WINDOW = (1100.0, 1450.0)
FWHM = 10.0
IR_BANDS = ((50, 900), (900, 1450), (1450, 1700), (1700, 2800), (2800, 3500))

PARAMS = [
    Param("G_WINDOW", "ventana de la banda G", "cm⁻¹", "la de la primera versión", "cálculo"),
    Param("D_WINDOW", "ventana de la estimación D (respiración de anillos)", "cm⁻¹",
          "la de la primera versión", "cálculo"),
    Param("FWHM", "ancho de las lorentzianas Raman", "cm⁻¹", "el de doped_raman.report",
          "cálculo"),
]


# Lorentziana normalizada.
def _g(x, digits=5):
    return [float(f"{v:.{digits}g}") for v in np.asarray(x, float)]


# --- Espectro Raman ensanchado a partir de la lista de líneas -----------------------------
def raman_curve(frequencies, activities, laser_ev, grid=None):
    from ..raman import RamanResult, spectrum

    grid = np.linspace(900, 3700, 2801) if grid is None else grid
    f = np.asarray(frequencies, float)
    r = RamanResult(f, np.asarray(activities, float), np.zeros_like(f), None, None, "", f)
    return spectrum(r, grid, fwhm=FWHM, laser_nm=1239.84193 / laser_ev)


# Resumen de las líneas Raman (posiciones e intensidades principales).
def summary(entry: dict, lasers, pristine_totals=None) -> dict:
    out = {}
    f = np.asarray(entry["raman_frequencies_cm1"])
    b = np.asarray(entry["breathing_B"])
    for laser in lasers:
        key = f"{float(laser):.2f}"
        act = np.asarray(entry[f"activities_{key}"])
        grid, s = raman_curve(f, act, float(laser))
        _, sb = raman_curve(f, act * b, float(laser))
        g = (grid >= G_WINDOW[0]) & (grid <= G_WINDOW[1])
        d = (grid >= D_WINDOW[0]) & (grid <= D_WINDOW[1])
        total = np.trapezoid(s, grid)
        gi = np.trapezoid(s[g], grid[g])
        di = np.trapezoid(sb[d], grid[d])
        row = {"G_centroid": round(float(np.trapezoid((s * grid)[g], grid[g]) / gi), 1),
               "G_share": round(float(gi / total), 4),
               "breathing_share": round(float(np.trapezoid(sb, grid) / total), 4),
               "D_window_breathing_share": round(float(di / total), 4),
               "D_centroid": round(float(np.trapezoid((sb * grid)[d], grid[d]) / di), 1),
               "D_over_G": round(float(di / gi), 4),
               "above_2800": round(float(np.trapezoid(s[grid > 2800], grid[grid > 2800])
                                         / total), 4)}
        if pristine_totals is not None:
            row["total_rel_pristine"] = round(float(total / pristine_totals[key]), 3)
        out[key] = (row, total)
    return out


# Resumen de las líneas IR.
def ir_summary(ir: dict) -> dict:
    f = np.asarray(ir["frequencies_cm1"])
    i = np.asarray(ir["intensities_km_mol"])
    keep = f > 50
    total = i[keep].sum()
    order = np.argsort(-i)[:8]
    return {"total_km_mol": round(float(total), 1),
            "sum_rule_residual_e": round(float(ir["sum_rule_residual_e"]), 5),
            "band_fractions": {f"{a}-{b}": round(float(i[(f >= a) & (f < b)].sum() / total), 3)
                               for a, b in IR_BANDS},
            "strongest_cm1_km_mol": [[round(float(f[j]), 1), round(float(i[j]), 1)]
                                     for j in order]}


# Guarda listas de líneas y resumen en validation/.
def persist(source: Path = SOURCE, out: Path = OUT) -> dict:
    report = json.loads(Path(source).read_text())
    lasers = report["lasers_eV"]
    previous = json.loads(PREVIOUS.read_text()) if PREVIOUS.exists() else None
    data = {"source": "tbkit.recipes.doped_raman (relax, hessian, check, raman, born, report) "
                      "on the rebuilt coils; lines copied by tbkit.recipes.coil_spectra",
            "lasers_eV": lasers, "min_cm1": report["min_cm1"],
            "definitions": {"G_window_cm1": list(G_WINDOW), "D_window_cm1": list(D_WINDOW),
                            "fwhm_cm1": FWHM,
                            "D_estimate": "lines weighted by ring-breathing B (sites."
                                          "ring_breathing), first order at Γ"},
            "structures": {}, "summary_by_laser_eV": {}, "ir": {}}
    pristine_totals = {k: t for k, (_, t) in summary(report["pristine"], lasers).items()}
    for name in NAMES:
        if name not in report:
            continue
        entry = report[name]
        data["structures"][name] = {
            "atoms": entry["atoms"],
            "raman_frequencies_cm1": _g(entry["raman_frequencies_cm1"], 6),
            "breathing_B": _g(entry["breathing_B"], 4),
            **{f"activities_{float(x):.2f}": _g(entry[f"activities_{float(x):.2f}"])
               for x in lasers}}
        data["summary_by_laser_eV"][name] = {
            k: row for k, (row, _) in summary(entry, lasers, pristine_totals).items()}
        if "ir" in entry:
            ir = entry["ir"]
            data["structures"][name]["ir"] = {
                "frequencies_cm1": _g(ir["frequencies_cm1"], 6),
                "intensities_km_mol": _g(ir["intensities_km_mol"], 4)}
            data["ir"][name] = ir_summary(ir)
    if previous is not None:
        cmp = {}
        for name, by_laser in data["summary_by_laser_eV"].items():
            old = previous["summary_by_laser_eV"].get(name, {})
            cmp[name] = {k: {q: round(v - old[k][q], 4) for q, v in row.items() if q in old[k]}
                         for k, row in by_laser.items() if k in old}
        ir_cmp = {}
        for name, row in data["ir"].items():
            old = previous["ir"]["by_structure"].get(name)
            if old:
                ir_cmp[name] = {"total_km_mol": round(row["total_km_mol"]
                                                      - old["total_km_mol"], 1),
                                "band_fractions": {b: round(v - old["band_fractions"][b], 3)
                                                   for b, v in row["band_fractions"].items()}}
        data["change_from_first_build"] = {"raman_new_minus_old": cmp, "ir_new_minus_old": ir_cmp}
    out = Path(out)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


# --- Programa principal ---------------------------------------------------------------------
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("persist",))
    parser.add_argument("--source", type=Path, default=SOURCE, help="report.json de doped_raman")
    add_arguments(parser)
    args = parser.parse_args(argv)
    apply(__import__(__name__, fromlist=["_"]), args)
    data = persist(args.source)
    print(json.dumps(data.get("change_from_first_build", {}), indent=1))


if __name__ == "__main__":
    main()
