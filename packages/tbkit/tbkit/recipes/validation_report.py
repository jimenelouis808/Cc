"""docs/VALIDACION.md, written from the stored results (never by hand).

Run::

    python -m tbkit.recipes.validation_report            # rewrites docs/VALIDACION.md

Every number in the document comes from a file of ``validation/`` or of
``tbkit/parameters/``; a test regenerates it and fails if the committed copy
differs, so the document cannot drift from the data. To change a number,
rerun the recipe that produced the file, then this one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = ROOT / "validation"
PARAMETERS = ROOT / "tbkit" / "parameters"
TARGET = ROOT / "docs" / "VALIDACION.md"

SETS = ("pi_huckel", "xu_carbon", "tang_carbon", "xu_chn", "xu_chno", "xu_chnob", "xu_chnos",
        "xu_chnop", "xu_chnose", "c_bandas", "c_capas", "xu_capas")


# --- Utilidades: leer resultados, formatear números y tablas --------------------------------
def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _f(value, digits=2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def _table(header, rows) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


# --- Una función por sección del informe; cada una lee sus archivos de validation/ ------
def _sets() -> list[str]:
    out = ["## Conjuntos de parámetros", "",
           "Lo que cada archivo declara (`system`, `validity`) y su factor de escala de "
           "frecuencias frente a GPAW (`frequency_scale`, receta `frequency_scaling`). "
           "Fuente: `tbkit/parameters/*.json`.", ""]
    rows = []
    for name in SETS:
        data = _load(PARAMETERS / f"{name}.json")
        scale = data.get("frequency_scale")
        rows.append((f"`{name}`", "sí" if data.get("scc") else "no",
                     _f(scale["value"], 4) if scale else "—",
                     f"{_f(scale['rms_before_cm1'], 1)} → {_f(scale['rms_after_cm1'], 1)}"
                     if scale else "—",
                     f"{scale['modes']} / {scale['molecules']}" if scale else "—"))
    out += _table(("conjunto", "SCC", "λ frecuencias", "RMS (cm⁻¹) sin → con λ",
                   "modos / moléculas"), rows)
    out += ["", "Validez declarada por cada archivo:", ""]
    for name in SETS:
        data = _load(PARAMETERS / f"{name}.json")
        out += [f"- **`{name}`** ({data.get('system', '')}): {data.get('validity', '')}"]
    return out + [""]


def _bands() -> list[str]:
    data = _load(VALIDATION / "bands_tb_vs_gpaw.json")
    fit = _load(VALIDATION / "c_bandas_fit.json")
    held = _load(PARAMETERS / "c_bandas.json")["fit"]["held_out"]
    labels = {"gpaw_dzp": "GPAW dzp", "tb_pi": "π", "tb_sp3": "Xu", "tb_tang": "Tang",
              "tb_chn": "xu_chn", "tb_c_bandas": "c_bandas"}
    out = ["## Bandas de grafeno y nanotubos frente a GPAW (ondas planas)", "",
           "Fuente: `validation/bands_tb_vs_gpaw.json` (receta `band_validation`). "
           + data["description"], "",
           "Cada celda: RMS de bandas a ±1 eV (eV) / error del gap (eV) / v_F TB/GPAW "
           "(solo sin gap). `c_bandas` se ajustó a grafeno (tres parámetros de red), "
           f"(8,0) y (5,5); {', '.join(held)} quedaron fuera del ajuste.", ""]
    rows = []
    for name, entry in data["systems"].items():
        m = entry["methods"]
        cells = []
        for key in labels:
            x = m[key]
            vf = x.get("fermi_velocity_ratio")
            cells.append(f"{_f(x['band_rms_1eV'], 3)} / {_f(x['gap_error_eV'])}"
                         + (f" / {_f(vf)}" if vf is not None else ""))
        rows.append([name + (" (fuera)" if name in held else ""), _f(m["gpaw_pw"]["gap_eV"], 3)]
                    + cells)
    out += _table(["sistema", "gap PW (eV)"] + list(labels.values()), rows)
    out += ["", "Ajuste de `c_bandas` en sus propias ventanas. " + fit["description"], ""]
    rows = [(n, "ajuste" if v["role"] == "ajuste" else "fuera",
             _f(v["xu_carbon"]["band_rms_eV"], 3), _f(v["c_bandas"]["band_rms_eV"], 3),
             _f(v["c_bandas"]["gap_gpaw_eV"], 3), _f(v["c_bandas"]["gap_eV"], 3))
            for n, v in fit["systems"].items()]
    out += _table(("sistema", "", "RMS Xu (eV)", "RMS c_bandas (eV)", "gap GPAW", "gap c_bandas"),
                  rows)
    return out + [""]


def _layers() -> list[str]:
    data = _load(VALIDATION / "interlayer_tb_vs_gpaw.json")
    labels = ("c_bandas", "c_capas", "xu_carbon", "xu_capas")
    out = ["## Capas de grafeno: acoplamiento y enlace frente a GPAW", "",
           "Fuente: `validation/interlayer_tb_vs_gpaw.json` (recetas `interlayer` e "
           "`interlayer_fit`). " + data["description"], "",
           "Cada celda: RMS de bandas (eV) / RMS de los niveles en K (eV). `c_capas` y "
           "`xu_capas` añaden a `c_bandas` y a Xu (sin cambiarlos) V_ppσ y V_ppπ entre átomos "
           "a más de 6 enlaces; el RMS de bandas de Xu está dominado por su error en el plano "
           "(v_F 25 % baja), por eso `xu_capas` se ajustó solo a los niveles en K.", ""]
    rows = []
    for name, v in data["bands"].items():
        cells = [f"{_f(v[m]['band_rms_eV'], 3)}"
                 + (f" / {_f(v[m]['k_levels_rms_eV'], 3)}" if "k_levels_rms_eV" in v[m] else "")
                 for m in labels]
        rows.append([name + (" (fuera)" if v["role"] == "fuera" else ""),
                     ", ".join(_f(x, 2) for x in v.get("k_levels_gpaw_eV", [])) or "—"] + cells)
    out += _table(["sistema", "niveles en K, GPAW (eV)", *labels], rows)
    out += ["", "Enlace por átomo frente a capas separadas (meV/átomo), `xu_capas` frente a "
                "GPAW PBE+D3(BJ); PBE solo no une las capas:", ""]
    rows = [(n + (" (fuera)" if v["role"] == "fuera" else ""), _f(v["pbe_meV"], 1),
             _f(v["pbe_d3_meV"], 1), _f(v["xu_capas_meV"], 1))
            for n, v in data["binding"].items()]
    out += _table(("sistema", "PBE", "PBE+D3", "xu_capas"), rows)
    out += ["", "Equilibrio (mínimo de un spline por las curvas):", ""]
    rows = [(s, _f(e["pbe_d3"]["d_eq_A"]), _f(e["xu_capas"]["d_eq_A"]),
             _f(e["pbe_d3"]["binding_meV"], 1), _f(e["xu_capas"]["binding_meV"], 1))
            for s, e in data["equilibrium"].items()]
    out += _table(("apilamiento", "d PBE+D3 (Å)", "d xu_capas (Å)", "E PBE+D3", "E xu_capas"),
                  rows)
    return out + [""]


def _spin() -> list[str]:
    data = _load(VALIDATION / "spin_tb_vs_gpaw.json")
    scale = _load(PARAMETERS / "spin_scale.json")["scale"]
    w = _load(PARAMETERS / "spin_constants.json")["spin_constants"]["C"]
    codes = (("gpaw", "GPAW"), ("tb", "TB, W del átomo"), ("tb_scaled", "TB, W·λ"),
             ("pi_hubbard", "π, U = 2,7"))
    out = ["## Espín: SCC con espín frente a GPAW PBE con espín", "",
           "Fuente: `validation/spin_tb_vs_gpaw.json` (receta `spin_validation`). "
           + data["description"], "",
           "W del carbono (átomo libre, GPAW): "
           + ", ".join(f"W_{k} = {_f(v['value'], 3)} eV" for k, v in w.items())
           + f". λ = {_f(scale['value'], 3)} ({scale['source']}); todo lo demás queda fuera "
             "del ajuste. Cada celda: E − E(primer estado) en meV / M (μB) / gap (eV).", ""]
    rows = []
    for name, entry in data["systems"].items():
        for state, row in entry["states"].items():
            cells = []
            for key, _ in codes:
                d = row.get(key)
                cells.append("—" if d is None else
                             f"{_f(1000 * d['relative_eV'], 0)} / {_f(d['magnetization'], 2)} / "
                             f"{_f(d['gap_eV'], 2)}")
            rows.append([name, state] + cells)
    out += _table(["sistema", "estado"] + [label for _, label in codes], rows)
    return out + [""]


def _xtb() -> list[str]:
    path = VALIDATION / "xtb_vs_tbkit.json"
    if not path.exists():
        return []
    data = _load(path)
    codes = (("tb", "tbkit"), ("GFN1-xTB", "GFN1"), ("GFN2-xTB", "GFN2"))
    out = ["## tbkit frente a GFN1-xTB y GFN2-xTB (tblite)", "",
           "Fuente: `validation/xtb_vs_tbkit.json` (receta `xtb_comparison`). "
           + data["description"], ""]
    if "molecules" in data:
        out += ["Moléculas, en las geometrías de GPAW: mediana por estructura del RMSE de fuerzas "
                "(eV/Å, equilibrio / distorsionadas), MAE de la energía relativa a la de "
                "equilibrio de cada molécula (eV) y MAE del gap HOMO-LUMO frente al de Kohn-Sham "
                "(eV). Celda: tbkit · GFN1 · GFN2.", ""]
        rows = []
        for f, v in data["molecules"].items():
            def cell(key):
                return " · ".join(_f(v[c][key], 2) if v[c][key] is not None else "—"
                                  for c, _ in codes)
            forces = " · ".join(f"{_f(v[c]['force_rmse_eq_median'], 2)}/"
                                f"{_f(v[c]['force_rmse_rnd_median'], 2)}" for c, _ in codes)
            rows.append((f"`{f}` ({v['set']}, {v['structures']})", forces,
                         cell("relative_energy_mae"), cell("gap_mae")))
        out += _table(("referencias", "fuerzas", "energía relativa", "gap"), rows) + [""]
    if "frequencies" in data:
        s = data["frequencies"]["summary"]
        out += [f"Frecuencias armónicas tras relajar con cada método ({s['tb']['molecules']} "
                "moléculas): mediana del RMS de los modos internos frente a GPAW: tbkit "
                f"{_f(s['tb']['median_rms_cm1'], 0)} cm⁻¹ ({_f(s['tb_scaled']['median_rms_cm1'], 0)} "
                "con el factor de escala de cada conjunto), GFN1 "
                f"{_f(s['GFN1-xTB']['median_rms_cm1'], 0)}, GFN2 "
                f"{_f(s['GFN2-xTB']['median_rms_cm1'], 0)}.", ""]
    if "crystals" in data:
        out += ["Cristales y láminas (xTB en superceldas, solo Γ): mediana del RMSE de fuerzas "
                "(eV/Å) / MAE de la energía de las distorsiones (eV por celda de GPAW). "
                "Celda: tbkit · GFN1 · GFN2.", ""]
        rows = []
        for c, v in data["crystals"].items():
            rows.append((c, v["set"], " · ".join(
                f"{_f(v[k]['force_rmse_median'], 2)}/{_f(v[k]['energy_mae_distorted'], 2)}"
                for k, _ in codes)))
        out += _table(("cristal", "conjunto", "fuerzas / energía"), rows) + [""]
    if "layers" in data:
        out += ["Enlace entre capas (meV/átomo) frente a PBE+D3(BJ):", ""]
        rows = [(n, _f(v["pbe_d3"], 1), _f(v["GFN1-xTB"], 1), _f(v["GFN2-xTB"], 1),
                 _f(v.get("xu_capas"), 1)) for n, v in data["layers"].items()]
        out += _table(("sistema", "PBE+D3", "GFN1", "GFN2", "xu_capas"), rows) + [""]
    if "spin" in data:
        sp = data["spin"]
        out += [sp["note"], ""]
        rows = [(n, _f(v["gpaw_meV"], 0), _f(v["GFN1-xTB"], 0), _f(v["GFN2-xTB"], 0),
                 _f(v.get("tb"), 0), _f(v.get("tb_scaled"), 0)) for n, v in sp["systems"].items()]
        out += _table(("sistema", "GPAW", "spGFN1", "spGFN2", "tbkit W", "tbkit W·λ"), rows)
        out += [""]
    if "timing" in data:
        t = data["timing"]
        out += [t["note"] + ":", ""]
        out += _table(("átomos", "tbkit (s)", "GFN1 (s)", "GFN2 (s)"),
                      [(r["atoms"], _f(r["tb"], 2), _f(r["GFN1-xTB"], 2), _f(r["GFN2-xTB"], 2))
                       for r in t["rows"]]) + [""]
    return out


def _xps() -> list[str]:
    path = VALIDATION / "xps_tb_vs_gpaw.json"
    if not path.exists():
        return []
    data = _load(path)
    keys = (("xu_chno/hole", "xu_chno, hueco"), ("xu_chno/z+1", "xu_chno, Z+1"),
            ("xu_chnose/hole", "xu_chnose, hueco"))
    out = ["## XPS: desplazamientos de núcleo frente a GPAW ΔSCF", "",
           "Fuente: `validation/xps_tb_vs_gpaw.json` (receta `xps_validation`). "
           + data["description"], "",
           "Desplazamiento en eV, sin calibrar (GPAW · " + " · ".join(k[1] for k in keys) + ").",
           ""]
    rows = []
    for r in data["rows"]:
        cells = [_f(r["gpaw"])] + [_f(r[k]["total"]) if k in r and "total" in r[k] else "—"
                                    for k, _ in keys]
        rows.append((r["system"], f"{r['element']} {r['site']} ({''.join(r['neighbours'])})",
                     " · ".join(cells)))
    out += _table(("sistema", "sitio (vecinos)", "GPAW · " + " · ".join(k[1] for k in keys)),
                  rows)
    out += ["", "Calibración ajustada en la mitad de los sitios y probada en la otra (hueco: "
                "pesos del estado inicial y de la relajación; Z+1: un factor); se publica solo "
                "con r ≥ 0,95 de la predicción calibrada y mejora en la mitad apartada:", ""]
    rows = [(k, v["sites"], _f(v["pearson_r_raw"], 3), _f(v["mae_raw_eV"]),
             " / ".join(_f(c, 3) for c in v["coefficients"]),
             _f(v["pearson_r_calibrated"], 3), _f(v["mae_test_raw_eV"]),
             _f(v["mae_test_calibrated_eV"]), "sí" if v["shipped"] else "no")
            for k, v in data["calibration"].items()]
    out += _table(("nivel/conjunto/método", "sitios", "r", "MAE (eV)", "coeficientes",
                   "r calibrada", "MAE prueba", "MAE prueba calibrada", "publicada"), rows)
    return out + [""]


def _infrared() -> list[str]:
    data = _load(VALIDATION / "ir_tb_vs_gpaw.json")
    out = ["## Infrarrojo frente a GPAW (8 moléculas C/H/N, modos de GPAW)", "",
           "Fuente: `validation/ir_tb_vs_gpaw.json`. log₁₀(TB/GPAW) de las intensidades, "
           "modos internos (ω > 100 cm⁻¹: fuera las rotaciones y traslaciones, cuya intensidad "
           "en GPAW es ruido numérico) con más del 5 % del más intenso de su molécula.", ""]
    stats = {}
    for key in ("charges", "onsite"):
        logs = []
        for mol in data.values():
            gpaw, tb = np.array(mol["gpaw"]), np.array(mol[key])
            keep = (gpaw > 0.05 * gpaw.max()) & (np.array(mol["freq"]) > 100)
            logs += list(np.log10(tb[keep] / gpaw[keep]))
        logs = np.array(logs)
        stats[key] = (logs.mean(), np.median(np.abs(logs)), len(logs))
    out += _table(("", "solo cargas", "cargas + dipolos intraatómicos"),
                  [("media de log₁₀", _f(stats["charges"][0]), _f(stats["onsite"][0])),
                   ("mediana de \\|log₁₀\\|", _f(stats["charges"][1]), _f(stats["onsite"][1])),
                   ("modos", stats["charges"][2], stats["onsite"][2])])
    return out + [""]


def _crystals() -> list[str]:
    data = _load(VALIDATION / "crystals_tb_vs_gpaw.json")
    s = data["settings"]
    out = ["## Cristales frente a GPAW (extrapolación de conjuntos ajustados en moléculas)", "",
           f"Fuente: `validation/crystals_tb_vs_gpaw.json` (GPAW {s['xc']} {s['mode']} "
           f"{s['basis']}, h = {s['h']} Å). Errores de fuerza RMS en eV/Å; «razón» = error "
           "en el cristal / mediana del error molecular del mismo conjunto medido igual.", ""]
    rows = []
    for c in data["crystals"]:
        ratio = c.get("ratio_to_molecules", {})
        rows.append((c["crystal"], f"`{c['set']}`", c["atoms"],
                     _f(c.get("force_rmse_at_minimum"), 3),
                     _f(c.get("force_rmse_distorted_median"), 3),
                     _f(ratio.get("at_minimum")), _f(ratio.get("distorted")),
                     _f(100 * (c["lattice_scale_model"] - 1), 2) if "lattice_scale_model" in c
                     else "—",
                     _f(100 * (c["lattice_scale_dft"] - 1), 2) if "lattice_scale_dft" in c
                     else "—"))
    out += _table(("cristal", "conjunto", "átomos", "F mínimo", "F distorsionado (mediana)",
                   "razón mínimo", "razón distorsionado", "red TB (%)", "red GPAW (%)"), rows)
    out += ["", "Error molecular de referencia (medianas por estructura):", ""]
    rows = [(f"`{name}`", _f(b["eq"]["force_rmse_median"], 3), _f(b["rnd"]["force_rmse_median"], 3))
            for name, b in data["molecular_baseline"].items()]
    out += _table(("conjunto", "F en el mínimo", "F distorsionado"), rows)
    return out + [""]


def _tang() -> list[str]:
    data = _load(PARAMETERS / "tang_carbon.json")
    fit = data["fit"]
    out = ["## Carbono dependiente del entorno (`tang_carbon`) frente a GPAW", "",
           f"Fuente: `tbkit/parameters/tang_carbon.json` (`fit`). Fuera del ajuste: "
           f"{', '.join(fit['held_out'])}.", ""]
    rows = [(g, _f(e["force_rmse"]), _f(e["force_rms_dft"]), _f(e["energy_mae_per_atom"], 3),
             "fuera" if g in fit["held_out"] else "ajuste")
            for g, e in fit["errors"].items()]
    out += _table(("estructura", "F RMSE (eV/Å)", "F RMS GPAW", "\\|ΔE\\| (eV/átomo)", ""), rows)
    return out + [""]


def _nanotubes() -> list[str]:
    data = _load(VALIDATION / "cnt_xu_carbon.json")
    out = ["## Nanotubos prístinos con Xu", "",
           "Fuente: `validation/cnt_xu_carbon.json`. RBM frente a las relaciones empíricas "
           "de Araujo y de Jorio; G⁺/G⁻ y su desdoblamiento frente a la referencia guardada. "
           "Malla k: la de la receta (`cnt_validation --kmesh`, 16 por defecto, kT 0,03 eV); el "
           "archivo no la guarda. Los tubos sin gap no se han comprobado en k después del "
           "hallazgo del paso 8 (`modes.GAPLESS_WARNING`): sus G pueden estar ablandadas por "
           "la malla, además de faltarles la anomalía de Kohn física.", ""]
    rows = [(t["tube"], t["kind"], _f(t["diameter_nm"], 3), _f(t["rbm"], 0),
             _f(t["rbm_araujo"], 0), _f(t["rbm_jorio"], 0), _f(t["g_plus"], 0),
             _f(t["g_minus"], 0), _f(t["g_split"], 0), _f(t.get("g_split_reference"), 0))
            for t in data]
    out += _table(("tubo", "tipo", "d (nm)", "RBM", "Araujo", "Jorio", "G⁺", "G⁻", "ΔG",
                   "ΔG ref."), rows)
    return out + [""]


def _graphene() -> list[str]:
    data = _load(VALIDATION / "graphene_2d_gpaw.json")
    out = ["## Grafeno: G, 2D y 2D′ por doble resonancia", "",
           f"Fuente: `validation/graphene_2d_gpaw.json` (fonones: {data['phonons']}; "
           f"electrones: {data['electrons']}; γ = {data['gamma_ev']} eV).", ""]
    rows = [(_f(r["laser_ev"]), _f(r["g_frequency"], 0), _f(r["2D_position"], 0),
             _f(r["2D'_position"], 0), _f(r["2D_intensity"] / r["g_intensity"], 1))
            for r in data["results"]]
    out += _table(("láser (eV)", "G", "2D", "2D′", "I(2D)/I(G)"), rows)
    first, last = data["results"][0], data["results"][-1]
    slope = (last["2D_position"] - first["2D_position"]) / (last["laser_ev"] - first["laser_ev"])
    out += ["", f"Dispersión de la 2D: {_f(slope, 0)} cm⁻¹/eV."]
    return out + [""]


def _nanocoil() -> list[str]:
    data = _load(VALIDATION / "nanocoil204_tb.json")
    p3 = data["gpaw_phase3"]
    out = ["## Nanocoil periódica de 204 átomos (anillos 5–7)", "",
           "Fuente: `validation/nanocoil204_tb.json`.", ""]
    rows = []
    for name in ("xu_carbon", "tang_carbon"):
        g = p3["geometry_vs_pbe"][name]
        census = ", ".join(f"{k}: {v}" for k, v in data[name]["ring_census"].items())
        rows.append((f"`{name}`", data[name]["topology"], census,
                     _f(data[name]["gap_eV"]), _f(g["bond_rms_A"], 3), _f(g["bond_mean_A"], 3)))
    out += _table(("conjunto", "topología", "anillos", "gap TB (eV)", "enlaces vs PBE RMS (Å)",
                   "media (Å)"), rows)
    out += ["", f"Gap PBE: {_f(p3['pbe_gap_eV'])} eV ({p3['pbe_gap_note']}).", "",
            "Frecuencias de modos TB con las constantes de fuerza PBE (cociente de Rayleigh, "
            "cota superior):", ""]
    rows = [(f"`{m['model']}`", m["label"], _f(m["tb_frequency_cm1"], 0),
             _f(m["pbe_projected_cm1"], 0)) for m in p3["projected_modes"]]
    out += _table(("conjunto", "modo", "TB (cm⁻¹)", "PBE (cm⁻¹)"), rows)
    kconv = data.get("kmesh_convergence_phonons")
    if kconv:
        worst = max(v["max_abs_change_kz4_to_kz16_cm1"] for v in kconv["results"].values())
        out += ["", f"Malla k de los fonones TB: de 4 a 16 k en z, los modos comprobados se mueven "
                f"como máximo {_f(worst, 2)} cm⁻¹ (convergida con 4)."]
    raman = data.get("raman_resonant_tang")
    if raman:
        conv = raman["convergence_top20_modes"]
        out += ["", "Raman resonante (Tang): picos a 532 nm (ensanchamiento 60 cm⁻¹): " +
                ", ".join(str(p) for p in raman["peaks_532nm_fwhm60_cm1"]) + " cm⁻¹. "
                f"Actividades de los 20 modos más intensos: ×{_f(conv['kmesh_4_to_8_activity_ratio'][0])}"
                f"–{_f(conv['kmesh_4_to_8_activity_ratio'][1])} al pasar de 4 a 8 k; "
                f"×{_f(conv['eta_0.1_to_0.2_activity_ratio'][0])}–"
                f"{_f(conv['eta_0.1_to_0.2_activity_ratio'][1])} al pasar η de 0,1 a 0,2 eV "
                "(posiciones robustas, alturas relativas no)."]
    return out + [""]


def _ml() -> list[str]:
    mace = _load(VALIDATION / "mace_mp_vs_gpaw.json")
    delta = _load(VALIDATION / "delta_learning.json")
    coil = mace["nanocoil204"]
    out = ["## Aprendizaje automático (paso 7): medido, no adoptado", "",
           "Fuentes: `validation/mace_mp_vs_gpaw.json`, `validation/delta_learning.json`.", "",
           "**MACE-MP-0 sin ajuste fino** frente a GPAW. Moléculas C/H/N/O (RMS por molécula, "
           f"mediana): small {_f(mace['molecules_chno_hessians']['median_small'], 1)}, medium "
           f"{_f(mace['molecules_chno_hessians']['median_medium'], 1)} cm⁻¹ (xu_chno, RMS "
           f"conjunto {_f(mace['molecules_chno_hessians']['xu_chno_pooled_rms_before_scaling'], 1)}). "
           "Coil de 204 átomos, modos TB proyectados con fuerzas PBE y MACE:", ""]
    rows = []
    for key, pbe in coil["pbe_projected_cm1"].items():
        rows.append((key, pbe, coil["small"]["projected_cm1"][key],
                     coil["medium"]["projected_cm1"][key]))
    out += _table(("modo", "PBE", "MACE small", "MACE medium"), rows)
    out += ["", f"Enlaces frente a PBE (RMS): Tang {_f(coil['tb_tang_bond_rms_vs_pbe_A'], 3)}, MACE "
            f"small {_f(coil['small']['bond_rms_vs_pbe_A'], 3)}, medium "
            f"{_f(coil['medium']['bond_rms_vs_pbe_A'], 3)} Å.", "",
            "**Δ-learning lineal (SOAP) sobre TB.** Errores de fuerza (eV/Å):", ""]
    t = delta["tang_carbon_on_gpaw_carbon_env"]
    rows = [(g, "fuera" if v["held_out"] else "ajuste", _f(v["tb_force_rmse"], 3),
             _f(v["tb_delta_force_rmse"], 3)) for g, v in t["groups"].items()]
    out += _table(("estructura (tang_carbon)", "", "TB", "TB + Δ"), rows)
    c = delta["xu_chno_on_gpaw_chno"]
    best = min(c["cv_force_rmse_without_strained_rings"].values())
    out += ["", f"xu_chno ({c['molecules']} moléculas, sin anillos tensos): TB "
            f"{_f(c['tb_pooled_force_rmse_without_strained_rings'], 3)}; TB + Δ en validación "
            f"cruzada (molécula no vista) {_f(best, 3)}.", "", delta["conclusion"]]
    return out + [""]


# --- Junta todas las secciones en el Markdown final -------------------------------------
def render() -> str:
    lines = ["# Validación de tbkit", "",
             "Generado por `python -m tbkit.recipes.validation_report` a partir de los "
             "archivos de `validation/` y `tbkit/parameters/`. No editar a mano: un test "
             "comprueba que coincide con los datos.", ""]
    for part in (_sets, _infrared, _crystals, _tang, _bands, _layers, _spin, _xtb, _xps, _nanotubes, _graphene, _nanocoil, _ml):
        lines += part()
    return "\n".join(lines).rstrip() + "\n"


# --- Programa principal: escribe docs/VALIDACION.md ------------------------------------------
def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(render(), encoding="utf-8")
    print(TARGET)


if __name__ == "__main__":
    main()
