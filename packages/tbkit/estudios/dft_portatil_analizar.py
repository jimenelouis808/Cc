"""Read the laptop's DFT results, compare them with tbkit and the literature, and plot.

    uv run python estudios/dft_portatil_analizar.py estudios/dft_portatil

Works on whatever has finished: a folder without ``resultado.json`` is listed as pending,
an unfinished one is read as far as it got. Writes ``<carpeta>/analisis/``:

* ``resumen.md`` and ``resumen.json`` -- every number, so the result can be read (and sent)
  without the figures;
* ``bandas_brechas.png`` -- gap from DFT, the π model and the Xu model per structure, with
  Tagami's 0.38 eV for 8-4-2-p;
* ``bandas_niveles.png`` -- the four levels each side of the gap at Γ, X, M and R, the
  three methods side by side, which is where a gap of the right size at the wrong k shows;
* ``h2_enlace.png`` -- H2 binding on graphene and BC31 against the literature band;
* ``boro_sitios.png`` -- the three B sites, DFT against tbkit, relative to site 49.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# --- Constantes y referencias de la literatura ------------------------------------------
KJ_PER_EV = 96.485
TAGAMI_GAP = {"8-4-2-p": 0.38}          # their DFT; the other three are metals
H2_LITERATURE = (-7.0, -5.0)            # kJ/mol, PBE-D-type on graphene / B-doped (C 6, 15)
POINTS = {"Γ": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)}


# Nombre del punto k (Γ, X, M o R) a partir de sus coordenadas fraccionarias.
def label_of(k) -> str | None:
    """Γ, X, M or R for a fractional k of a cubic cell (any permutation, any sign)."""
    halves = sum(abs(abs(x) % 1.0 - 0.5) < 1e-6 for x in k)
    whole = sum(abs(x % 1.0) < 1e-6 or abs(x % 1.0 - 1) < 1e-6 for x in k)
    if halves + whole != 3:
        return None
    return "ΓXMR"[halves]


# Lee resultado.json de una carpeta (None si aún no hay).
def read(folder: Path) -> dict | None:
    from tbkit.dft_exchange import read_result
    try:
        return read_result(folder)
    except FileNotFoundError:
        return None


# Bordes de banda contando electrones: el nivel «occupied» es el último lleno.
def edges(levels_by_k: dict[str, np.ndarray], occupied: int) -> dict:
    """VBM/CBM over the labelled k points, by electron count (not by the smeared Fermi level)."""
    vbm = max((e[occupied - 1], k) for k, e in levels_by_k.items())
    cbm = min((e[occupied], k) for k, e in levels_by_k.items())
    return {"gap": float(cbm[0] - vbm[0]), "vbm_k": vbm[1], "cbm_k": cbm[1],
            "medio": float(0.5 * (cbm[0] + vbm[0]))}


# Niveles de tbkit (modelo π o Xu) en Γ, X, M y R, para comparar con DFT.
def tb_levels(atoms, which: str) -> tuple[dict[str, np.ndarray], int]:
    from tbkit.hamiltonian import System
    from tbkit.params import pi_model, xu_carbon
    from tbkit.solver import diagonalise
    model = xu_carbon() if which == "xu" else pi_model()
    occupied = (4 * len(atoms) if which == "xu" else len(atoms)) // 2
    system = System.build(atoms, model)
    ks = np.array(list(POINTS.values()), dtype=float)
    energies = diagonalise(system, ks, None, vectors_too=False)[0]
    return {k: np.sort(e) for k, e in zip(POINTS, energies)}, occupied


# Gap y niveles cerca del gap de DFT, π y Xu para una estructura.
def bands(folder: Path, result: dict) -> dict:
    from ase.io import read as read_atoms
    atoms = read_atoms(folder / "estructura.extxyz")
    sp = result["tareas"].get("sp", {})
    if "autovalores" not in sp or "puntos_k" not in sp:
        return {"estado": "sin niveles en el resultado"}
    by_k: dict[str, np.ndarray] = {}
    for k, levels in zip(sp["puntos_k"], sp["autovalores"][0]):
        name = label_of(k)
        if name and name not in by_k:
            by_k[name] = np.sort(np.asarray(levels))
    missing = [k for k in POINTS if k not in by_k]
    if missing:
        return {"estado": f"la malla no contiene {missing}: ¿se pidió gamma: true?"}
    occupied = 2 * len(atoms)                      # 4 valence electrons per C, 2 per level
    out = {"dft": edges(by_k, occupied), "niveles": {}}
    out["niveles"]["dft"] = {k: (v[occupied - 4:occupied + 4] - out["dft"]["medio"]).tolist()
                             for k, v in by_k.items()}
    for which in ("pi", "xu"):
        levels, occ = tb_levels(atoms, which)
        out[which] = edges(levels, occ)
        out["niveles"][which] = {k: (v[occ - 4:occ + 4] - out[which]["medio"]).tolist()
                                 for k, v in levels.items()}
    return out


# Energía del punto simple «sp» de un resultado.
def energy(result: dict | None) -> float | None:
    if not result:
        return None
    sp = result["tareas"].get("sp")
    return None if not sp else float(sp["energia"])


def main(root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Carpetas: cuáles faltan y cuáles están a medias -----------------------------------
    out_dir = root / "analisis"
    out_dir.mkdir(exist_ok=True)
    folders = sorted(p for p in root.iterdir() if (p / "solicitud.json").exists())
    results = {p.name: read(p) for p in folders}
    summary: dict = {"pendientes": [n for n, r in results.items() if r is None],
                     "incompletos": [n for n, r in results.items()
                                     if r is not None and not r.get("terminado")],
                     "bandas": {}, "h2": {}, "boro": {}}
    lines = ["# Resultados DFT de la portátil", ""]

    # ---------------------------------------------------------------- bands
    # Tabla de gaps (DFT, π, Xu, publicado) y dos figuras: barras de gap y niveles por punto k.
    for p in folders:
        if p.name.startswith("bandas_") and results[p.name]:
            summary["bandas"][p.name.removeprefix("bandas_")] = bands(p, results[p.name])
    if summary["bandas"]:
        lines += ["## Brechas en Γ, X, M, R (eV)", "",
                  "| Estructura | DFT | π | Xu | publicada | VBM→CBM (DFT) |", "|---|---|---|---|---|---|"]
        for name, b in summary["bandas"].items():
            if "dft" not in b:
                lines.append(f"| {name} | {b['estado']} | | | | |")
                continue
            tag = name.removeprefix("tagami_")
            ref = TAGAMI_GAP.get(tag, "metal" if name.startswith("tagami_") else "—")
            lines.append(f"| {name} | {b['dft']['gap']:+.3f} | {b['pi']['gap']:+.3f} | "
                         f"{b['xu']['gap']:+.3f} | {ref} | {b['dft']['vbm_k']}→{b['dft']['cbm_k']} |")
        lines += ["", "Brecha negativa: las bandas se cruzan (metal) en esos cuatro puntos.", ""]
        done = {n: b for n, b in summary["bandas"].items() if "dft" in b}
        if done:
            names = list(done)
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 4), dpi=150)
            for j, (key, label) in enumerate((("dft", "DFT (GPAW)"), ("pi", "π"), ("xu", "Xu"))):
                ax.bar(x + (j - 1) * 0.27, [done[n][key]["gap"] for n in names], 0.27, label=label)
            for i, n in enumerate(names):
                ref = TAGAMI_GAP.get(n.removeprefix("tagami_"))
                if ref is not None:
                    ax.plot([i - 0.45, i + 0.45], [ref, ref], "k--", lw=1)
                    ax.annotate("Tagami 2014", (i + 0.45, ref), fontsize=7, va="bottom")
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("brecha en Γ, X, M, R (eV)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / "bandas_brechas.png")
            plt.close(fig)

            fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 4), dpi=150,
                                     squeeze=False, sharey=True)
            for ax, n in zip(axes[0], names):
                for j, (key, colour) in enumerate((("dft", "k"), ("pi", "C0"), ("xu", "C3"))):
                    for i, k in enumerate(POINTS):
                        for e in done[n]["niveles"][key][k]:
                            ax.plot([i + (j - 1) * 0.25 - 0.1, i + (j - 1) * 0.25 + 0.1],
                                    [e, e], color=colour, lw=1.2)
                ax.set_xticks(range(4), list(POINTS))
                ax.set_title(n, fontsize=8)
                ax.set_ylim(-3, 3)
                ax.axhline(0, color="0.8", lw=0.6)
            axes[0][0].set_ylabel("E − mitad de la brecha (eV)")
            fig.text(0.5, 0.01, "negro: DFT · azul: π · rojo: Xu", ha="center", fontsize=8)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            fig.savefig(out_dir / "bandas_niveles.png")
            plt.close(fig)

    # ---------------------------------------------------------------- H2
    # Energía de enlace: E(lámina + H2) − E(lámina) − E(H2), en kJ/mol, frente a la literatura.
    h2 = energy(results.get("h2_molecula"))
    for sheet in ("grafeno", "grafenoB"):
        bare = energy(results.get(f"h2_{sheet}"))
        both = results.get(f"h2_{sheet}_con_H2")
        if None in (h2, bare) or energy(both) is None:
            continue
        sp = both["tareas"]["sp"]
        e_bind = (float(sp["energia"]) - bare - h2) * KJ_PER_EV
        summary["h2"][sheet] = {"enlace_kJ_mol": e_bind,
                                "dispersion_kJ_mol": (sp.get("energia_dispersion") or 0.0) * KJ_PER_EV,
                                "relajacion_convergida": both["tareas"].get("relax", {}).get("convergida")}
    if summary["h2"]:
        lines += ["## H₂ fisisorbido (PBE-D3)", "", "| Lámina | E_enlace (kJ/mol) |", "|---|---|"]
        lines += [f"| {k} | {v['enlace_kJ_mol']:.2f} |" for k, v in summary["h2"].items()]
        lines += ["", f"Literatura (C 6, 15, 2020): {H2_LITERATURE[1]} en grafeno → "
                  f"{H2_LITERATURE[0]} kJ/mol con B.", ""]
        fig, ax = plt.subplots(figsize=(4, 3.6), dpi=150)
        keys = list(summary["h2"])
        ax.bar(keys, [summary["h2"][k]["enlace_kJ_mol"] for k in keys], color=["0.5", "C1"][:len(keys)])
        ax.axhspan(*H2_LITERATURE, color="C2", alpha=0.2, label="literatura")
        ax.set_ylabel("E_enlace H₂ (kJ/mol)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "h2_enlace.png")
        plt.close(fig)

    # ---------------------------------------------------------------- boron
    # Energía de cada sitio de B relativa al 49, DFT frente a tbkit, en tabla y dispersión.
    tb = {r["site"]: r["E"] for r in json.loads(
        (Path(__file__).resolve().parent / "boro_gc20" / "sitios_relajados.json").read_text())}
    dft = {}
    for p in folders:
        if p.name.startswith("boro_GC20_sitio") and energy(results[p.name]) is not None:
            site = int(p.name.removeprefix("boro_GC20_sitio").split("_")[0])
            dft[site] = energy(results[p.name])
    if 49 in dft and len(dft) > 1:
        summary["boro"] = {s: {"dft_eV": dft[s] - dft[49], "tbkit_eV": tb[s] - tb[49]}
                           for s in sorted(dft)}
        lines += ["## Boro en GC(2,0), relativo al sitio 49 (6,6,6) (eV)", "",
                  "| Sitio | DFT | tbkit |", "|---|---|---|"]
        lines += [f"| {s} | {v['dft_eV']:+.3f} | {v['tbkit_eV']:+.3f} |"
                  for s, v in summary["boro"].items()]
        lines.append("")
        fig, ax = plt.subplots(figsize=(4, 3.6), dpi=150)
        sites = list(summary["boro"])
        ax.scatter([summary["boro"][s]["tbkit_eV"] for s in sites],
                   [summary["boro"][s]["dft_eV"] for s in sites])
        for s in sites:
            ax.annotate(str(s), (summary["boro"][s]["tbkit_eV"], summary["boro"][s]["dft_eV"]))
        lim = [-0.1, 0.5]
        ax.plot(lim, lim, "k:", lw=0.8)
        ax.set_xlabel("tbkit xu_chnob (eV)")
        ax.set_ylabel("DFT (eV)")
        fig.tight_layout()
        fig.savefig(out_dir / "boro_sitios.png")
        plt.close(fig)

    # --- Resumen en Markdown y JSON -----------------------------------------------------
    lines += ["## Estado", "", f"Pendientes: {', '.join(summary['pendientes']) or 'ninguna'}",
              "", f"Sin terminar: {', '.join(summary['incompletos']) or 'ninguna'}", ""]
    (out_dir / "resumen.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "resumen.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False,
                                                     default=str), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "estudios/dft_portatil"))
