"""GPAW ΔSCF against tbkit for the coil (written by tbkit.recipes.coil_xps).

    python compare.py          # after run_all.sh; partial results are fine

Both columns are taken against one common site, the pristine C whose tbkit shift is
nearest the pristine weighted mean: a periodic charged cell adds a constant to every
ionisation energy, the same in every cell of the same shape, so only differences mean
something. C 1s and N 1s are separate scales; N rows are compared with each other.
Writes compare.json and, when matplotlib is there, compare.png.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []
for folder in sorted(p for p in HERE.iterdir() if (p / "sites.json").exists()):
    tb = json.loads((folder / "sites.json").read_text())["tb"]
    if not (folder / "ground.json").exists():
        continue
    ground = json.loads((folder / "ground.json").read_text())["energy_eV"]
    for f in sorted(folder.glob("site_*.json")):
        d = json.loads(f.read_text())
        t = tb[str(d["index"])]
        rows.append({"structure": folder.name, "index": d["index"], "element": d["element"],
                     "environment": t["environment"], "tb_eV": t["shift_eV"],
                     "gpaw_eV": d["energy_eV"] - ground})
pristine_c = [r for r in rows if r["structure"] == "pristine" and r["element"] == "C"]
if not pristine_c:
    raise SystemExit("aún no hay sitios de la coil sin dopar")
ref = min(pristine_c, key=lambda r: abs(r["tb_eV"]))
out = {"reference": {"structure": "pristine", "index": ref["index"]}, "by_element": {}}
for element in sorted({r["element"] for r in rows}):
    sel = [r for r in rows if r["element"] == element]
    base = ref if element == "C" else sel[0]
    for r in sel:
        r["tb_rel_eV"] = r["tb_eV"] - base["tb_eV"]
        r["gpaw_rel_eV"] = r["gpaw_eV"] - base["gpaw_eV"]
    d = [r["tb_rel_eV"] - r["gpaw_rel_eV"] for r in sel]
    stats = {"sites": len(sel), "rms_eV": (sum(x * x for x in d) / len(d)) ** 0.5,
             "max_abs_eV": max(abs(x) for x in d)}
    if len(sel) > 2:
        import statistics
        stats["pearson_r"] = statistics.correlation([r["tb_rel_eV"] for r in sel],
                                                    [r["gpaw_rel_eV"] for r in sel])
        g = [r["gpaw_rel_eV"] for r in sel]
        stats["gpaw_spread_eV"] = max(g) - min(g)
    out["by_element"][element] = stats
out["rows"] = rows
(HERE / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"{'coil':9} {'sitio':>5} {'el':2} {'entorno':15} {'tbkit':>7} {'GPAW':>7} {'dif':>7}")
for r in rows:
    print(f"{r['structure']:9} {r['index']:5d} {r['element']:2} {r['environment']:15} "
          f"{r['tb_rel_eV']:7.2f} {r['gpaw_rel_eV']:7.2f} {r['tb_rel_eV'] - r['gpaw_rel_eV']:7.2f}")
print(json.dumps(out["by_element"], indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
colors = {"pristine": "#2a78d6", "N": "#eb6834", "amine": "#1baf7a"}
fig, axes = plt.subplots(1, len(out["by_element"]), figsize=(5 * len(out["by_element"]), 4.5))
axes = [axes] if len(out["by_element"]) == 1 else axes
for ax, element in zip(axes, out["by_element"]):
    sel = [r for r in rows if r["element"] == element]
    for name, c in colors.items():
        pts = [r for r in sel if r["structure"] == name]
        ax.scatter([r["gpaw_rel_eV"] for r in pts], [r["tb_rel_eV"] for r in pts], s=36,
                   color=c, edgecolor="white", linewidth=1, label=name, zorder=3)
    v = [x for r in sel for x in (r["gpaw_rel_eV"], r["tb_rel_eV"])]
    lo, hi = min(v) - 0.2, max(v) + 0.2
    ax.plot([lo, hi], [lo, hi], color="#888", lw=1, zorder=1)
    ax.set(xlabel="GPAW ΔSCF (eV)", ylabel="tbkit (eV)", title=f"{element} 1s, desplazamientos")
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(HERE / "compare.png", dpi=150)
