"""GPAW static in-plane dα/dQ against tbkit's resonant tensors (written by
tbkit.recipes.coil_raman_check).

    python compare.py        # after run.sh; modes still running are skipped

α_ij = (μ_i(E_j) − μ_i(0)) / E · 14.3996 (Å³, μ in e·Å, E in V/Å); xy is the mean of
μ_x(E_y) and μ_y(E_x). dα/dQ = (α(+s) − α(−s)) / 2s. In-plane activity, both sides:
A = |xx|² + |yy|² + 2|xy|², normalised to the strongest mode checked. GPAW's is static,
tbkit's resonant (one column per laser): compare which modes are active and their order,
not values. Writes compare.json (and compare.png with matplotlib).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = 14.3996
info = json.loads((HERE / "modes.json").read_text())
field = info["settings"]["field_V_per_A"]


def alpha(name):
    path = HERE / f"{name}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if not all(t in d for t in ("0", "x", "y")):
        return None
    mx = [(d["x"][i] - d["0"][i]) / field * K for i in (0, 1)]
    my = [(d["y"][i] - d["0"][i]) / field * K for i in (0, 1)]
    return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}


def activity(t):
    return abs(t["xx"]) ** 2 + abs(t["yy"]) ** 2 + 2 * abs(t["xy"]) ** 2


rows = []
for m in info["modes"]:
    plus, minus = alpha(f"mode_{m['mode']}_p"), alpha(f"mode_{m['mode']}_m")
    if plus is None or minus is None:
        continue
    s = m["step_Q"]
    g = {c: (plus[c] - minus[c]) / (2 * s) for c in plus}
    tb = {laser: activity({c: complex(*v) for c, v in comps.items()})
          for laser, comps in m["tb_inplane_dalpha_dQ"].items()}
    rows.append({"mode": m["mode"], "frequency_cm1": m["frequency_cm1"], "kind": m["kind"],
                 "gpaw_dalpha_dQ": g, "gpaw_activity": activity(g), "tb_activity": tb,
                 "alpha0_plus": plus})
if not rows:
    raise SystemExit("aún no hay modos completos")
top = max(r["gpaw_activity"] for r in rows) or 1.0
lasers = list(rows[0]["tb_activity"])
tops = {L: max(r["tb_activity"][L] for r in rows) or 1.0 for L in lasers}
for r in rows:
    r["gpaw_relative"] = r["gpaw_activity"] / top
    r["tb_relative"] = {L: r["tb_activity"][L] / tops[L] for L in lasers}


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0] * len(values)
    for rank, i in enumerate(order):
        out[i] = rank
    return out


summary = {}
if len(rows) > 2:
    import statistics
    g = ranks([r["gpaw_relative"] for r in rows])
    for L in lasers:
        t = ranks([r["tb_relative"][L] for r in rows])
        summary[L] = {"spearman": statistics.correlation(g, t)}
out = {"rows": rows, "spearman_by_laser": summary}
(HERE / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"{'modo':>5} {'cm-1':>6} {'tipo':16} {'GPAW':>6} " + " ".join(f"tb@{L:>5}" for L in lasers))
for r in rows:
    print(f"{r['mode']:5d} {r['frequency_cm1']:6.0f} {r['kind']:16} {r['gpaw_relative']:6.2f} "
          + " ".join(f"{r['tb_relative'][L]:8.2f}" for L in lasers))
print(json.dumps(summary, indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
colors = ["#2a78d6", "#eb6834", "#1baf7a"]
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(len(rows))
w = 0.8 / (1 + len(lasers))
ax.bar([i - 0.4 + w / 2 for i in x], [r["gpaw_relative"] for r in rows], w, color="#0b0b0b",
       label="GPAW estático")
for k, L in enumerate(lasers):
    ax.bar([i - 0.4 + w * (k + 1.5) for i in x], [r["tb_relative"][L] for r in rows], w,
           color=colors[k % 3], label=f"tbkit {L} eV")
ax.set_xticks(list(x), [f"{r['frequency_cm1']:.0f}" for r in rows])
ax.set_xlabel("modo (cm⁻¹)")
ax.set_ylabel("actividad en el plano (relativa)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "compare.png", dpi=150)
