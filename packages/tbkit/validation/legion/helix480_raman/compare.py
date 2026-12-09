"""α estático de GPAW frente a tbkit a lo largo de los modos elegidos de cada dopante (L5).
Usa los modos completos (los seis dipolos) y escribe compare.json.

α_ij = (μ_i(E_j) − μ_i(0)) / E · 14.3996 (Å³, con μ en e·Å y E en V/Å); xy es la media de
μ_x(E_y) y μ_y(E_x). dα/dQ = (α(+s) − α(−s)) / 2s, en Å²/amu^½ como tbkit.
Comparación directa: tbkit estático (ω = 0, mismo modo y mismo desplazamiento) frente a GPAW
componente a componente. El tensor resonante de tbkit (los láseres) va al lado como contexto:
GPAW no da la resonancia, solo si el modo es activo y cuánto en el límite estático.
"""
import json
from pathlib import Path

# --- Datos y unidades --------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
K = 14.3996
FIELD = 0.005


def alpha(d, geom):
    # Tensor α en el plano a partir de los tres dipolos de una geometría.
    if not all(f"{geom}_{t}" in d for t in ("0", "x", "y")):
        return None
    mx = [(d[f"{geom}_x"][i] - d[f"{geom}_0"][i]) / FIELD * K for i in (0, 1)]
    my = [(d[f"{geom}_y"][i] - d[f"{geom}_0"][i]) / FIELD * K for i in (0, 1)]
    return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}


def activity(t):
    return sum(abs(t[c]) ** 2 for c in ("xx", "yy")) + 2 * abs(t["xy"]) ** 2


# --- Por dopante y modo: dα/dQ de GPAW y de tbkit -----------------------------------------
rows = []
for info_path in sorted(HERE.glob("*/modes.json")):
    name = info_path.parent.name
    for m in json.loads(info_path.read_text())["modes"]:
        path = info_path.parent / f"mode_{m['mode']:04d}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        plus, minus = alpha(d, "p"), alpha(d, "m")
        if plus is None or minus is None:
            continue
        s = m["step_Q"]
        g = {c: (plus[c] - minus[c]) / (2 * s) for c in plus}
        row = {"dopant": name, "mode": m["mode"], "frequency_cm1": m["frequency_cm1"],
               "kind": m["kind"], "gpaw_dalpha_dQ": g, "gpaw_activity": activity(g),
               "alpha_plus_A3": plus}
        if "tb_static_dalpha_dQ" in m:
            t = m["tb_static_dalpha_dQ"]
            row["tb_static_dalpha_dQ"] = t
            row["tb_static_activity"] = activity(t)
            row["tb_over_gpaw_activity"] = activity(t) / activity(g) if activity(g) else None
        row["tb_resonant_activity_relative"] = m["tb_activity_relative"]
        rows.append(row)

# --- Salida: compare.json y tabla en pantalla ----------------------------------------------
(HERE / "compare.json").write_text(json.dumps({"rows": rows}, indent=1, ensure_ascii=False))
if not rows:
    raise SystemExit("aún no hay modos completos")
print(f"{'dopante':14s} {'modo':>5} {'cm-1':>6} {'tipo':22s} {'A GPAW':>9} {'A tbkit':>9} {'tb/GPAW':>8}")
for r in rows:
    tb = r.get("tb_static_activity")
    ratio = r.get("tb_over_gpaw_activity")
    print(f"{r['dopant']:14s} {r['mode']:5d} {r['frequency_cm1']:6.0f} {r['kind']:22s} "
          f"{r['gpaw_activity']:9.3g} {tb if tb is not None else float('nan'):9.3g} "
          f"{ratio if ratio is not None else float('nan'):8.2f}")
