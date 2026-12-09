#!/bin/bash
# Prefiltro barato (sin SCC) de cada motivo; los puntos simples quedan en screen/<motivo>_tb/.
cd /home/user/Cc/packages/tbkit
for m in graphitic pyrrolic amine pyridinic; do
  OMP_NUM_THREADS=1 /home/user/Cc/.venv/bin/python - "$m" <<'PY'
import sys, json
from pathlib import Path
from tbkit.recipes import structure_screening as ss
from tbkit.gui.actions import load_model
m = sys.argv[1]
work = Path(f"out/helix480/screen/{m}_tb"); work.mkdir(exist_ok=True)
model = load_model("xu_chn")
rows = [ss.single_point(p, model, work, 2, 0.05, scc=False)
        for p in sorted(Path(f"out/helix480/screen/{m}").glob("*.extxyz"))]
rows.sort(key=lambda r: r["energy_eV"])
e0 = rows[0]["energy_eV"]
(work / "prefilter.json").write_text(json.dumps([{**r, "rel_eV": r["energy_eV"] - e0} for r in rows], indent=1))
print(m, len(rows), [(r["name"], round(r["energy_eV"] - e0, 3)) for r in rows[:6]], flush=True)
PY
done
echo PREFILTRO HECHO
