#!/bin/bash
# SCC relaxation (xu_chn, k 2, free radius 6 Å) of the prefilter's best per motif, in order
# of the motif lists interleaved, so every motif gets its best one first. Resumable.
cd /home/user/Cc/packages/tbkit
OMP_NUM_THREADS=${OMP:-1} /home/user/Cc/.venv/bin/python - "$@" <<'PY'
import json, sys
from pathlib import Path
from tbkit.recipes import structure_screening as ss
from tbkit.gui.actions import load_model
ss.MAX_STEPS = 300
ss.OPTIMIZER = "precon"
picks = json.loads(Path("out/helix480/screen/picks.json").read_text())
order = [(m, picks[m][k]) for k in range(4) for m in ("graphitic", "amine", "pyridinic", "pyrrolic") if k < len(picks[m])]
part, n = (int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0/1").split("/"))
model = load_model("xu_chn")
for idx, (m, name) in enumerate(order):
    if idx % n != part: continue
    work = Path(f"out/helix480/screen/{m}_relax"); work.mkdir(exist_ok=True)
    row = ss.relax_one(Path(f"out/helix480/screen/{m}/{name}.extxyz"), model, work, 2, 0.05, 0.03, 480, 6.0)
    print(m, name, round(row["energy_eV"], 3), row["converged"], row["steps"], flush=True)
PY
touch out/helix480/screen/relax_picks.done
