#!/bin/bash
# Relajación SCC (xu_chn, k 2, radio libre 6 Å) de un candidato N-en-pentágono. Reanudable.
cd /home/user/Cc/packages/tbkit
name=$1
OMP_NUM_THREADS=1 /home/user/Cc/.venv/bin/python - "$name" <<'PY'
import sys
from pathlib import Path
from tbkit.recipes import structure_screening as ss
from tbkit.gui.actions import load_model
ss.MAX_STEPS = 300
ss.OPTIMIZER = "precon"
name = sys.argv[1]
work = Path("out/helix480/screen/pentagon_n_relax"); work.mkdir(exist_ok=True)
row = ss.relax_one(Path(f"out/helix480/screen/pentagon_n/{name}.extxyz"), load_model("xu_chn"),
                   work, 2, 0.05, 0.03, 479, 6.0)
print(name, round(row["energy_eV"], 3), row["converged"], row["steps"], flush=True)
PY
touch out/helix480/screen/pentagon_n_relax/$name.done
