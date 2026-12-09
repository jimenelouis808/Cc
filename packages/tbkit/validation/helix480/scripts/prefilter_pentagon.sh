#!/bin/bash
# Prefiltro sin SCC de los candidatos N-en-pentágono (pirrólico, opción a), en 4 partes.
cd /home/user/Cc/packages/tbkit
part=$1
OMP_NUM_THREADS=1 /home/user/Cc/.venv/bin/python - "$part" <<'PY'
import sys
from pathlib import Path
from tbkit.recipes import structure_screening as ss
from tbkit.gui.actions import load_model
part = int(sys.argv[1])
work = Path("out/helix480/screen/pentagon_n_tb"); work.mkdir(exist_ok=True)
model = load_model("xu_chn")
for k, p in enumerate(sorted(Path("out/helix480/screen/pentagon_n").glob("*.extxyz"))):
    if k % 4 == part:
        ss.single_point(p, model, work, 2, 0.05, scc=False)
PY
touch out/helix480/screen/pentagon_n_tb/part_$part.done
