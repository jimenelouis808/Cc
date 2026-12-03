#!/bin/bash
# las tres coils una tras otra; NP=8 bash run_all.sh para 8 procesos
set -e
cd "$(dirname "$0")"
bash pristine/run.sh
bash N/run.sh
bash amine/run.sh
python compare.py
