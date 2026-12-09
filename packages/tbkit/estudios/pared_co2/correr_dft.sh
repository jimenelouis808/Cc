#!/usr/bin/env bash
# DFT charge check of every fragment, in order (each resumes from its dft/<name>.chk).
# PySCF lives in its own environment, not in the workspace (it is not a tbkit dependency):
#   python -m venv pyscf-env && pyscf-env/bin/pip install -r requisitos_pyscf.txt
# then: PYSCF_PY=pyscf-env/bin/python ./correr_dft.sh
# Afterwards: $PYSCF_PY ajuste_local.py NAME ... \
#   --extra ../../../carbonforge/cribado_CO2/pared/cargas_tabla_fragmentos.json
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYSCF_PY:-python}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} "$PY" dft_cargas.py \
  GoldbergP_Npir_668_p67 C168_Npir_667_p81 C168_limpia GoldbergP_limpia \
  C168_OH_667_p81 GoldbergP_OH_668_p67 C168_B_667_p01 GoldbergP_B_668_p67 \
  GoldbergP_epoxi_e68_p67_p67 C168_epoxi_e67_p15_p81 C168_COOH_667_p81 GoldbergP_COOH_668_p67 \
  >> dft_cargas.log 2>&1
