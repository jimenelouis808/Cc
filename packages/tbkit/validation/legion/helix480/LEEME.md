# Hélice de 480 C: referencia GPAW (L1 y L2)

Escrito por `python -m tbkit.recipes.helix_study gpaw-inputs`. `structure.extxyz` es la hélice del archivo (relajada antes con Xu, sin cargas) simetrizada al tornillo de orden 10 (átomos movidos ≤ 0.09 Å), período 8.219 Å. `tb_electronic.json` es tbkit (xu_chn + SCC) en esta misma geometría, así que la comparación de bandas es directa; las fuerzas de PBE aquí miden la distancia de esta geometría a un mínimo PBE, no la de la relajación final de tbkit.

```bash
NP=2 bash run.sh        # SCF (energía, fuerzas, gap) y bandas Γ→Z
python compare.py       # tbkit frente a GPAW: compare.json y compare.png
```

- `NP`: procesos MPI. En la Legion (4 núcleos físicos, 31 GB) usa `NP=2` con
  `OMP_NUM_THREADS=2` (lo que pone `run.sh`): con `NP=4` las fuerzas se quedan sin memoria.
  Si GPAW se lanza sin `gpaw python`: `RUN="mpiexec -n 2 python3" bash run.sh`.
- Medido en la Legion (8.219 Å, k 1×1×4, NP=2): ~9.4 GB por proceso (~19 GB en total) en el
  SCF; 27 iteraciones en ~6 h (~13 min cada una) y ~37 min de fuerzas.
- Se reanuda: `ground.gpw` y `scf.json` se escriben justo al terminar el SCF, antes de las
  fuerzas; si las fuerzas fallan, rerun lee el SCF y solo calcula las fuerzas. Las bandas
  van de `KCHUNK` puntos k en `KCHUNK` (2 por omisión, ~12 GB por proceso, ~14 min por
  trozo) y cada trozo deja `bands_part_XX.json`. Ctrl-C repite solo el paso en curso.
- Qué medir: las fuerzas de PBE en la geometría de tbkit (cuánto se aleja de un mínimo PBE)
  y el gap y las bandas cerca de E_F (sobre ellas descansa el Raman resonante).

Manda `compare.json`, `compare.png` y `ground.json` (sin el `.gpw`).
