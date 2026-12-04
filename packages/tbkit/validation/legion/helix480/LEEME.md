# Hélice de 480 C: referencia GPAW (L1 y L2)

Escrito por `python -m tbkit.recipes.helix_study gpaw-inputs`. `structure.extxyz` es la hélice del archivo (relajada antes con Xu, sin cargas) simetrizada al tornillo de orden 10 (átomos movidos ≤ 0.09 Å), período 8.219 Å. `tb_electronic.json` es tbkit (xu_chn + SCC) en esta misma geometría, así que la comparación de bandas es directa; las fuerzas de PBE aquí miden la distancia de esta geometría a un mínimo PBE, no la de la relajación final de tbkit.

```bash
NP=8 bash run.sh        # SCF (energía, fuerzas, gap) y bandas Γ→Z
python compare.py       # tbkit frente a GPAW: compare.json y compare.png
```

- `NP`: procesos MPI (núcleos físicos). Si GPAW se lanza sin `gpaw python`:
  `RUN="mpiexec -n 8 python3" bash run.sh`.
- Se reanuda: cada paso deja su JSON y se salta si ya existe. Para pausar, Ctrl-C; el paso
  en curso se repite entero.
- Memoria: LCAO dzp con 480 C es del orden de 5-10 GB; tiempo, del orden de horas por SCF
  con 8 núcleos (no medido aún en la laptop: anota el tiempo de `ground.txt`).
- Qué medir: las fuerzas de PBE en la geometría de tbkit (cuánto se aleja de un mínimo PBE)
  y el gap y las bandas cerca de E_F (sobre ellas descansa el Raman resonante).

Manda `compare.json`, `compare.png` y `ground.json` (sin el `.gpw`).
