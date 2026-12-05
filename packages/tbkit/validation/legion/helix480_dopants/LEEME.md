# Hélice de 480 C dopada: referencia GPAW (L3)

**Estado (2026-12-05): listo para correr.**

Siete sitios relajados por tbkit (xu_chn + SCC, k 2, solo los átomos a menos de 6 Å del
dopante; el resto en la hélice pristine de tbkit, la misma de `../helix480`). Un SCF con
fuerzas por sitio, mismos ajustes que `../helix480` (LCAO dzp, PBE, h 0.2 Å, k 1×1×4).

| orden | sitio | motivo | fórmula |
|---|---|---|---|
| 1 | g024 | N grafítico | C479N |
| 2 | a031_h037 | amina (NH2 + H en la pared) | C480H3N |
| 3 | p037_038 | piridínico (4 N en una divacancia) | C474N4 |
| 4 | g027 | N grafítico | C479N |
| 5 | a037_h031 | amina | C480H3N |
| 6 | p026_113 | piridínico | C474N4 |
| 7 | g017 | N grafítico | C479N |

Los tres primeros son el mejor sitio de cada motivo según tbkit; los siguientes dan el orden
dentro de cada motivo. El pirrólico no está: con xu_chn la vacancia se cierra y el N queda
tetracoordinado; está pendiente de decidir cómo tratarlo.

```bash
NP=2 bash run_all.sh     # en orden, uno a la vez; se reanuda
python compare.py        # en cualquier momento: compare.json
```

- Memoria y tiempo como `../helix480`: ~19 GB con NP=2 (OMP 2), ~6-7 h por sitio (SCF +
  fuerzas). Los siete, ~2 días. Con 31 GB no caben dos a la vez.
- Se reanuda igual que `../helix480`: `ground.gpw` y `scf.json` al acabar el SCF; si las
  fuerzas fallan, rerun solo repite las fuerzas. Un sitio con `ground.json` se salta.
- Si GPAW se lanza sin `gpaw python`: `RUN="mpiexec -n 2 python3" bash run_all.sh`.

## Qué se compara

- El orden de sitios dentro de cada motivo: ΔE de GPAW frente a ΔE de tbkit (`tb.json`).
  Las fórmulas difieren entre motivos, así que no se comparan energías entre motivos.
- Las fuerzas de PBE cerca del dopante (< 6 Å) frente a las de lejos: en la hélice sin
  dopar PBE ya da 0.78 eV/Å rms en la geometría de tbkit, así que lo que importa es si el
  dopante añade fuerzas propias por encima de ese fondo.
- El gap (en los sitios con número impar de electrones, el N grafítico, es la separación
  alrededor del nivel de Fermi, no un gap).

Sube `compare.json` y los `ground.json` de cada sitio (sin los `.gpw`).
