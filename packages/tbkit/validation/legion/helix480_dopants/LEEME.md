# Hélice de 480 C dopada: referencia GPAW (L3)

**Estado (2026-12-05): listo para correr.**

Nueve sitios relajados por tbkit (xu_chn + SCC, k 2, solo los átomos a menos de 6 Å del
dopante; el resto en la hélice pristine de tbkit, la misma de `../helix480`). Un SCF con
fuerzas por sitio, mismos ajustes que `../helix480` (LCAO dzp, PBE, h 0.2 Å, k 1×1×4).

| orden | sitio | motivo | fórmula |
|---|---|---|---|
| 1 | g024 | N grafítico | C479N |
| 2 | a031_h037 | amina (NH2 + H en la pared) | C480H3N |
| 3 | p037_038 | piridínico (4 N en una divacancia) | C474N4 |
| 4 | q029_034_030 | N en el pentágono de una vacancia reconstruida (sin H) | C478N |
| 5 | g027 | N grafítico | C479N |
| 6 | a037_h031 | amina | C480H3N |
| 7 | p026_113 | piridínico | C474N4 |
| 8 | q028_027_023 | N en pentágono (dos pentágonos y un octágono) | C478N |
| 9 | g017 | N grafítico | C479N |

Los cuatro primeros son el mejor sitio de cada motivo según tbkit; los siguientes dan el orden
dentro de cada motivo. El pirrólico con N–H no está: con xu_chn la vacancia se cierra y el N
queda tetracoordinado. En su lugar va el N en un pentágono de una vacancia reconstruida
(sin H, número impar de electrones como el grafítico): q029_034_030 queda 0.99 eV por
debajo de q028_027_023 en tbkit. GPAW dirá si el orden se mantiene y, con las fuerzas
cerca del N, si la reconstrucción es estable en PBE.

```bash
NP=2 bash run_all.sh     # en orden, uno a la vez; se reanuda
python compare.py        # en cualquier momento: compare.json
```

- Memoria y tiempo como `../helix480`: ~19 GB con NP=2 (OMP 2), ~6-7 h por sitio (SCF +
  fuerzas). Los nueve, ~2.5 días; los cuatro primeros (uno por motivo), ~1 día. Con 31 GB no caben dos a la vez.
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
