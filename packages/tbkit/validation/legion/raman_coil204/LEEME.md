# Raman de la coil 204 con GPAW (campo finito): validación de tbkit

Escrito por `python -m tbkit.recipes.coil_raman_check gpaw-inputs`. 7 modos de la coil
pristine: 5 intensos en el espectro de tbkit y 2 débiles de control. Cada modo
tiene dos geometrías (`mode_K_p`, `mode_K_m`: x₀ ± s·L) y en cada una tres SCF (sin campo,
campo en x, campo en y): 42 cálculos de 204 átomos.

## Estado (2026-12-05)

**Listo para correr.** Los modos se generaron (3d2f012) sobre la coil pristine de fdef9e0,
que es la misma de `xps_coil204/pristine`: las correcciones de geometría posteriores
tocaron solo la amina. En la laptop de 4 núcleos: `NP=2`, o dos copias de `run.sh` con
modos distintos (cada modo son dos líneas).

## Correr

```bash
NP=8 bash run.sh                 # o RUN="mpiexec -n 8 python3" bash run.sh
python compare.py                # en cualquier momento; usa los modos completos
```

Se reanuda: cada geometría guarda sus dipolos en `mode_K_p.json` al terminar cada SCF.
Tiempo: del orden de 20-40 min por SCF con 8 núcleos (k 1×1×4); es una estimación, no lo
medí con 204 átomos. Si es demasiado, borra líneas de `run.sh` (cada modo son dos líneas).

## Qué se compara (y qué no)

tbkit no tiene gap en esta coil y su Raman es resonante (láseres 1,96 / 2,33 / 2,54 eV);
PBE le da un gap de 0,22 eV. Aquí GPAW calcula la derivada de la polarizabilidad estática
en el plano (xx, yy, xy) a lo largo de los mismos modos, en la misma geometría. Se compara
qué modos son activos y su orden (Spearman), no valores absolutos ni perfil de resonancia.
zz (a lo largo del eje periódico) necesita fase de Berry y queda fuera en los dos lados.

Manda `compare.json` y `compare.png` para agregarlos a docs/GRAFICOS.md.
