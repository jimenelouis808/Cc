# Hélice de 480 dopada: XPS por ΔSCF con GPAW (L4)

**Estado (2026-12-07): listo para correr, después de L3** (`../helix480_dopants`): con
31 GB no caben los dos a la vez.

Escrito por `out/helix480/legion_l4_l5.py l4`. Cinco estructuras con la geometría de tbkit
(la misma de L3 y del XPS de tbkit, `out/helix480/xps`): pristine, N grafítico g024, amina
a031_h037, piridínico p037_038 y N en pentágono q029_034_030. Diez huecos 1s, en orden:

| bloque | sitios | tbkit (eV) |
|---|---|---|
| 1. N 1s | g024 N24 (referencia), amina N480, q029 N33, piridínico N31 y N40 | 0, −0.16, −0.70, −2.24, −2.11 |
| 2. C 1s | pristine C2 (referencia) y C38, q029 C29 (sp³), amina C31, piridínico C27 | 0, −0.33, +0.80, +0.63, −0.45 |

**Piridínico corregido (2026-12-09).** xu_chn colapsa la divacancia 4N de p037_038 (N33–N40
1.97 Å, N40–C37 1.90 Å); GPAW PBE la reabre (2.64 y 2.21 Å; en L3 las fuerzas PBE sobre la
geometría de tbkit llegaban a 8 eV/Å). `p037_038/structure.extxyz` es ahora la hélice de
tbkit con los 31 átomos del centro relajados con GPAW PBE en un fragmento C82H16N4
(`out/helix480/piridinico_fragmento`): no es un mínimo PBE de la hélice entera, pero quita
el colapso. Los valores de tbkit de la tabla son su XPS sobre esa geometría; los de la
geometría de tbkit quedan en `sites.json` (`tb_shift_geometria_tbkit_eV`). Si ya había
resultados de p037_038, la huella de la geometría hace que se repitan.

```bash
PY=~/gpaw-env/bin/python NP=2 nohup bash run_all.sh > todas.log 2>&1 &
python compare.py        # en cualquier momento: compare.json
```

- LCAO dzp, PBE, h 0.2 Å, k (1,1,2), Fermi-Dirac 0.05 eV: los ajustes del ΔSCF de la coil
  (`../xps_coil204`). La celda cargada se hace periódica en las tres direcciones; el hueco
  se repite cada 8.219 Å a lo largo del eje, igual que en tbkit, así que solo cuentan las
  diferencias entre sitios (mismas celdas en todas las estructuras).
- `PY`: el python del entorno de GPAW, para generar los setups con hueco (`gpaw dataset`,
  una vez, sin MPI). Si GPAW se lanza sin `gpaw python`: `RUN="mpiexec -n 2 python3"`.
- Tiempo, estimado de L1 (k 4: ~13 min por iteración, ~19 GB): con k 2, ~10 GB y unas
  3-4 h por cálculo. Bloque 1 (4 bases + 5 huecos) ~1.3 días; bloque 2 (1 base + 5
  huecos) ~1 día más.
- Se reanuda: cada resultado lleva la huella de su geometría y se salta si ya está; uno
  cortado se repite desde su inicio.

## Qué se compara

El orden y la separación de los N 1s entre motivos (lo que se usa para asignar picos de
espectros XPS reales: piridínico ~398.5, pirrólico/amina ~400, grafítico ~401 eV), y el
C 1s del C sp³ de q029 y de los C unidos a N frente a la pristine. tbkit no tiene
calibración de N 1s en xu_chn: esta es la primera comparación en la hélice.

Sube `compare.json`, `sites.json` y los `ground.json`/`site_*.json` de cada carpeta (sin
`.gpw` ni setups).
