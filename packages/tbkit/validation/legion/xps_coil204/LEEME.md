# XPS de la coil 204 con GPAW (ΔSCF): validación de tbkit

Escrito por `python -m tbkit.recipes.coil_xps gpaw-inputs`. Tres carpetas, una por coil
(sin dopar, N grafítico, amina), con la geometría relajada por tbkit (`structure.extxyz`):
la misma geometría en los dos métodos, así que la comparación mide solo la parte electrónica.

Sitios: pristine 9, N 10, amine 10 (29 cálculos ΔSCF más un estado base por coil). Por entorno de
anillos (pentágono, heptágono, 5 y 7, solo hexágonos) van el sitio más alto, la mediana y
el más bajo según tbkit, y todos los átomos que no son C ni H.

## Estado (2026-12-05)

- **pristine y N: listo para correr.** Su geometría no cambió desde fdef9e0 (12-03); los
  resultados viejos de estas dos siguen siendo válidos si quedaron (la huella lo comprueba).
- **amine: en espera.** Su reconstrucción quedó aparcada cuando el trabajo pasó a la hélice
  de 480 átomos; `amine/run.sh` sale sin hacer nada. `run_all.sh` corre las otras dos.
- Laptop de 4 núcleos y 31 GB: mejor dos trabajos con `NP=2` a la vez (`NP=2 bash
  pristine/run.sh` y `NP=2 bash N/run.sh`, ~4 GB cada uno) que uno con `NP=8`.

## Correr

```bash
NP=8 bash run_all.sh            # o una coil:  NP=8 bash pristine/run.sh
python compare.py               # en cualquier momento; usa lo que ya terminó
```

- `NP`: procesos MPI por cálculo (los núcleos físicos de la laptop). Si tu GPAW se lanza
  sin `gpaw python`: `RUN="mpiexec -n 8 python3" bash run_all.sh`.
- Se reanuda: cada sitio deja `site_XXXX.json` y se salta si ya existe con la misma
  geometría. Cada resultado lleva una huella de `structure.extxyz` (`geometry.json`): si un
  `git pull` cambia la geometría, los resultados viejos pasan a `superseded/` y se
  recalculan; nunca se mezclan dos geometrías.
- Pausar: Ctrl-C (o matar el `mpiexec`). El cálculo en curso se pierde y se repite entero;
  los terminados quedan. Reanudar, aquí o en otra máquina: copia la carpeta completa
  (`setups/` incluida, o se regenera) y vuelve a correr `run.sh` o `run_all.sh`.
- El primer paso genera en `setups/` el setup C (y N) con hueco 1s y su base dzp
  (`gpaw dataset --core-hole=1s,1.0`, `gpaw basis`), sin MPI.
- Memoria: unos 4 GB por cálculo con 204 átomos. Tiempo: del orden de 10-30 min por
  SCF con 8 núcleos; el total, una noche.

## Qué se compara

LCAO dzp, PBE, h 0.2 Å, k (1,1,2), Fermi-Dirac 0.05 eV. Validado antes contra ΔSCF en
FD: CO, C2H2 y C2H6 respecto a CH4 dentro de 0.17, 0.04 y 0.01 eV.

La celda cargada es periódica: el hueco se repite cada 15 Å y GPAW neutraliza con un
fondo; eso suma la misma constante a cada sitio, así que solo valen las diferencias.
`compare.py` toma ambas columnas (GPAW y tbkit) respecto al mismo C de la coil sin dopar
y da rms, error máximo y correlación por elemento; N 1s se compara solo entre sitios N.
Devuelve `compare.json` y `compare.png`. Manda esos dos archivos (y si quieres los
`report.json`) para agregarlos a docs/GRAFICOS.md.
