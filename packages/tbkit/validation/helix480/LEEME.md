# Hélice armchair de 480 átomos con N: resultados para la publicación

Esta carpeta guarda los resultados de tbkit de la hélice de 480 átomos, pristine y con cuatro
motivos de N, junto con su contraste con DFT y los scripts que los produjeron. Es una copia fija de
lo que se generó en `out/helix480/`, que no está en git.

- **Métodos:** `METODOS.md` (español) y `METHODS.md` (inglés), con todos los ajustes, criterios y
  errores declarados.
- **Resultados:** `REPORTE.md` (español) y `REPORT.md` (inglés), con lo terminado y la validación
  que ya llegó de la Legion.
- **Cálculos de GPAW de la Legion:** están en `../legion/`:
  - `helix480`: L1, pristine;
  - `helix480_dopants`: L3, dopantes;
  - `helix480_xps`: L4, XPS por ΔSCF;
  - `helix480_raman`: L5, Raman por campo finito.

## Contenido

| Carpeta / archivo | Qué es | De dónde sale |
|---|---|---|
| `estructuras/pristine_relaxed.extxyz` | hélice pristine relajada con el tornillo C₁₀ (xu_chn+SCC) | `tbkit.recipes.helix_study relax` |
| `estructuras/<sitio>_relaxed.extxyz` | g024, a031_h037, p037_038 y q029_034_030 relajados (6 Å libres) | `scripts/relax_picks.sh`, `relax_pentagon.sh` |
| `estructuras/p037_038_pbe.extxyz` | piridínico con el centro corregido por PBE (fragmento) | `scripts/incrustar_piridinico.py` |
| `pristine/relax.json` | energía, pasos y desviación del tornillo | `helix_study relax` |
| `pristine/electronic_relaxed.json` | bandas Γ–Z y gap | `helix_study electronic` |
| `pristine/modes_m.json` | 1440 frecuencias y su número cuántico de tornillo m | `helix_study symmetry` |
| `pristine/raman_full.json` | Raman resonante de los 335 modos > 900 cm⁻¹ con \|m\| ≤ 2 | `helix_study raman` |
| `pristine/ir.json` | intensidades IR (km/mol) | `helix_study born` + `infrared.mode_intensities` |
| `cribado/` | órbitas, candidatos rechazados, prefiltro y relajaciones por motivo | `scripts/constructores/`, `prefilter*.sh`, `relax_*.sh` |
| `dopados/hessiana/*_region.json` | átomos con filas propias en la hessiana incrustada | `scripts/hessiana_local.py` |
| `dopados/espectros/<dopante>/` | selección de modos (`seleccion.json`) y picos, modos locales y totales (`espectros.json`) | `scripts/espectros.py` |
| `dopados/comparativa.json` | gaps, totales Raman/IR relativos a la pristine y bandas propias | `scripts/comparativa.py` |
| `dopados/spectra_broadened.csv` | curvas ensanchadas, una columna por estructura y espectro (para Origin, Excel, etc.) | `scripts/comparativa.py` |
| `dopados/spectra_lines.csv` | líneas sin ensanchar (frecuencia, actividad o intensidad) | `scripts/comparativa.py` |
| `dopados/origen_modos.json`, `mode_origin.csv` | clase de cada modo (dopante, pentágonos, heptágonos, repartido) y fracción de la actividad | `scripts/origen_modos.py 0.9385` |
| `dopados/robustez_5_7.json` | peso de la actividad Raman en pentágonos, heptágonos y hexágonos (hélice y coil 204), sin umbral y con tres umbrales | `scripts/robustez_5_7.py` |
| `dopados/electronica_resumen.json` | gap y peso sobre N de los estados a menos de 1 eV de E_F | `scripts/electronica.py` |
| `xps/xps.json`, `xps/report.txt` | C 1s y N 1s de tbkit (método del hueco) de todos los sitios | `scripts/xps_helix.py` |
| `xps_calibrado/` | **solo referencia**: XPS de tbkit calibrado contra GPAW (ajuste en moléculas, prueba en la hélice); no sustituye nada | `scripts/xps_calibracion.py`, `figura_xps_calibrado.py` |
| `l5_campo/` | L5: α y ∂α/∂Q de tbkit por campo finito en la caja 3D (diagnóstico; predicciones a ciegas de la Ronda 2) | `scripts/l5_campo_tbkit.py` |
| `l5_hilo/` | L5 con bordes abiertos: α y ∂α/∂Q con solo cargas y con todos los canales apantallados, frente a GPAW | `scripts/l5_hilo_tbkit.py` |
| `ir_hilo/` | IR con cargas de Born de bordes abiertos frente a las de la caja, por estructura | `scripts/ir_hilo.py` |
| `calibracion_G/` | G del grafeno con tbkit (k 24–128) y GPAW, y factores de escala | `scripts/grafeno_G.py` |
| `fragmento_amina/` | fragmento C–NH₂: geometría, fuerzas y modos con tbkit y PBE | `scripts/fragmento_amina.py` |
| `fragmento_piridinico/` | fragmento N₄V₂: geometrías, fuerzas y XPS sobre la geometría corregida | `scripts/fragmento_piridinico.py`, `incrustar_piridinico.py` |
| `figuras/` | comparativa Raman/IR, origen de modos por láser, XPS de GPAW ΔSCF con tbkit (`xps_tbkit`) y solo GPAW (`xps_gpaw`), en español e inglés | `scripts/comparativa.py`, `origen_modos.py`, `figura_xps.py` |

## Lo que no está y por qué

- **Hessianas (`.npy`, 16 MB cada una), tensores Raman por modo y fuerzas por desplazamiento.** Se
  regeneran con los scripts, porque cada paso es reanudable. Siguen en `out/helix480/` mientras el
  disco exista.
- **Cálculos de GPAW pesados (`.gpw`, trayectorias).** Solo se guardan los resúmenes.

## Scripts

`scripts/` es el registro de lo que corrió, tal cual:
- Se ejecutan desde `packages/tbkit` y leen o escriben en `out/helix480/`.
- `scripts/constructores/` se ejecuta desde `packages/nanocarbon_lab`: construye los candidatos con
  esa paquetería y los pasa a tbkit como archivos extxyz.
- La línea `# ruff: noqa` al principio de algunos solo silencia el estilo; el código no se tocó.

## Avisos para leer los resultados

- **Frecuencias sin escalar.** Son las del modelo. Las figuras llevan un eje superior escalado con la
  G del grafeno (×0.9385, experimento/tbkit); los CSV no.
- **El piridínico (†) es un límite del modelo.** `xu_chn` colapsa la divacancia: N···N 1.97 Å, frente
  a 2.64 Å en PBE. Sus espectros se calcularon sobre esa geometría. Su XPS de tbkit está recalculado
  sobre la geometría corregida.
- **XPS sin calibrar.** Solo cuentan el orden y la separación entre sitios: C 1s frente a la media de
  la pristine y N 1s frente a g024.
