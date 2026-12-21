# L5, fase 3: criterios de éxito fijados antes de ver más resultados

Escrito el 21-dic-2026, antes de la Ronda 3 de GPAW y del pentágono 1378 de la Ronda 2. Lo que
aquí se fija no se cambia después de ver los números; si se cambia, se dice en el artículo con la
fecha y el motivo.

## Qué se valida y qué no

- Se valida la **respuesta estática en el plano** perpendicular al eje, ∂α/∂Q (xx, yy, xy), de
  tbkit frente a **PBE/LCAO-dzp** (GPAW), a lo largo de **vectores de modo de tbkit**.
- No se valida: el espectro Raman (las frecuencias y los vectores son los de tbkit, no los de
  PBE; en la geometría de tbkit PBE tiene fuerzas de 1.6–3 eV/Å cerca del dopante), la componente
  a lo largo del eje (zz) ni la respuesta resonante (el experimento es a 1.96–2.54 eV; L5 es ω = 0).
- PBE subestima el gap y sobreestima α: la referencia es "PBE/dzp", no la verdad. La parte de la
  discrepancia que es de la base se mide en los fragmentos (F3-2: dzp frente a FD y tzp).

## Conjuntos

- **Desarrollo** (vistos al decidir el modelo; se reportan aparte): Ronda 1 (amina 1259,
  grafítico 955, pentágono 1252) y Ronda 2 (amina 1388, grafítico 1252). La versión de tbkit con
  bordes abiertos se hizo después de ver estos resultados de GPAW. No se ajustó ningún parámetro.
- **Prueba** (predicción de tbkit commiteada, con el SHA-256 de las geometrías, antes de que GPAW
  calcule): pentágono 1378 de la Ronda 2 (bordes abiertos, commit feafc77) y los tres modos de la
  Ronda 3 (`l5_hilo/` y `prediccion_ronda3.json`). Modelo fijo: `xu_chn`, `polarizability_wire`
  completo, k = 2, kT = 0.05 eV, campo 0.005 V/Å.

## Barra de error de GPAW (F3-1)

- σ de cada componente = la mayor de |Δ| entre ±s y ±2s, y entre el campo de 0.005 y el de
  0.0025 V/Å (escalada a ∂α/∂Q). Un componente de GPAW con |∂α/∂Q| < 3σ cuenta como cero.
- Si F3-3 (5 Å más de vacío) cambia ∂α/∂Q más que σ, ese cambio se suma a σ en cuadratura.

## Criterios (sobre los modos de prueba, y por separado sobre los de desarrollo)

Actividad en el plano: A = xx² + yy² + 2·xy² (de ∂α/∂Q). Un modo es activo si su A de GPAW es al
menos 0.05 veces la mayor A de GPAW entre los modos del mismo conjunto.

1. **Signo:** xx e yy con el signo de GPAW en al menos el 90 % de los modos activos (componentes
   de GPAW indistinguibles de cero, por la regla de 3σ, no cuentan).
2. **Tamaño:** |ln(A_tbkit/A_GPAW)| < ln 2 (factor 2 en actividad, la propuesta de la Legión) en
   al menos dos tercios de los modos activos.
3. **Sin bandas falsas:** ningún modo con A_tbkit > 0.3 veces la mayor A de tbkit y A_GPAW < 0.05
   veces la mayor de GPAW.

Con 6–9 modos no se dan r ni RMS globales: cada componente se reporta con log(tbkit/GPAW) y se
cuentan los signos. Estado en desarrollo (bordes abiertos, completo), para que conste antes de
la prueba: A_tbkit/A_GPAW = 0.85 (amina 1259), 0.61 (grafítico 955), 0.34 (grafítico 1252), 0.12
(pentágono 1252); amina 1388 activa en tbkit e inactiva en GPAW. Criterio 1: se cumple (4 de 4).
Criterio 2: falla (2 de 4). Criterio 3: falla (amina 1388). Es decir, hoy tbkit no pasa en
desarrollo; la prueba dirá si eso se mantiene en modos no vistos.
