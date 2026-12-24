# XPS de tbkit calibrado contra GPAW: solo referencia

Esta carpeta **no sustituye nada**. Los resultados oficiales siguen siendo:
- GPAW ΔSCF: `../../legion/helix480_xps/compare.json` y `../figuras/xps_gpaw*`;
- tbkit sin calibrar: `../xps/xps.json` y `../figuras/xps_tbkit*`.

Esto es un ejercicio aparte para saber cuánto mejora tbkit si se calibra, y con qué fiabilidad se
podrían usar sus valores en los sitios que GPAW no calculó.

## Qué se hizo

**Modelo de calibración.** tbkit separa cada desplazamiento en estado inicial y relajación. Se
ajustó Δ = a·Δinicial + b·Δrelajación por elemento, por mínimos cuadrados frente a GPAW ΔSCF.

**Datos de ajuste.** Solo moléculas C/H/N de `../../xps_tb_vs_gpaw.json`: 24 sitios C y 6 sitios
N, relativos a CH₄ y NH₃. Los N 1s de `xu_chn` no estaban en ese archivo y se calcularon aquí con
la misma receta (`moleculas_xu_chn.json`).

**Prueba.** Con la hélice (L4), que no entra en el ajuste: 4 N 1s y 4 C 1s.

| | a (inicial) | b (relajación) | Moléculas, RMS sin → con | Hélice, RMS sin → con |
|---|---|---|---|---|
| C 1s | 1.35 | 0.70 | 0.80 → 0.32 eV | 0.66 → 0.53 eV |
| N 1s | 1.20 | 0.65 | 0.98 → 0.45 eV | 0.40 → 0.40 eV |

**Lectura.**
- **N 1s.** La calibración corrige el orden amina / N en pentágono, que tbkit sin calibrar
  invertía: la amina pasa por debajo del N en pentágono, como en GPAW. El RMS en la hélice no
  mejora, porque lleva la amina demasiado lejos (−1.14 eV frente a −0.51 en GPAW). Además, en las
  moléculas la correlación calibrada baja a r = 0.93. Por la regla de tbkit (r ≥ 0.95 y mejora
  fuera del ajuste) **no se adoptaría**.
- **C 1s.** Mejora en la hélice (RMS de 0.66 a 0.53 eV) y en las moléculas sigue con r = 0.96. Por
  la regla de tbkit **sí se adoptaría**. Aun así subestima los C sp³: C29 da +1.15 eV frente a
  +1.99 en GPAW.
- **Correlación en la hélice.** El r de 4 sitios (0.996) no es informativo: lo domina el
  piridínico, que está lejos de los demás.

## Archivos

- `calibracion.json`: los coeficientes, las métricas, los sitios de la hélice con GPAW, tbkit y
  tbkit calibrado, y todos los sitios de tbkit calibrados.
- `moleculas_xu_chn.json`: los N 1s de `xu_chn` en las moléculas.
- `../figuras/xps_calibrado.png` y `xps_calibrado_en.png`: GPAW junto a tbkit calibrado.
- Scripts: `../scripts/xps_calibracion.py` y `../scripts/figura_xps_calibrado.py`.

En el piridínico solo se usan los sitios calculados sobre la geometría corregida por PBE.
