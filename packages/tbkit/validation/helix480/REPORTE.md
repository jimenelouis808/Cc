# Reporte de resultados — hélice armchair de 480 átomos dopada con N

**Estado:** 31 de diciembre de 2026.
- Completo con tbkit.
- Validación con DFT:
  - L1 y L3 (geometrías, gaps y energías de los 9 sitios): completas;
  - fragmentos y calibración con el grafeno: completos;
  - L4 (XPS por ΔSCF): completo (5 N 1s y 5 C 1s);
  - L5 (Raman estático) y fase 3 (barras de error, fragmentos, QE, prueba a ciegas): completos;
  - espín del pentágono 1378 con GPAW (±s): completo; el ±s/2 se detuvo (no decidía nada).

Los métodos están en `METODOS.md`; las secciones se citan aquí como §. Las frecuencias son las del
modelo; entre paréntesis va el valor escalado con la banda G del grafeno (×0.9385, §11.4).

---

## Resumen

1. **La hélice pristine es un semiconductor de gap pequeño.**
   - Gap de 0.55 eV con tbkit y de 0.37 eV con PBE.
   - Su Raman resonante depende fuertemente del láser: la banda dominante cambia de
     1539 (1445) cm⁻¹ a 1.96 eV, a 1499 (1407) cm⁻¹ a 2.33 eV y a 1792 (1682) cm⁻¹ a 2.54 eV.
2. **Los pentágonos pesan algo más de lo que les toca en el Raman; los heptágonos, menos.**
   - Sin umbral, la actividad sobre los átomos de pentágono es 1.07–1.16 veces su fracción de
     átomos, y sobre los de heptágono, 0.68–0.93 veces. Lo mismo sale en la coil de 204 átomos
     (1.08–1.18 y 0.80–0.91).
   - Los modos con peso en los pentágonos llevan entre un tercio y la mitad de la actividad en las
     dos espirales.
   - El espectro, sin embargo, no lo «producen» los anillos 5/7: es un espectro de toda la red, con
     los modos de los pentágonos algo favorecidos (§1, prueba de robustez).
3. **El N no crea bandas Raman fuertes nuevas: redistribuye la intensidad.**
   - Las posiciones de los picos cambian menos de 2 cm⁻¹.
   - Lo que cambia son las intensidades relativas.
   - Los modos locales del dopante llevan entre el 9 % (amina) y el 27–33 % (N en pentágono,
     piridínico) de la actividad.
4. **El IR es el que distingue los motivos.**
   - La intensidad IR total crece entre 1.4 y 2.4 veces respecto a la pristine.
   - Cada motivo tiene bandas propias: el N grafítico, un grupo en 1734–1780 cm⁻¹; la amina, el
     N–H en 3298 cm⁻¹ y la tijera NH₂; el N en pentágono, un modo local en 1682 cm⁻¹.
5. **XPS de N 1s, validado con GPAW ΔSCF (L4).**
   - El piridínico está 2.5 eV por debajo del grafítico en PBE (2.2 eV en tbkit). Con el ancla de la
     literatura cae en 398.5–398.6 eV, donde se asigna experimentalmente.
   - Orden en PBE, de mayor a menor energía de enlace: grafítico > N en pentágono (−0.22 eV) >
     amina (−0.51 eV) > piridínico (−2.5 eV). La amina y el N en pentágono quedan a menos de 0.6 eV
     del grafítico en los dos métodos, pero tbkit invierte su orden (amina −0.16, pentágono −0.70).
   - Error de tbkit frente a GPAW: RMS 0.40 eV, mejor que el ~1.2 eV esperado sin calibrar.
6. **Las intensidades Raman de tbkit son semicuantitativas, y fallan en el pentágono** (§11.5–11.6).
   - Con bordes abiertos y kT 0.01, el signo de ∂α/∂Q estático es correcto en los 4 modos activos
     de desarrollo, pero su actividad queda 0.21–0.43 veces la de GPAW (fuera del factor 2).
   - A ciegas no hay bandas falsas en la amina ni en el grafítico; los dos fallos (pentágono 1378 y
     1325) caen donde tbkit pone un nivel vacío a 0.075–0.084 eV del semilleno (0.123 en PBE).
   - El pentágono 1378 es una banda falsa de tbkit (×20 sin espín; con espín, GPAW lo da aún más
     débil: A 5.9 frente a 93, como cota). El Raman se usa por frecuencias y asignación de modos.
7. **El piridínico es un límite del modelo.** `xu_chn` colapsa su divacancia y PBE la reabre
   (§11.3). Sus espectros vibracionales se muestran marcados (†) y no se interpretan.

---

## 1. La hélice pristine

**Estructura.**
- 480 C por celda en 200 hexágonos, 20 pentágonos y 20 heptágonos.
- Simetría de tornillo C₁₀ exacta tras la relajación (desviación de 6 × 10⁻¹⁴ Å).
- Enlaces C–C entre 1.356 y 1.535 Å.

**Estructura electrónica.**
- Gap de 0.549 eV con tbkit. PBE da 0.371 eV en la misma geometría, y 0.338 eV a lo largo de Γ–Z.
- El modelo sobreestima el gap en ~0.18 eV, pero los dos métodos coinciden en que la hélice es
  semiconductora y no metálica.

**Vibraciones.**
- 1440 modos, sin frecuencias imaginarias. El más alto está en 1854 (1740) cm⁻¹.
- De los 668 modos por encima de 900 cm⁻¹, 335 pueden ser Raman-activos por la simetría de
  tornillo (|m| ≤ 2).

**Raman resonante** (bandas más intensas, normalizadas a la más fuerte de cada láser;
`pristine/raman_full.json`):

| Láser | 1.ª | 2.ª | 3.ª | 4.ª |
|---|---|---|---|---|
| 1.96 eV (633 nm) | 1539 (1445) | 1509 (1416), 0.92 | 1681 (1578), 0.82 | 1655 (1553), 0.79 |
| 2.33 eV (532 nm) | 1499 (1407) | 1655 (1553), 0.56 | 1392 (1306), 0.50 | 1681 (1578), 0.47 |
| 2.54 eV (488 nm) | 1792 (1682) | 1498 (1406), 0.87 | 1758 (1650), 0.50 | 1417 (1330), 0.44 |

**Lectura del Raman.**
- El espectro no es una sola banda G. Es un conjunto de bandas en la región D–G que se reordena con
  el láser.
- Eso es la firma de la resonancia: cada energía de láser selecciona transiciones π–π* distintas
  de la estructura de bandas.
- Como las energías de resonancia son las del modelo (§6.1), lo robusto es la existencia de esa
  dependencia, no a qué láser exacto aparece cada banda.

**IR** (luz perpendicular al eje):
- La banda más fuerte está en 1792 (1682) cm⁻¹.
- Le siguen 1542 (1447) con 0.40 y 1693 (1588) con 0.23.

**IR a lo largo del eje** (fase de Berry, `ir_axial/RESUMEN.md`; detalle en métodos §7):
- La banda más fuerte está en 1384 (1299) cm⁻¹. Le siguen 1251 (1174), 1643 (1542), 852 (800) y
  924 (867), todas con ~0.40.
- La componente axial suma 641 km/mol, frente a 1141 en el plano (bordes abiertos).
- Dopadas, xy / z (km/mol): grafítico 1658 / 704, amina 1854 / 865, piridínico 1631 / 920,
  pentágono 2456 / 942. Los picos z son los exactos en los 10 mayores de cada una. En el pentágono
  la incrustación falla en 6 de esos 10 picos (1206.6 cm⁻¹ queda en el 29 % del valor exacto), así
  que solo esos 10 picos son fiables.

**Origen de los modos** (`dopados/origen_modos.json`, láser de 2.33 eV):

| Origen | Fracción de la actividad Raman |
|---|---|
| Modos de pentágonos | 0.36 |
| Modos de heptágonos | 0.34 |
| Repartido | 0.30 |

Un modo se llama «de pentágonos» cuando su peso en ellos supera 1.3 veces su fracción de átomos
(100 de 480, el 21 %; heptágonos, 140, el 29 %). Esa clasificación por umbral exagera el papel de
los anillos: un modo «de pentágonos» puede tener todavía la mayor parte de su peso en los
hexágonos.

**Prueba de robustez** (`dopados/robustez_5_7.json`, `scripts/robustez_5_7.py`). Se midió el peso
de la actividad directamente sobre los átomos de cada anillo, sin umbral, y se repitió todo en la
coil de 204 átomos:

| Espiral | Láser | Peso de la actividad / fracción de átomos: pentágonos | heptágonos | hexágonos |
|---|---|---|---|---|
| hélice 480 | 1.96 eV | 1.16 | 0.68 | 1.12 |
| hélice 480 | 2.33 eV | 1.08 | 0.93 | 1.01 |
| hélice 480 | 2.54 eV | 1.07 | 0.90 | 1.03 |
| coil 204 | 1.96 eV | 1.08 | 0.91 | 1.05 |
| coil 204 | 2.33 eV | 1.18 | 0.80 | 1.11 |
| coil 204 | 2.54 eV | 1.09 | 0.89 | 1.06 |

- **Lo robusto:** en las dos espirales y con los tres láseres, los pentágonos están ligeramente
  sobrerrepresentados (+7 a +18 %) y los heptágonos infrarrepresentados (−7 a −32 %).
- **Lo que no se sostiene:** que el Raman «salga de los defectos topológicos». El peso de la
  actividad sigue de cerca la distribución de átomos.
- **Con umbral:** la fracción de actividad en modos «de pentágonos» se mantiene entre 0.33 y 0.53
  para umbrales de 1.15 a 1.5 en las dos espirales. En modos «de heptágonos» cae con el umbral
  (hasta 0.07 en la coil).
- **Conclusión:** los modos con peso en los pentágonos son un componente constante e importante del
  espectro, pero no un dominio de los anillos 5/7.

![Origen de los modos a 2.33 eV](figuras/origen_modos_2.33eV.png)

---

## 2. Dónde se coloca el N (cribado)

Se hicieron 414 candidatos, uno por órbita de simetría, y se relajaron los 4 mejores de cada
motivo (§4).

| Motivo | Mejor sitio | Segundo sitio, ΔE tbkit / PBE (eV) |
|---|---|---|
| N grafítico | g024 | g027: +0.060 / +0.038 |
| Amina | a031_h037 | a037_h031: +0.017 / +0.085 |
| Piridínico† | p037_038 | p026_113: +2.61 / +1.01 |
| N en pentágono | q029_034_030 | q028_027_023: +0.99 / +0.97 |

Tercer sitio grafítico, g017: +0.077 eV en tbkit y −0.014 eV en PBE.

**Lectura.**
- **Orden:** PBE confirma el orden de tbkit en los cuatro motivos. La única inversión es g017
  frente a g024, por 14 meV, dentro de la precisión de los dos métodos.
- **Grafítico y amina:** los sitios están a decenas de meV entre sí en los dos métodos. No hay un
  sitio claramente preferido dentro de la hélice; el N se repartiría entre varios.
- **N en pentágono:** el mejor sitio queda 1 eV por debajo del siguiente, con casi el mismo valor
  en tbkit (0.99) y en PBE (0.97). Es una preferencia fuerte y confirmada.
- **Pirrólico N–H:** no es estable en el modelo. La vacancia se cierra y el N queda
  tetracoordinado, así que se sustituyó por el N en pentágono sin H.

---

## 3. Efecto electrónico de los dopantes

| Estructura | Gap tbkit (eV) | Gap PBE (eV) | Estados con peso en el N cerca de E_F |
|---|---|---|---|
| pristine | 0.549 | 0.371 | — |
| piridínico† | 0.514 | 0.358 | −0.73 eV (17 % en los N) |
| amina | 0.398 | 0.297 | ninguno a menos de 1 eV |
| N en pentágono | 0.406* | 0.231* | en E_F (6 % en el N) |
| N grafítico | 0.337* | 0.018* | en E_F, deslocalizado (< 5 % en el N) |

\* Número impar de electrones: el «gap» separa niveles con ocupación fraccionaria.

**Lectura.**
- **Orden de los gaps:** los dos métodos coinciden: pristine > piridínico > {amina, N en pentágono}
  > grafítico. Solo la amina y el N en pentágono se intercambian.
- **N grafítico y N en pentágono son donadores.** El electrón extra ocupa el fondo de la banda de
  conducción (el CBM cae en E_F).
  - En el N grafítico el estado está deslocalizado por la hélice.
  - En el N en pentágono tiene algo más de peso en el N.
- **Piridínico:** sus estados propios del N quedan dentro de la banda de valencia (−0.7 eV), sin
  nivel en el gap.
- **Amina:** no introduce estados cerca de E_F. Reduce el gap por la deformación sp³ de la pared.

---

## 4. Raman: qué cambia con cada dopante

![Comparativa Raman e IR](figuras/comparativa.png)

**Cómo leer la comparación.**
- Las posiciones de los picos son prácticamente las de la pristine (cambios < 2 cm⁻¹). El dopante
  no desplaza las bandas de la red.
- Cambian las intensidades relativas.
- Las actividades totales de los dopados están entre 0.68 y 0.90 de la pristine. Es una
  comparación sobre el mismo conjunto de modos fuertes (§6.2), así que lo que se lee es que el N
  apaga parcialmente la resonancia de la red.

| Dopante | Cambio más visible | Actividad local del dopante (2.33 eV) |
|---|---|---|
| N grafítico | A 2.54 eV, la banda de 1498 (1406) iguala a la de 1792 (1682); en la pristine es 0.87 | 21 % |
| Amina | A 2.33 eV suben las de 1655/1681 (1553/1578): 0.74/0.59 frente a 0.56/0.47 | 9 % |
| N en pentágono | Modo local intenso en 1682 (1578), activo en Raman e IR | 27 % |
| Piridínico† | A 2.33 eV sube la de 1392 (1306): 0.70 frente a 0.50 | 33 % |

**Modos locales más intensos** (`dopados/espectros/*/espectros.json`):

| Dopante | Modo local | Peso en la región |
|---|---|---|
| N grafítico | 1208 (1134) | 27 % |
| N grafítico | 1393 (1307) | 21 % |
| N grafítico | 1511 (1418) | 57 % |
| Amina | 1790 (1680) | 42 % |
| Amina | 1660 (1558) | 88 % |
| N en pentágono | 1682 (1578) | 29 % |
| N en pentágono | 1504 (1412) | 44 % |

**Lectura.**
- La fracción de actividad en modos «de pentágonos» se mantiene en todos los dopados (~0.26–0.30 a
  2.33 eV, frente a 0.36 en la pristine). Parte de ella pasa a los modos locales del dopante.
- El N no borra la contribución de la red con 5/7: se suma a ella.

---

## 5. Infrarrojo: el canal que distingue los motivos

| Dopante | IR total / pristine | Bandas propias más intensas (km/mol) |
|---|---|---|
| N grafítico | 1.72 | 1734 (1627) 134; 1780 (1670) 94; 1772 87 |
| Amina | 1.76 | N–H 3298, 113; tijera NH₂ 1459, 96; 1221 (1146) 78 |
| N en pentágono | 2.42 | 1682 (1578) 112; 1514 49 |
| Piridínico† | 1.42 | 1398 63; 1720 41 |

**Lectura.**
- Cada motivo tiene una firma IR separada de la red.
- Para la amina, el factor del grafeno no se aplica a sus modos N–H (§11.4). Sus errores medidos
  frente a PBE son de −1 % en los estiramientos (3298 → ~3335 cm⁻¹) y de −10 % en la tijera
  (1459 → ~1612 cm⁻¹ en PBE).
- Intensidades calculadas en la caja 3D. Con bordes abiertos (métodos §7) bajan a ~0.55 veces en
  todas las estructuras, sin cambiar la forma (r ≥ 0.995); los cocientes de la tabla pasan a 1.68,
  1.80, 2.29 y 1.47.

---

## 6. XPS: tbkit y GPAW ΔSCF (L4)

![XPS](figuras/xps_tbkit.png)

La figura lleva un eje superior de energía de enlace anclado en N grafítico = 401.1 eV y en C sp²
medio = 284.5 eV (literatura; §10 de los métodos). Es una constante por panel: el orden y la
separación siguen siendo los calculados. Los rombos negros son GPAW ΔSCF sobre las mismas
geometrías, con la misma referencia (`../legion/helix480_xps/compare.json`).

**N 1s** (respecto al N grafítico; entre paréntesis, en el eje anclado):

| Sitio | tbkit (eV) | GPAW ΔSCF (eV) | tbkit − GPAW |
|---|---|---|---|
| N grafítico, N24 | 0 (401.1) | 0 (401.1) | — |
| N en pentágono, N33 | −0.70 (400.4) | −0.22 (400.9) | −0.48 |
| Amina, N480 | −0.16 (400.9) | −0.51 (400.6) | +0.35 |
| Piridínico, N31 (geometría corregida) | −2.24 (398.9) | −2.52 (398.6) | +0.28 |
| Piridínico, N40 (geometría corregida) | −2.11 (399.0) | −2.57 (398.5) | +0.46 |

Filas en el orden de GPAW, de mayor a menor energía de enlace: **grafítico > N en pentágono >
amina > piridínico (N31 ≈ N40)**. tbkit da grafítico > amina > N en pentágono > piridínico (N40 ≈
N31). Los dos piridínicos también salen en orden inverso en los dos métodos, pero separados por
0.05 eV en PBE y 0.13 eV en tbkit, por debajo de lo que cualquiera de los dos resuelve.

**Lectura.**
- **Separación grande, confirmada:** el piridínico queda 2.5 eV por debajo del grafítico en PBE.
  Con el ancla cae en 398.5–398.6 eV, el valor con que se asigna el N piridínico en los
  espectros. No se ajustó nada para llegar ahí.
- **Separaciones pequeñas, no resueltas por tbkit:** la amina y el N en pentágono están los dos a
  menos de 0.6 eV del grafítico, pero tbkit invierte su orden. PBE pone la amina más abajo
  (−0.51 eV), más cerca de los ~400 eV que se le suelen asignar.
- **Error de tbkit:** RMS 0.40 eV y r = 0.95 en 4 sitios, mejor que el ~1.2 eV medido en otros
  conjuntos sin calibrar. Conclusión práctica: tbkit separa bien los N 1s que difieren en más de
  ~1 eV (piridínico frente al resto), no los que difieren en décimas.

**C 1s** (respecto a la pristine; GPAW toma como referencia C2, que difiere de la media de tbkit
en 0.005 eV):

| Sitio | tbkit (eV) | GPAW ΔSCF (eV) | En el eje anclado, GPAW (eV) |
|---|---|---|---|
| N en pentágono, C29 (sp³, unido al N) | +0.80 | +1.99 | 286.5 |
| Amina, C31 (sp³, unido al NH₂) | +0.63 | +1.03 | 285.5 |
| Pristine, C2 (referencia) | 0 | 0 | 284.5 |
| Piridínico, C27 (unido a N) | −0.44 | −0.38 | 284.1 |
| Pristine, C38 | −0.33 | −0.75 | 283.8 |

**Lectura.**
- **Orden:** se mantiene para los C sp³ y la referencia. Solo se invierten C27 y C38, los dos por
  debajo de la referencia.
- **tbkit comprime la escala del C 1s:** los desplazamientos de los C sp³ son 1.6–2.5 veces más
  grandes en PBE (r = 0.96, RMS 0.66 eV en 4 sitios).
- **Predicción:** el C sp³ unido al N en pentágono da una componente a ~286.5 eV, 2 eV por encima
  del C sp², y el de la amina otra a ~285.5 eV. Es la región que en los espectros se asigna a C–N y
  C sp³.
- **Pristine:** los C de la red curva se reparten más en PBE que en tbkit (C38 −0.75 frente a
  −0.33 eV). El ancho del C 1s de la hélice sin dopar sería mayor que el que da el modelo.
- **Por qué C38:** es un C de pentágono con fuerte piramidalización (13.8°, frente a 9.0° de C2,
  que está entre tres hexágonos). En tbkit, el desplazamiento de los 48 sitios de la pristine sigue
  a la piramidalización (r = −0.91), y los C de pentágono quedan en promedio 0.29 eV por debajo. Es
  física de la curvatura, no un artefacto. C2 sirve como referencia: en tbkit cae a 0.005 eV de la
  media de los 480 C. Predicción: los C de pentágono dan un hombro del C 1s hacia energías bajas
  (~283.8–284.2 eV).

---

## 7. Validación hasta ahora

| Prueba | Resultado | Consecuencia |
|---|---|---|
| Gaps PBE frente a tbkit (L1, L3) | tbkit +0.1–0.3 eV; mismo orden salvo amina/N en pentágono | gaps cualitativos |
| Fuerzas PBE en las geometrías de tbkit (L3) | fondo uniforme de 0.78 eV/Å por la red 0.8 % corta; grafítico, amina y N en pentágono no lo superan | geometrías aceptables |
| Fuerzas PBE en el piridínico (L3) | 7.9 eV/Å (p037_038) y 4.7 eV/Å (p026_113) | geometría colapsada |
| ΔE dentro de cada motivo (L3, 9 sitios) | mismo orden en los 4 motivos; N en pentágono 0.99 frente a 0.97 eV | cribado de tbkit confirmado |
| N 1s, GPAW ΔSCF (L4) | RMS 0.40 eV, r = 0.95; piridínico −2.5 eV confirmado; amina y N en pentágono invertidos | XPS fiable para diferencias > 1 eV |
| C 1s, GPAW ΔSCF (L4) | r = 0.96, RMS 0.66 eV; orden de los C sp³ correcto; escala comprimida (PBE 1.6–2.5×) | C 1s cualitativo; usar los valores de GPAW |
| Reparto 5/7 de la actividad Raman (hélice y coil 204) | pentágonos ×1.07–1.18, heptágonos ×0.68–0.93 | sin dominio 5/7; pentágonos algo favorecidos |
| Fragmento de la amina | C–N −0.05 Å; N–H −1 %; tijera −10 % | errores declarados |
| Fragmento piridínico | PBE reabre la divacancia: N···N de 1.97 a 2.64 Å | piridínico marcado †; XPS recalculado |
| G del grafeno | tbkit 1686, PBE 1607, experimento 1582 cm⁻¹ | factor 0.9385 en el eje secundario |
| Factor PBE/tbkit, grafeno frente a coil | 0.951–0.954 frente a 0.950 | el factor se transfiere a la red 5/7 |
| ∂α/∂Q estático, bordes abiertos, kT 0.01 (L5, 5 modos de desarrollo) | signo correcto en los 4 activos; A 0.21–0.43× GPAW | criterio 2 falla; intensidades semicuantitativas |
| Prueba a ciegas (pentágono 1378 y Ronda 3) | sin bandas falsas en amina y grafítico; pentágono: 1325 con yy cambiado, 1378 ×20 con ±s | ningún modo activo en el conjunto: criterios 1-2 sin prueba a ciegas |
| Linealidad de GPAW (F3-1, pentágono 1378) | campo lineal (≤ 0.08 %); el +2s falla la comprobación de Maxwell (−68 Å³) y se descarta; sin él, lineal; tbkit lineal | veredicto de ±s; cada geometría pasa Maxwell antes de usarse |
| Espín del pentágono 1378 (±s) | M = 1.00 μB; −47 meV frente a sin espín; dα/dQ +2.1/+1.1/+0.4 (A 5.9, frente a 93) | el estado con espín es el fundamental; su A, solo como cota (linealidad sin comprobar) |
| Niveles sobre el semilleno (pentágono) | tbkit 0.075 eV, PBE 0.123 eV; grafítico aislado | explica los fallos del pentágono |
| Coroneno: dzp, FD, QE, tbkit | FD convergida; dzp 0.97 en el plano, −66 % fuera; QE 0.82→0.89 con la caja; tbkit 1.28 | tbkit bien en un fragmento cerrado; referencia dzp ~15 % baja en la hélice |
| IR con bordes abiertos | absolutas ×0.52–0.57; forma r ≥ 0.995; cocientes dopado/pristine ±0.13 | conclusiones del IR intactas |

---

## 8. Lo que falta y dónde entra

- Nada en cálculo. El espín del pentágono 1378 (±s) está completo: momento 1.00 μB, −47 meV frente a
  sin espín (el estado con espín es el fundamental), A = 5.9 frente a 93 sin espín, como cota. El
  ±s/2 se detuvo sin terminar porque su resultado saldría indeterminado por construcción (§11.6).
- **No se calcularán** (uso de la Legión limitado a lo imprescindible): una Ronda 4 con modos
  activos, para probar a ciegas los criterios 1 y 2, y la caja +16 Å de QE. Se declaran como
  límites de la validación (§11.6).

---

**Datos:**
- Curvas y líneas: `dopados/spectra_broadened.csv` y `dopados/spectra_lines.csv`.
- Modos con su origen: `dopados/mode_origin.csv`.
- Figuras en español y en inglés: `figuras/`.
