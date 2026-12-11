# Reporte de resultados — hélice armchair de 480 átomos dopada con N

**Estado:** 11 de diciembre de 2026.
- Completo con tbkit.
- Validación con DFT:
  - L1 y L3 (geometrías y gaps): completas;
  - fragmentos y calibración con el grafeno: completos;
  - L4 (XPS por ΔSCF) y L5 (Raman estático): en curso en la Legion.

Los métodos están en `METODOS.md`; las secciones se citan aquí como §. Las frecuencias son las del
modelo; entre paréntesis va el valor escalado con la banda G del grafeno (×0.9385, §11.4).

---

## Resumen

1. **La hélice pristine es un semiconductor de gap pequeño.**
   - Gap de 0.55 eV con tbkit y de 0.37 eV con PBE.
   - Su Raman resonante depende fuertemente del láser: la banda dominante cambia de
     1539 (1445) cm⁻¹ a 1.96 eV, a 1499 (1407) cm⁻¹ a 2.33 eV y a 1792 (1682) cm⁻¹ a 2.54 eV.
2. **Los pentágonos y los heptágonos producen el espectro.** A 2.33 eV, el 36 % de la actividad
   Raman sale de modos concentrados en los pentágonos, que solo tienen el 21 % de los átomos. Otro
   34 % sale de los heptágonos, con el 29 % de los átomos.
3. **El N no crea bandas Raman fuertes nuevas: redistribuye la intensidad.**
   - Las posiciones de los picos cambian menos de 2 cm⁻¹.
   - Lo que cambia son las intensidades relativas.
   - Los modos locales del dopante llevan entre el 9 % (amina) y el 27–33 % (N en pentágono,
     piridínico) de la actividad.
4. **El IR es el que distingue los motivos.**
   - La intensidad IR total crece entre 1.4 y 2.4 veces respecto a la pristine.
   - Cada motivo tiene bandas propias: el N grafítico, un grupo en 1734–1780 cm⁻¹; la amina, el
     N–H en 3298 cm⁻¹ y la tijera NH₂; el N en pentágono, un modo local en 1682 cm⁻¹.
5. **En XPS, el orden de los N 1s es piridínico < N en pentágono < amina ≲ grafítico.** El
   piridínico está unos 2.2 eV por debajo del grafítico.
6. **El piridínico es un límite del modelo.** `xu_chn` colapsa su divacancia y PBE la reabre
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

**Origen de los modos** (`dopados/origen_modos.json`, láser de 2.33 eV):

| Origen | Fracción de la actividad Raman |
|---|---|
| Pentágonos | 0.36 |
| Heptágonos | 0.34 |
| Repartido | 0.30 |

Los anillos no hexagonales concentran la actividad, sobre todo los pentágonos: 100 de los 480
átomos (21 %) y el 36 % de la actividad. Los heptágonos tienen 140 átomos (29 %) y el 34 %. Los
modos de esos anillos se clasifican así cuando su peso en ellos supera 1.3 veces la fracción de
átomos (§8). La lectura es que la mayor parte del Raman sale de los defectos topológicos y no de
los brazos hexagonales.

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
| N en pentágono | q029_034_030 | q028_027_023: +0.99 / PBE pendiente |

**Lectura.**
- **Orden:** PBE confirma el orden de tbkit en los tres motivos ya calculados.
- **Grafítico y amina:** los sitios están a decenas de meV entre sí en los dos métodos. No hay un
  sitio claramente preferido dentro de la hélice; el N se repartiría entre varios.
- **N en pentágono:** el mejor sitio queda 1 eV por debajo del siguiente en tbkit, una preferencia
  fuerte, a confirmar con PBE.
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
- La fracción de actividad de los anillos no hexagonales se mantiene en todos los dopados (~30 % en
  los pentágonos).
- El N no tapa la firma de los defectos topológicos: se suma a ella.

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

---

## 6. XPS (tbkit, sin calibrar)

![XPS de tbkit](figuras/xps_tbkit.png)

La figura lleva un eje superior de energía de enlace anclado en N grafítico = 401.1 eV y en C sp²
medio = 284.5 eV (literatura; §10 de los métodos). Es una constante por panel: el orden y la
separación siguen siendo del modelo, y cada valor absoluto lleva el error de ~1 eV del método sin
calibrar.

**N 1s** (respecto al N grafítico; entre paréntesis, en el eje anclado):

| Sitio | Desplazamiento (eV) |
|---|---|
| Amina, N480 | −0.16 (400.9) |
| N en pentágono, N33 | −0.70 (400.4) |
| Piridínico, N31 (geometría corregida) | −2.24 (398.9) |
| Piridínico, N40 (geometría corregida) | −2.11 (399.0) |

El orden reproduce la secuencia habitual de asignación (piridínico a menor energía de enlace y
grafítico a mayor). La separación amina–grafítico es pequeña en el modelo. L4 dirá si PBE la
amplía.

**C 1s:**
- **Pristine:** los 480 C se reparten en 0.5 eV (de −0.33 a +0.17 eV), por la curvatura y los
  anillos 5/7.
- **C unidos al N grafítico:** +0.19 a +0.28 eV.
- **C sp³:** C31 de la amina +0.63 eV y C29 del N en pentágono +0.80 eV. Son los desplazamientos
  más grandes, la firma de la rehibridación.

---

## 7. Validación hasta ahora

| Prueba | Resultado | Consecuencia |
|---|---|---|
| Gaps PBE frente a tbkit (L1, L3) | tbkit +0.1–0.3 eV; mismo orden salvo amina/N en pentágono | gaps cualitativos |
| Fuerzas PBE en las geometrías de tbkit (L3) | fondo uniforme de 0.78 eV/Å por la red 0.8 % corta; grafítico, amina y N en pentágono no lo superan | geometrías aceptables |
| Fuerzas PBE en el piridínico (L3) | 7.9 eV/Å (p037_038) y 4.7 eV/Å (p026_113) | geometría colapsada |
| Fragmento de la amina | C–N −0.05 Å; N–H −1 %; tijera −10 % | errores declarados |
| Fragmento piridínico | PBE reabre la divacancia: N···N de 1.97 a 2.64 Å | piridínico marcado †; XPS recalculado |
| G del grafeno | tbkit 1686, PBE 1607, experimento 1582 cm⁻¹ | factor 0.9385 en el eje secundario |
| Factor PBE/tbkit, grafeno frente a coil | 0.951–0.954 frente a 0.950 | el factor se transfiere a la red 5/7 |

---

## 8. Lo que falta y dónde entra

- **L4, XPS por ΔSCF con GPAW** (estimado para el 14 de diciembre). Validará el orden y la
  separación de los N 1s y C 1s de la sección 6. Es la prueba más directa del modelo para XPS. Si el
  orden se mantiene, la tabla de la sección 6 pasa a llevar los valores de GPAW al lado.
- **L5, ∂α/∂Q estático con GPAW** (ronda 1, ~17 de diciembre). Tres modos: el local más intenso
  de la amina, del N grafítico y del N en pentágono. Validará el orden de las actividades Raman que
  sostiene la sección 4. El piridínico no se calcula (§11.5).
- **L3, q028_027_023.** Su ΔE en PBE confirmará si la preferencia de 1 eV del N en pentágono es
  real.

Cuando lleguen, se actualizan las secciones 2, 4, 6 y 7 de este reporte y la §11 de los métodos.

---

**Datos:**
- Curvas y líneas: `dopados/spectra_broadened.csv` y `dopados/spectra_lines.csv`.
- Modos con su origen: `dopados/mode_origin.csv`.
- Figuras en español y en inglés: `figuras/`.
