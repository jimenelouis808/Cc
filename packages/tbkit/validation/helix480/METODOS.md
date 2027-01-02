# Métodos — hélice armchair de 480 átomos dopada con nitrógeno

Sección metodológica del estudio de la hélice de carbono con pentágonos y heptágonos aislados,
pristine y con cuatro motivos de nitrógeno, calculada con enlace fuerte autoconsistente (tbkit,
conjunto `xu_chn`) y contrastada con DFT (GPAW, PBE). Todos los números de este texto salen de los
archivos de esta carpeta. El índice de esos archivos está en `LEEME.md`, y la versión en inglés en
`METHODS.md`.

---

## 1. Modelo estructural

La hélice es un hilo periódico unidimensional de 480 átomos de carbono por celda
(`estructuras/pristine_relaxed.extxyz`; geometría de partida en
`tbkit/recipes/data/helix480_p8.219.extxyz`).

**Topología.**
- La red está formada por brazos armchair de tipo (5,5) unidos por diez «rodillas» en cada vuelta.
- Cada rodilla contiene un par de anillos de cinco y de siete miembros.
- En la celda hay 200 hexágonos, 20 pentágonos y 20 heptágonos.
- Ningún pentágono ni heptágono comparte arista con otro anillo no hexagonal: todos están rodeados
  de hexágonos.
- La sección transversal ocupa unos 29.7 × 28.5 Å.
- Los enlaces C–C relajados van de 1.356 a 1.535 Å (media 1.437 Å).

**Período axial.**
- El período a lo largo del eje es c = 8.219 Å. Con él, las vueltas consecutivas quedan a 3.405 Å,
  la distancia de contacto del grafito.
- El modelo de enlace fuerte no incluye dispersión de van der Waals. Por eso c es una elección
  estructural y no un mínimo de energía, y la celda se mantiene fija en todos los cálculos.

**Condiciones de contorno.**
- La celda es periódica solo a lo largo del eje (z).
- En las direcciones transversales hay más de 14 Å de vacío entre imágenes (celda de
  44.5 × 43.4 Å).
- Los puntos k se toman solo a lo largo de z.

**Simetría.**
- La hélice es invariante bajo un tornillo C₁₀: un giro de 36° combinado con una traslación de c/10.
- La geometría de partida cumplía esa simetría con una desviación de 0.16 Å. Se simetrizó
  (`tbkit.screw`: los átomos se movieron como mucho 0.09 Å) y se relajó con el tornillo como
  restricción exacta (`FixScrew`): solo se mueven las 48 posiciones independientes y las otras 432
  las siguen.
- La desviación residual tras la relajación es de 6 × 10⁻¹⁴ Å.
- Los 480 átomos forman 48 órbitas de 10 átomos equivalentes, y los 720 enlaces, 72 órbitas.

---

## 2. Modelo de enlace fuerte

**Hamiltoniano.** Se usó el conjunto `xu_chn` de tbkit:
- Las interacciones C–C (saltos, solapamientos nulos, término repulsivo de pares y su corte suave)
  son las de Xu, Wang, Chan y Ho [1], sin modificar.
- Los parámetros de H y N se ajustaron a referencias PBE de GPAW (LCAO, base dzp) en moléculas C/H/N
  de capa cerrada: aminas, iminas, nitrilos, y N piridínico y pirrólico.
- La base es sp³ mínima (un orbital s y tres p por átomo pesado; s para H).
- Los elementos de matriz siguen las reglas de dos centros de Slater–Koster.

**Cargas autoconsistentes (SCC).**
- Se usaron en todos los cálculos, como exige el conjunto, que se ajustó con ellas.
- Siguen el esquema de segundo orden de DFTB [2], con γ_AB de la interpolación de Klopman–Ohno.
- Las U de Hubbard de cada elemento se calcularon del átomo libre de GPAW (dε/dn); no se ajustaron.
- En la celda periódica, las sumas de γ sobre imágenes se hacen por Ewald: una suma para el término
  1/r y otra para la cola asintótica r⁻³ de Klopman–Ohno.
- Las cargas se mezclan con el método de Anderson hasta 10⁻¹⁰ e en el calculador (fuerzas) y hasta
  10⁻⁸ e en los análisis electrónicos.

**Ocupaciones y puntos k.**
- Ocupaciones de Fermi–Dirac con kT = 0.05 eV.
- Dos puntos k a lo largo del eje (malla 1 × 1 × 2). Con cuatro puntos, la energía y las fuerzas
  cambian menos de 1 meV y 1 meV/Å, respectivamente.
- La energía que se minimiza es la energía libre de Mermin (banda − TS + repulsión + SCC). Las
  fuerzas son sus derivadas analíticas (Hellmann–Feynman más los términos de SCC y de repulsión).

**Dipolos intraatómicos y polarizabilidad extra.**
- El operador de posición del modelo incluye los dipolos intraatómicos s–p, ⟨s|r|p⟩, calculados del
  átomo libre de GPAW (no ajustados).
- Incluye además una polarizabilidad atómica adicional por elemento, la única magnitud óptica ajustada
  (a tensores de GPAW por campo finito).
- Ese operador se usa tanto para la polarizabilidad (Raman) como para las cargas de Born (IR).

**Dominio de validez declarado del conjunto.**
- Distancias muestreadas en el ajuste: C–H 0.97–1.26 Å, C–N 1.11–1.57 Å, H–N 0.91–1.17 Å y
  N–N 1.07–1.52 Å.
- La red de carbono sale entre 0.5 y 1 % más corta que con GPAW-dzp.
- Las energías relativas solo son comparables entre estructuras de la misma composición y con los
  mismos tipos de enlace.

Estas limitaciones se discuten en la sección 12.

---

## 3. Relajación de la hélice pristine

- La hélice simetrizada se relajó con el tornillo fijo usando L-BFGS precondicionado (ASE
  `PreconLBFGS`, precondicionador exponencial con A = 3 y búsqueda de línea de Armijo) hasta
  f_max < 0.02 eV/Å.
- Convergió en 6 pasos, con f_max = 0.015 eV/Å y E = −3828.324 eV.
- Esta relajación se repitió con SCC aunque la hélice sea carbono puro: en la geometría de Xu, las
  cargas SCC (transferencia entre pentágonos y heptágonos) mueven las fuerzas hasta 0.12 eV/Å. Así la
  referencia pristine se trata igual que las dopadas.

---

## 4. Motivos de nitrógeno y cribado de sitios

### 4.1 Construcción de candidatos

Los candidatos se generaron sobre la hélice relajada con `nanocarbon_lab`, uno por órbita del
tornillo, de modo que ningún sitio equivalente se calcula dos veces (scripts en
`scripts/constructores/`).

| Motivo | Construcción | Fórmula | Candidatos |
|---|---|---|---|
| N grafítico | sustitución de un C por N, una por órbita atómica | C₄₇₉N | 48 |
| Piridínico N₄V₂ | se quitan los dos C de un enlace y sus cuatro vecinos pasan a N; una por órbita de enlaces | C₄₇₄N₄ | 72 |
| Pirrólico N–H | monovacancia: el vecino que cierra el pentágono pasa a N–H y los otros dos se tapan con C–H inclinados 75° | C₄₇₉H₃N | 10 |
| Amina | –NH₂ injertado en la cara externa y un H en un C vecino | C₄₈₀H₃N | 44 |
| N en pentágono | monovacancia reconstruida 5–9 sin H, con N en el pentágono nuevo | C₄₇₈N | 240 |

**Amina.**
- El H del C vecino se orienta en un cono de ≤ 35° alrededor de su vector POAV, y cada dirección
  candidata forma al menos 90° con los tres enlaces C–C.
- El NH₂ se gira alrededor del eje C–N para maximizar la distancia mínima a cualquier otro átomo.
- Se descartaron las combinaciones con menos de 1.9 Å de holgura (`cribado/refused.json`).

**N en pentágono.**
- Por cada vacancia V y cada par de sus vecinos que compartían un hexágono con V, se cierra un
  enlace entre ese par, que forma un pentágono (el tercer vecino queda bicoordinado en el anillo
  grande).
- El N se coloca en cualquiera de los dos extremos del enlace nuevo.
- Como punto de partida, el par se acerca a 1.60 Å.

### 4.2 Prefiltro y relajación

**Prefiltro.**
- Se hizo un punto simple de `xu_chn` sin SCC (k = 2, kT = 0.05 eV) de cada candidato
  (`cribado/<motivo>/prefilter.json`).
- Los cuatro de menor energía de cada motivo pasaron a relajación (`cribado/picks.json`).

**Relajación.**
- Con SCC, sobre los átomos a menos de 6 Å del heteroátomo, del H añadido o del sitio ancla. El
  resto queda fijo en la hélice pristine relajada.
- Optimizador `PreconLBFGS` con f_max < 0.03 eV/Å y un máximo de 300 pasos.

Energías relativas dentro de cada motivo (misma composición; `cribado/<motivo>/*.json`):

| Motivo | Mejor sitio | Siguientes (ΔE, eV) |
|---|---|---|
| N grafítico | g024 | g027 +0.060, g017 +0.077, g013 +0.401 |
| Amina | a031_h037 | a037_h031 +0.017, a037_h038 +0.165, a031_h065 +0.174 |
| Piridínico | p037_038 | p027_028 +0.304, p026_113 +2.61, p013_106 +2.60 |
| N en pentágono | q029_034_030 | q028_027_023 +0.990, q021_017_020 +1.055 |

**El pirrólico N–H se descartó.** En las cuatro relajaciones, la vacancia se cerró: el N quedó
tetracoordinado y el ciclo SCC no convergió. En su lugar se estudió el N en un pentágono de una
vacancia reconstruida, sin H. Ese motivo tiene, como el grafítico, un número impar de electrones.

El resto del estudio usa el mejor sitio de cada motivo:
- **g024:** N grafítico.
- **a031_h037:** NH₂ en C31 y H en C37; C31 queda sp³.
- **p037_038:** cuatro N piridínicos (N31, N33, N40 y N72) alrededor de la divacancia de los
  átomos 37 y 38.
- **q029_034_030:** N33 en el pentágono; C29 queda tetracoordinado.

El orden dentro de cada motivo es el del modelo. Su contraste con DFT se describe en la
sección 11.1.

---

## 5. Análisis vibracional

### 5.1 Hessiana de la pristine

**Cálculo.**
- La hessiana se calculó por diferencias finitas centrales de las fuerzas analíticas, con
  δ = 0.005 Å.
- Gracias al tornillo, basta desplazar un átomo representativo de cada una de las 48 órbitas:
  48 × 3 × 2 = 288 cálculos de fuerzas en lugar de 2880.
- Las demás filas se obtienen rotando esas con la operación de simetría (`screw.expand_rows`).
- La matriz completa (1440 × 1440) se simetriza y se diagonaliza con las masas atómicas.

**Modos resultantes.**
- No hay frecuencias imaginarias. Los cuatro modos cercanos a cero son los acústicos de un hilo
  1D: tres traslaciones y la rotación alrededor del eje (|ω| < 0.3 cm⁻¹).
- El modo más alto está en 1853.7 cm⁻¹ (frecuencia del modelo, sin escalar).
- 668 modos superan los 900 cm⁻¹.

**Número cuántico de tornillo.**
- A cada modo se le asignó su número cuántico m (el cambio de fase bajo el tornillo, |m| ≤ 5).
- La pureza es ≥ 1 − 10⁻¹⁴ en todos los modos (`pristine/modes_m.json`).
- Como el tensor de polarizabilidad es de rango 2, solo los modos con |m| ≤ 2 pueden ser
  Raman-activos.
- Con el momento dipolar (rango 1), solo m = 0 (polarizado según z) y |m| = 1 (según x e y) son
  IR-activos.
- El Raman de la pristine se calculó sobre los 335 modos con ω > 900 cm⁻¹ y |m| ≤ 2.

### 5.2 Hessiana incrustada de las estructuras dopadas

**Aproximación.** Un dopante rompe el tornillo, y una hessiana completa sin simetría costaría
2880 cálculos de fuerzas por estructura. Se usó una hessiana incrustada (`tbkit.modes.embedded_hessian`):
- Se calcularon por diferencias finitas (δ = 0.005 Å) solo las filas de los átomos a menos de 6 Å
  de cualquier heteroátomo.
- El resto de las constantes de fuerza se toma de la hessiana de la pristine.
- Los bloques región–región se promedian con su transpuesta, y la matriz final se simetriza.

| Estructura | Átomos en la región |
|---|---|
| g024 | 53 |
| a031_h037 | 38 (incluidos los 3 H) |
| p037_038 | 64 |
| q029_034_030 | 52 |

Detalle en `dopados/hessiana/*_region.json`.

**Estructuras con vacancia (piridínico y N en pentágono).**
- La referencia es la hessiana de la pristine sin las filas ni las columnas de los átomos quitados.
- Antes de incrustar se comprueba que cada átomo fuera de la región conserva su elemento y está a
  menos de 0.5 Å de su par en la pristine. Así se garantiza que las constantes de fuerza se asignan
  a los átomos correctos.

**Hipótesis.** Las constantes de fuerza entre átomos alejados del cambio son las del anfitrión.

---

## 6. Raman resonante

### 6.1 Tensores

**Teoría.** Las intensidades Raman se calcularon en la aproximación de fonón congelado para Raman
resonante [3]:
- El tensor de cada modo k es R_k(ω_L) = Σ_ai ∂α(ω_L + iη)/∂x_ai · L_k[a,i], donde α(ω) es la
  polarizabilidad compleja dependiente de la frecuencia y L_k es el desplazamiento cartesiano
  normalizado con las masas.
- La derivada se toma por diferencias centrales a lo largo de cada modo (±δ L_k, con δ = 0.005 Å).
  Esto da el mismo tensor que la suma de derivadas atómicas, a 2 evaluaciones de α por modo.

**Polarizabilidad periódica.**
- Para un sistema periódico, α es la respuesta interbanda de partículas independientes por celda.
- Se evalúa sobre los estados del estado base SCC (k = 2, kT = 0.05 eV), con los dipolos
  intraatómicos y la polarizabilidad extra.
- Las cargas SCC de cada geometría desplazada parten de las de la anterior.

**Parámetros.**
- Tres energías de láser: 1.96, 2.33 y 2.54 eV (633, 532 y 488 nm).
- Ensanchamiento η = 0.1 eV.

**Actividad y despolarización.**
- La actividad usa los invariantes complejos: S = 45|a′|² + 7γ′², en Å⁴/amu.
- La razón de despolarización es ρ = 3γ′²/(45|a′|² + 4γ′²).
- Cada tensor se guarda junto con los láseres, η, la malla k, kT y el modelo, y la caché se rechaza
  si cualquiera de ellos cambia.

**Alcance.** No se incluye la estructura vibrónica (términos de Franck–Condon ni sobretonos). Los
estados excitados entran solo a través de sus energías y densidades de transición en la geometría
del estado base y sus desplazamientos pequeños.

**Energías de resonancia.** Son las del modelo. El gap de tbkit de la pristine es 0.55 eV y el de
PBE, 0.37 eV (sección 11.1). Las tres energías de láser están muy por encima de ambos, así que la
resonancia es con transiciones π–π* interbanda. Las diferencias entre láseres reflejan la estructura
de bandas del modelo y no deben leerse como energías ópticas experimentales.

### 6.2 Selección de modos en las estructuras dopadas

Calcular los ~670 modos por encima de 900 cm⁻¹ de cada dopado costaría unas 70 h de CPU por
estructura. Se calcularon solo los siguientes (`dopados/espectros/*/seleccion.json`):

1. **Modos locales:** más del 20 % de su peso |e|² en la región del dopante.
2. **Modos semejantes a los fuertes de la pristine:** los fuertes son los que acumulan el 70 % de la
   actividad de la pristine en al menos un láser (bandas D y G). Se toman los modos del dopado con
   solapamiento² > 0.2 con alguno de ellos, medido sobre los átomos del anfitrión.

| Estructura | Modos calculados | De ellos, locales |
|---|---|---|
| g024 | 160 | 86 |
| a031_h037 | 127 | 50 |
| p037_038 | 193 | 125 |
| q029_034_030 | 152 | 80 |

Para comparar lo mismo, la referencia pristine se restringe a sus modos fuertes. Los modos
deslocalizados que son débiles en la pristine se omiten en ambos lados.

---

## 7. Infrarrojo

**Cargas de Born.**
- Se calcularon por campo finito (`tbkit.infrared.born_by_field`):
  Z*_{a,ij} = ∂F_{a,i}/∂E_j, con ±E a lo largo de cada eje no periódico.
- Campo de 0.002 V/Å, acoplado al mismo operador de posición que α (cargas y dipolos
  intraatómicos).
- El SCC del estado base es el único apantallamiento, y se suma el término explícito Q_A E.
- Por la relación de Maxwell, esto equivale a ∂μ_j/∂x_{a,i}, con 4 soluciones SCC por estructura en
  lugar de 6 por átomo.
- Estas cargas dan solo la luz polarizada perpendicular al eje (modos con |m| = 1 en la pristine).
  La componente a lo largo del eje se calculó después con la fase de Berry (párrafo «Componente
  axial» más abajo).

**Intensidades.**
- Se obtienen en km/mol después de imponer la regla de suma Σ_a Z*_a = 0. El residuo de la pristine
  es 2.7 × 10⁻¹¹ e.
- En las estructuras dopadas, las cargas de Born se calculan sobre la hélice dopada entera, sin
  incrustar, y se proyectan sobre los modos de la hessiana incrustada.

**Bordes abiertos (`scripts/ir_hilo.py`, `ir_hilo/`).**
- El SCC periódico de las cargas de Born tiene la misma supercelda que el α (§11.5): en un campo
  transversal, cada hélice siente los dipolos inducidos de sus imágenes. Se repitieron con
  `born_by_field(wire=True)`, que usa el γ con imágenes solo a lo largo del eje
  (`dipoles.wire_gamma`), mismo campo, k y kT. En una pila de piridinas, Z* cambia un 11 % entre 3 y
  12 Å de vacío con el γ de Ewald y nada con el del hilo (test de tbkit, fuerzas comprobadas contra
  diferencias finitas de la energía).
- Hélice: las intensidades absolutas bajan a 0.52–0.57 veces en las cinco estructuras; la forma no
  cambia (r ≥ 0.995 modo a modo, mismos picos; los pares degenerados, que la caja de 44.5 × 43.4 Å
  separaba, salen iguales). IR total dopado/pristine, caja → bordes abiertos: grafítico 1.72 → 1.68,
  amina 1.76 → 1.80, pentágono 2.42 → 2.29, piridínico 1.42 → 1.47.
- Las intensidades en km/mol del reporte son las de la caja; los valores absolutos con bordes
  abiertos son ~0.55 veces esos. Los cocientes y las formas no cambian.

**Componente axial (`scripts/ir_axial.py`, `ir_axial_modos.py`, `ir_axial_resumen.py`, `ir_axial/`).**
- μ_z de una cadena periódica no es una suma de cargas por posiciones: se obtiene de la fase de Berry
  de las bandas ocupadas a lo largo del eje (`tbkit.infrared.axial_dipole`, nk = 4, kT 0.01 eV,
  bordes abiertos), y ΔΦ entre dos geometrías con `axial_dipole_difference` (sin saltos de 2π).
- Z*_{a,iz} = ∂μ_z/∂x_{a,i} por desplazamientos de ±0.005 Å. Pristine: un átomo por órbita del
  tornillo C10, girado al resto; residuo de la regla de suma 0.003 e.
- Dopadas: filas propias para los átomos a menos de 6 Å de algún N; fuera, las de la pristine. Las
  columnas x, y se toman de las cargas por campo de la hélice dopada entera (exactas); solo la
  columna z es incrustada, con residuos de 0.13–0.29 e.
- Control del error de la incrustación: en los 10 picos z mayores de cada dopada se recalculó dμ/dQ
  desplazando la hélice entera a lo largo del modo (±0.005 Å en el átomo que más se mueve). Picos
  dentro del ±10 %: piridínico 10/10, amina 9/10 (922.8 cm⁻¹ −20 %), grafítico 8/10 (1206.5 cm⁻¹
  −36 %, 1252 cm⁻¹ −12 %), pentágono 4/10 (1206.6 cm⁻¹ −71 %, 1381.8 cm⁻¹ +47 %). En x, y el mismo
  desplazamiento coincide con las cargas por campo a tres cifras.
- Los espectros axiales usan la z exacta en esos 10 picos y la incrustada en el resto
  (`*_lineas_corregidas.csv`). En el pentágono (número impar de electrones, par frontera casi
  degenerado) los picos z fuera de los controlados son inciertos; se reportan solo los exactos.
- IR total (km/mol, bordes abiertos), xy / z: pristine 1141 / 641, grafítico 1658 / 704, amina
  1854 / 865, piridínico 1631 / 920, pentágono 2456 / 942 (`ir_axial/RESUMEN.md`).

---

## 8. Origen de cada modo Raman

Cada modo calculado se clasificó por dónde está su peso w_i = |e_i|² (vector propio normalizado):

- **«dopante»:** modo local (criterio 1 de la sección 6.2).
- **«pentágonos»** o **«heptágonos»:** el peso en los átomos de ese tipo de anillo es ≥ 1.3 veces su
  fracción de átomos, y mayor (relativo a su fracción) que en el otro tipo. Los anillos se detectan
  con `tbkit.sites.ring_atoms`, que exige que el ciclo se cierre en el espacio y no a través de la
  frontera periódica.
- **«repartido»:** el resto.

**Prueba sin umbral** (`scripts/robustez_5_7.py`). Como la clasificación depende del umbral, se
calculó también el peso de la actividad sobre los átomos de cada tipo de anillo,
P_r = Σ_k S_k w_k(r) / Σ_k S_k, y su cociente con la fracción de átomos de r. Se hizo para la
hélice y para la coil de 204 átomos, con los tres láseres, y para umbrales de 1.15, 1.3 y 1.5
(`dopados/robustez_5_7.json`).

La figura de origen muestra:
- barras de actividad por modo, coloreadas por clase;
- el espectro ensanchado con dos anchos (FWHM 10 y 60 cm⁻¹), cada uno normalizado al máximo de la
  pristine con ese mismo ancho.

`dopados/origen_modos.json` guarda la fracción de la actividad total de cada clase, por estructura
y láser.

---

## 9. Estructura electrónica

- **Bandas:** de Γ a Z (21 puntos) con las cargas SCC del estado base congeladas.
- **Gap:** la distancia entre la banda ocupada más alta y la vacía más baja en todo el camino.
- **Estados cercanos al nivel de Fermi:** para los que están a menos de 1 eV de E_F, se calculó su
  peso de Mulliken sobre los N, para identificar niveles de defecto
  (`dopados/electronica_resumen.json`).
- **Electrones impares:** las estructuras con número impar de electrones (N grafítico y N en
  pentágono) se tratan sin polarización de espín. Su «gap» separa niveles con ocupación fraccionaria
  y no es comparable al de las estructuras de capa cerrada.

---

## 10. Desplazamientos de nivel interno (XPS)

**Método del hueco (`tbkit.xps`, sin calibrar).**
- Se coloca una carga +1 en el núcleo del átomo elegido, añadiendo al hamiltoniano SCC un potencial
  V_B = −γ^h_AB sobre los demás átomos.
- La constante núcleo-valencia J = ∂ε_valencia/∂n_núcleo se calcula del átomo libre de GPAW (no se
  ajusta).
- Se deja relajar la valencia con SCC.
- La energía de ionización es I = E[hueco] − E[estado base]. Se separa en una parte de estado
  inicial (Σ_B V_B Δq_B con las cargas del estado base) y una de relajación (el resto).

**Ajustes.**
- Mismo modelo, malla k y kT que la relajación.
- El SCC con hueco parte de las cargas del estado base con mezcla 0.1. Con 0.3, el hilo de gap
  pequeño oscilaba ~1 e durante cientos de iteraciones.

**Referencias de los desplazamientos.**
- Como el hueco se repite en cada celda y la suma de Ewald quita el término G = 0, la energía
  absoluta contiene una constante que solo depende del tamaño de la celda. Se dan solo
  desplazamientos entre celdas del mismo tamaño:
  - C 1s respecto a la media de los C de la pristine, ponderada por multiplicidad (un sitio por
    órbita);
  - N 1s respecto al N grafítico (g024 N24).
- **Sin calibración de N 1s.** `xu_chn` no tiene calibración de N 1s frente a ΔSCF. En otros
  conjuntos de tbkit, el método crudo da r = 0.993 y RMS 1.16 eV para N 1s, y r = 0.95 y RMS 1.07 eV
  para C 1s. Por eso se interpretan el orden y la separación entre sitios, no los valores absolutos.
- **Eje de energía de enlace.** La figura de XPS lleva un eje superior que suma una constante de la
  literatura a los desplazamientos: N grafítico = 401.1 eV y C sp² medio = 284.5 eV [8]. No se
  ajusta nada y no se usa ningún espectro propio. Los valores de ese eje heredan el error del
  modelo (RMS ~1 eV sin calibrar) y suponen que el N grafítico de la hélice tiene la energía de
  enlace del grafeno dopado.

---

## 11. Validación con DFT

### 11.1 Puntos simples PBE sobre las geometrías de tbkit (L1 y L3)

**Ajustes de GPAW** [4]:
- LCAO con base dzp, PBE [5], rejilla h = 0.2 Å.
- k = (1, 1, 4) y ocupaciones de Fermi–Dirac con 0.05 eV.
- Convergencia de densidad 10⁻⁵.
- Misma celda que tbkit.
- Se calculó un SCF con fuerzas por estructura, sin relajar.

Resultados (`../legion/helix480/compare.json` y `../legion/helix480_dopants/compare.json`):

| Estructura | Gap tbkit (eV) | Gap PBE (eV) | f_max PBE cerca del N (eV/Å) | f_rms PBE cerca / lejos (eV/Å) |
|---|---|---|---|---|
| pristine | 0.549 | 0.371 (0.338 en el camino Γ–Z) | 1.55 (en toda la hélice) | 0.78 (en toda la hélice) |
| g024 | 0.337* | 0.018* | 1.56 | 0.79 / 0.77 |
| a031_h037 | 0.398 | 0.297 | 1.99 | 0.94 / 0.76 |
| p037_038 | 0.514 | 0.358 | **7.92** | 1.57 / 0.77 |
| q029_034_030 | 0.406* | 0.231* | 1.44 | 0.75 / 0.79 |
| g027 | — | 0.065* | 1.63 | 0.90 / 0.76 |
| a037_h031 | — | 0.296 | 1.75 | 0.93 / 0.76 |
| p026_113 | — | 0.314 | 4.67 | 1.62 / 0.76 |
| g017 | — | 0.010* | 1.72 | 0.90 / 0.76 |
| q028_027_023 | — | 0.060* | 1.52 | 0.73 / 0.78 |

\* Número impar de electrones (ver sección 9).

En q029_034_030, la f_max de toda la hélice (3.23 eV/Å) está lejos del dopante; cerca del N es 1.44 eV/Å. Los gaps de tbkit de los sitios secundarios no se calcularon (—).

**Interpretación.**
- **Fondo de fuerzas:** en la pristine, PBE da una fuerza rms uniforme de 0.78 eV/Å. Es la firma
  de la red de Xu, un 0.8 % más corta que la de PBE (en grafeno, a = 2.4556 Å frente a 2.4745 Å;
  sección 11.4). Solo se interpretan las fuerzas que destacan sobre ese fondo.
- **g024 y q029_034_030:** las fuerzas cerca del dopante no destacan sobre el fondo.
- **Amina:** lo supera ligeramente (sección 11.2).
- **Piridínico:** lo supera por un factor de 5 (sección 11.3).
- **Orden dentro de un motivo** (ΔE respecto al mejor sitio de tbkit, tbkit / PBE):

  | Motivo | Sitio | ΔE tbkit (eV) | ΔE PBE (eV) |
  |---|---|---|---|
  | N grafítico | g027 frente a g024 | +0.060 | +0.038 |
  | amina | a037_h031 frente a a031_h037 | +0.017 | +0.085 |
  | piridínico | p026_113 frente a p037_038 | +2.61 | +1.01 |
  | N grafítico | g017 frente a g024 | +0.077 | −0.014 |
  | N en pentágono | q028_027_023 frente a q029_034_030 | +0.99 | +0.97 |

  El orden se mantiene en los cuatro motivos; la única inversión (g017 frente a g024) es de 14 meV, dentro de la precisión. El N en pentágono tiene una preferencia de sitio fuerte y cuantitativamente reproducida (0.99 frente a 0.97 eV). En el grafítico y la amina, las diferencias
  son de decenas de meV en ambos métodos. En el piridínico, la magnitud no es comparable: los dos
  sitios se calcularon con la divacancia colapsada de `xu_chn`, y el segundo también supera el fondo
  de fuerzas (4.67 eV/Å).

### 11.2 Fragmento de la amina

**Construcción del fragmento.**
- La pared se recortó alrededor de C31 siguiendo el grafo de enlaces: búsqueda en anchura hasta
  6 enlaces, desenrollando la periodicidad axial y sin contactos con otras vueltas.
- Los enlaces cortados se taparon con H a 1.09 Å.
- Se relajaron con ambos métodos solo los átomos a ≤ 3 enlaces de C31 o C37; el resto quedó fijo.

**Ajustes.**
- GPAW: los mismos que en 11.1, pero sin periodicidad, con 6 Å de vacío y convergencia de densidad
  10⁻⁶.
- tbkit: `xu_chn` + SCC con kT = 0.05 eV.
- f_max de 0.03 eV/Å (GPAW) y 0.01 eV/Å (tbkit).
- Modos del centro por diferencias finitas con δ = 0.01 Å.

**Geometría** (`fragmento_amina/comparacion.json`):

| | hélice tbkit | fragmento tbkit | fragmento PBE |
|---|---|---|---|
| C31–N (Å) | 1.428 | 1.429 | 1.478 |
| C31–C37 (Å) | 1.610 | 1.620 | 1.707 |
| N–H (Å) | 1.037 | 1.037 | 1.040 |
| H–N–H (°) | 109.8 | 110.2 | 104.5 |
| C31–N–H (°) | 105.1 | 104.6 | 107.5 |
| piramidalización del N (°) | 40.6 | 40.4 | 40.4 |

**Lectura de la geometría.**
- El fragmento reproduce la geometría de la hélice en tbkit (diferencias ≤ 0.01 Å), así que el
  recorte no introduce artefactos.
- Frente a PBE, `xu_chn` da el enlace sencillo C–N 0.05 Å corto. Es el mismo error sistemático
  medido en la coil de 204 átomos (0.054 Å) y en el N sustitucional del diamante.
- El enlace C–C sp³ tensionado junto al grupo (C31–C37) sale 0.09 Å más corto que en PBE.

**Modos locales del NH₂:**

| Modo | tbkit (cm⁻¹) | PBE (cm⁻¹) | Diferencia |
|---|---|---|---|
| N–H simétrico | 3302 | 3335 | −1.0 % |
| N–H antisimétrico | 3374 | 3414 | −1.2 % |
| tijera H–N–H | 1448 | 1612 | −10.2 % |

El error de la tijera es la debilidad conocida de los conjuntos `xu_ch*` en las flexiones. Se mostró
que proviene de la base mínima y no es corregible por reajuste (`../vib_refit_xu_chno.json`).

### 11.3 Fragmento piridínico y geometría corregida

**Construcción del fragmento.**
- Búsqueda en anchura desde los cuatro N a la vez, hasta 6 enlaces.
- Se añadieron además los átomos externos enlazados a dos o más átomos del fragmento, para evitar
  tapas H que chocaran entre sí.
- Fragmento resultante: C₈₂H₁₆N₄, con 31 átomos libres (≤ 3 enlaces de algún N).
- Mismos ajustes que en 11.2.

**Fuerzas PBE sobre la geometría de tbkit.** Son grandes: 8.0 eV/Å en N40, 4.9 eV/Å en C37 y
2.9 eV/Å en N33. Coinciden con L3. Las de tbkit en esa misma geometría son ≤ 0.34 eV/Å.

**Distancias tras relajar** (Å):

| | hélice tbkit | fragmento tbkit | fragmento PBE |
|---|---|---|---|
| N33···N40 | 1.97 | 1.94 | 2.64 |
| N31···N72 | 2.55 | 2.62 | 3.01 |
| N40–C37 | 1.90 | 1.84 | 2.21 |
| N40···N72 | 2.27 | 2.26 | 2.28 |

**Lectura.** `xu_chn` colapsa la divacancia N₄V₂: acerca dos N piridínicos a 1.97 Å y forma un
contacto N–C de 1.90 Å. PBE la reabre, y la relajación baja la energía del fragmento en 2.55 eV. La
causa está en el dominio del ajuste: el conjunto nunca vio pares N···N entre 1.5 y 2.6 Å (el
intervalo N–N muestreado es 1.07–1.52 Å), justo la distancia de dos N piridínicos enfrentados.

**Geometría corregida.**
- Los desplazamientos PBE de los 31 átomos libres (posición en el fragmento PBE menos posición en el
  fragmento original) se sumaron a las posiciones de la hélice:
  `estructuras/p037_038_pbe.extxyz`.
- Resultado: N33–N40 2.639 Å, N31–N72 3.015 Å, N40–C37 2.214 Å; distancia mínima entre átomos
  1.336 Å.
- No es un mínimo PBE de la hélice completa, pero elimina el colapso.
- Sobre esta geometría se recalculó el XPS de tbkit (`fragmento_piridinico/xps_pbe.json`). Los N 1s
  pasan de −2.31/−1.83 eV a −2.24/−2.11 eV (N31/N40), y el piridínico sigue siendo el N 1s de menor
  energía de enlace de los cuatro motivos.
- Los espectros vibracionales del piridínico se calcularon sobre la geometría colapsada. Por eso se
  presentan marcados (†) como un límite del modelo, no como una predicción.

### 11.4 Calibración de frecuencias con la banda G del grafeno

**Cálculo.**
- Grafeno con celda primitiva de dos átomos.
- Parámetro de red de equilibrio de cada método por ajuste parabólico de la energía en 5 puntos
  (paso 0.01 Å).
- Modo G (par óptico en el plano en Γ) por diferencias finitas con δ = 0.005 Å.
- kT = 0.05 eV en los dos métodos (el valor de la hélice).

**tbkit** (`xu_chn`, en carbono idéntico a Xu):
- a = 2.4556 Å.
- La frecuencia G converge con la malla k por la anomalía de Kohn: 1667.3 (24 × 24), 1683.8 (48),
  1685.8 (64), 1685.6 (96) y 1685.6 cm⁻¹ (128).
- Se toma ω_G = 1685.6 cm⁻¹.

**GPAW** (LCAO dzp, PBE, h 0.2 Å, 15 Å de vacío, sin simetría puntual porque los desplazamientos
la rompen):
- a = 2.4745 Å.
- ω_G = 1607.3/1598.7 cm⁻¹ con k = 36 × 36. La pequeña separación del par degenerado es ruido
  numérico de las diferencias finitas sin simetría.

**Factores de escala** (`calibracion_G/calibracion_G.json`):
- Experimento/tbkit = 1582/1685.6 = **0.9385**, con ω_G experimental = 1582 cm⁻¹ [6].
- PBE/tbkit = 0.954 (componente alta) o 0.951 (media del par). Coincide con el factor medido
  directamente sobre los modos G de la coil de 204 átomos frente a GPAW (0.950). Esa coincidencia
  indica que el factor depende del modelo y no de la estructura, y que se transfiere a la red curva
  con pentágonos y heptágonos.

**Uso.**
- El factor 0.9385 se muestra como un eje secundario en las figuras.
- Las frecuencias, los espectros y los archivos de datos se dan siempre sin escalar.
- No se aplica a la región N–H (> 3000 cm⁻¹), cuyo error es distinto (sección 11.2).

### 11.5 XPS ΔSCF (L4, completo) y Raman estático (L5)

**L4: XPS por ΔSCF con GPAW** (`../legion/helix480_xps`).
- Diez huecos 1s, con setups de hueco completo y sin carga añadida (el setup ya lleva el +1).
- LCAO dzp, PBE, h 0.2 Å, k (1, 1, 2), Fermi–Dirac 0.05 eV, sobre las mismas cinco estructuras. El
  piridínico usa la geometría corregida de 11.3.
- Sitios N 1s: g024 N24 (referencia), amina N480, q029 N33 y piridínico N31 y N40.
- Sitios C 1s: pristine C2 (referencia) y C38, q029 C29 (sp³), amina C31 y piridínico C27.
- **Resultado N 1s (completo).** Desplazamientos GPAW respecto a g024 N24: amina −0.51, N en
  pentágono −0.22, piridínico N31 −2.52 y N40 −2.57 eV. Frente a tbkit: r = 0.95 y RMS 0.40 eV en
  4 sitios. La separación del piridínico se confirma; el orden entre amina y N en pentágono, que
  difieren en 0.3 eV, se invierte en tbkit.
- **Resultado C 1s (completo).** Respecto a pristine C2: q029 C29 +1.99, amina C31 +1.03,
  piridínico C27 −0.38 y pristine C38 −0.75 eV. Frente a tbkit: r = 0.96 y RMS 0.66 eV; el orden de
  los C sp³ se mantiene y tbkit comprime la escala (los C sp³ salen 1.6–2.5 veces más desplazados en
  PBE).

**L5: Raman estático por campo finito con GPAW** (`../legion/helix480_raman`).
- Hasta tres modos por dopante: el local más intenso, el más intenso en total y un control débil.
  El piridínico no se calcula: sus modos salen de la geometría colapsada (11.3).
- Para cada modo se calcula ∂α/∂Q en el plano (xx, yy, xy) con ±s·L_k (el átomo que más se mueve se
  desplaza 0.01 Å) y campos de 0.005 V/Å.
- Fermi–Dirac 0.01 eV y k (1, 1, 2).
- Se compara con el ∂α/∂Q estático (ω = 0) de tbkit en los mismos modos y desplazamientos. GPAW no
  da la resonancia, de modo que esta comparación valida el orden de las actividades, no las
  intensidades resonantes.
- **Primer modo (amina, modo 1259, 1537 cm⁻¹).** El ∂α/∂Q estático de tbkit que se había preparado
  (partículas independientes, sin campos locales) no coincide con GPAW: actividad 0.30 de la de
  GPAW y signos opuestos en yy y xy. El diagnóstico (`scripts/l5_campo_tbkit.py`,
  `l5_campo/amina_a031_h037_1259.json`) muestra que la causa es la falta de apantallamiento:
  - α en el plano: partículas independientes ~5900–6300 Å³; tbkit por campo finito con cargas
    autoconsistentes 1258 Å³; GPAW 1139 Å³.
  - ∂α/∂Q sin apantallar es inestable: −730/−933/+362 en estas geometrías frente a −3.8/+14.8/−5.4
    con el desplazamiento de modes.json.
  - ∂α/∂Q apantallado (xx, yy, xy): −57/−57/−5 frente a GPAW −19/−23/+6.5. Los componentes
    dominantes tienen el signo correcto, pero son ~2.7 veces más grandes; la actividad, ~6.6 veces.
  - Consecuencia: las intensidades del Raman resonante (respuesta periódica de partículas
    independientes, sin campos locales) no están validadas en el plano perpendicular al eje. El IR
    no tiene este problema: sus cargas de Born se calculan por campo finito con cargas
    autoconsistentes (§7).
- **Segundo modo (N grafítico, modo 955, 1208 cm⁻¹).** Sin apantallar, tbkit da ∂α/∂Q 50 veces el
  de GPAW (−1206/−1120/+188 frente a −24/−26/+3), con la hélice casi metálica (gap PBE 0.018 eV).
  Apantallado: −57/−51/+0.2, y α en el plano 1265–1318 Å³ frente a 1147–1161 Å³ de GPAW. Con los
  dos modos, el ∂α/∂Q apantallado de tbkit tiene el signo de GPAW en los componentes dominantes y
  un tamaño 2.2–2.7 veces mayor (actividad 4.7–6.6 veces). Que el factor sea parecido en los dos
  modos sugiere un error de escala más que de orden; con dos modos no se puede afirmar.
- **Tercer modo (N en pentágono, modo 1252, 1538 cm⁻¹): la prueba del signo.** GPAW da el signo
  contrario a los otros dos modos (+23.5/+36.4/−3.9). tbkit apantallado lo reproduce (+32/+28/−4.7),
  con una actividad igual a la de GPAW (cociente 0.97). Sin apantallar daba +806/+1713/−236.
  **Ronda 1, conclusión:** apantallado, tbkit acierta el signo de los componentes dominantes en los
  3 modos; el tamaño va de 1 a 2.7 veces el de GPAW (actividad de 1 a 6.6 veces). El factor no es
  uniforme, así que no se puede usar una sola escala. Predicciones a ciegas de la Ronda 2 en
  `l5_campo/`, fijadas antes de que GPAW las calcule.
- **Ronda 2, primer modo (amina, modo 1388, 1681 cm⁻¹; el más intenso del Raman resonante de
  tbkit).** La predicción a ciegas falla: tbkit apantallado −86.5/−83.0/−13.9, GPAW −1.0/−1.3/+0.4
  (sin apantallar, −726/−927/+359). En el plano, PBE da este modo casi inactivo en el límite
  estático y tbkit no. Como GPAW no da la componente a lo largo del eje (zz), no se sabe si la
  actividad resonante de tbkit de este modo viene de ahí. Lectura: el apantallamiento de tbkit
  (solo cargas; los dipolos intraatómicos no se apantallan en sistemas periódicos) no basta para
  las intensidades en el plano.
- **Ronda 2, segundo modo (N grafítico, modo 1252, 1540 cm⁻¹).** La predicción a ciegas acierta
  el signo: tbkit apantallado +52.0/+60.6/+7.8, GPAW +34.4/+35.1/+0.2 (sin apantallar,
  +983/+894/−125); tamaño 1.5–1.7 veces. Reproduce además el cambio de signo respecto al modo 955
  del mismo dopante (−57/−51 → +52/+61; GPAW −24/−26 → +34/+35). Balance de los 5 modos con GPAW:
  signo correcto en 4, factor 1–2.7 en los activos, y un modo (amina 1388) que tbkit da activo y
  PBE inactivo.
- **Bordes abiertos (`tbkit.dipoles.polarizability_wire`, `scripts/l5_hilo_tbkit.py`, `l5_hilo/`).**
  El α por campo finito de los puntos anteriores usaba el SCC periódico, cuyo γ de Ewald trata el
  vacío alrededor de la hélice como una supercelda: en un campo transversal, cada hélice siente los
  dipolos inducidos de sus imágenes, a ~44 Å (contorno tinfoil). Se repitió sumando cada interacción
  solo sobre las imágenes a lo largo del eje (`dipoles.wire_kernel`; la cola de línea de carga,
  igual para todo par, se resta y no la siente ningún cambio neutro), en dos variantes: solo cargas,
  y completa (cargas, dipolos intraatómicos y polarizabilidad extra, apantallados entre sí). Kernel
  convergido en las imágenes (300 frente a 600: 10⁻⁶ relativo); una molécula en una celda larga da su
  α finito y el resultado no depende del vacío (tests de tbkit). k = 2 a lo largo del eje, kT 0.05 eV,
  campo 0.005 V/Å.
  - α en el plano: 790–816 Å³ (cargas) y 840–875 Å³ (completa), frente a 1258–1340 Å³ en la caja y
    1139–1205 Å³ de GPAW. La caja inflaba α ~60 % y ∂α/∂Q ~2.8 veces, casi igual en todos los modos.
  - ∂α/∂Q (xx/yy/xy, Å²/amu^½):

  | Modo | tbkit, bordes abiertos (completo) | tbkit, caja 3D | GPAW |
  |---|---|---|---|
  | amina 1259 | −20.7/−20.0/−2.0 | −57/−57/−5 | −19.0/−23.1/+6.5 |
  | amina 1388 | −32.1/−29.3/−5.1 | −86.5/−83.0/−13.9 | −1.0/−1.3/+0.4 |
  | grafítico 955 | −21.0/−17.9/+0.2 | −57/−51/+0.2 | −24.2/−25.5/+2.6 |
  | grafítico 1252 | +19.1/+21.0/+2.8 | +52.0/+60.6/+7.8 | +34.4/+35.1/+0.2 |
  | pentágono 1252 | +11.3/+9.6/−1.8 | +32/+28/−4.7 | +23.5/+36.4/−3.9 |
  | pentágono 1378 | +15.7/+16.2/+6.0 | +42.9/+47.8/+16.8 | +9.2/+3.0/−0.0 con ±s (§11.6) |
  - Los dipolos intraatómicos y la polarizabilidad extra cambian ∂α/∂Q menos de un 2 %.
  - **Conclusión.** El exceso de 1–2.7 veces de las rondas anteriores era la supercelda. Con bordes
    abiertos, el tamaño es 0.35–1.0 veces el de GPAW (amina 1259 0.97, grafítico 955 0.78,
    grafítico 1252 0.58, pentágono 1252 0.35) con el signo correcto en los 4 modos activos. La amina
    1388 sigue fallando (−32/−29 frente a −1.0/−1.3), así que no es la caja ni el apantallamiento.
    Ese modo no mueve la amina: su peso a menos de 10 Å del N es 0.00 (participación ~76 átomos, 69 %
    en el lado opuesto de la hélice); es un modo de la red de carbono. La causa sigue sin
    identificar. La predicción a ciegas del pentágono 1378 con bordes abiertos
    queda fijada en la tabla antes de que GPAW la calcule.
  - El Raman resonante de la sección 4 sigue usando la α periódica de partículas independientes;
    la versión resonante con bordes abiertos no existe aún en tbkit.
- **Ensanchamiento electrónico (`scripts/l5_kt_tbkit.py`, `l5_hilo/kt/`,
  `l5_hilo/pruebas_amina_1388/`).** Todo lo anterior usaba kT 0.05 eV, el del estudio; GPAW usa
  0.01. Los gaps de tbkit de las hélices dopadas son 0.34–0.41 eV, y en el grafítico y el
  pentágono el nivel del N está a menos de 0.02 eV de E_F, así que la ocupación térmica entra en
  la respuesta. Con kT 0.01 (bordes abiertos, cargas):

  | Modo | tbkit kT 0.01 | GPAW | A_tbkit/A_GPAW |
  |---|---|---|---|
  | amina 1259 | −9.4/−10.8/+2.7 | −19.0/−23.1/+6.5 | 0.22 |
  | amina 1388 | −2.1/−2.1/+0.1 | −1.0/−1.3/+0.4 | inactivo en los dos |
  | grafítico 955 | −17.2/−15.7/−0.4 | −24.2/−25.5/+2.6 | 0.43 |
  | grafítico 1252 | +15.6/+16.3/+1.1 | +34.4/+35.1/+0.2 | 0.21 |
  | pentágono 1252 | +16.5/+22.8/−1.4 | +23.5/+36.4/−3.9 | 0.42 |

  - El fallo de la amina 1388 era el ensanchamiento: el mismo desplazamiento sobre la pristine da
    −26/−27 con kT 0.05 y −2.1/−2.2 con 0.01. La malla de k no influye (k = 4 igual que k = 2:
    bandas planas a lo largo del eje).
  - Con kT 0.01, el signo es correcto en los 4 modos activos, el modo inactivo sale inactivo, y el
    tamaño queda uniformemente bajo (amplitud 0.45–0.65 veces la de GPAW), coherente con un α
    en el plano ~35 % menor (750 frente a 1150 Å³): un defecto de escala de la base mínima, no de
    orden. No se reescala (regla de tbkit).
  - IR con kT 0.01 (`ir_hilo/*_kt0.01.json`): el total cambia −1 % a +15 % y la forma se conserva
    (r 0.96–0.98). El ensanchamiento pesa en la respuesta Raman, casi nada en el IR.
  - Criterios de la fase 3 y predicciones a ciegas fijadas antes de GPAW:
    `validation/legion/helix480_raman/CRITERIOS_F3.md` (pentágono 1378 con kT 0.01:
    +34.1/+21.3/+12.1; Ronda 3 en `prediccion_ronda3.json`).

### 11.6 Fase 3: barras de error de la referencia, fragmentos y prueba a ciegas

Criterios, conjuntos y predicciones se fijaron antes de cada cálculo de GPAW
(`validation/legion/helix480_raman/CRITERIOS_F3.md`, 21-dic, con anexos fechados; las predicciones
llevan el SHA-256 de cada geometría). El modelo no se tocó en ningún punto. Todos los números de
GPAW de esta sección se recalcularon aquí desde los dipolos subidos por la Legión.

**Criterios.** Sobre ∂α/∂Q estático en el plano (bordes abiertos, solo cargas, kT 0.01 eV, k = 2),
con la actividad A = xx² + yy² + 2·xy²; un modo es activo si su A de GPAW es al menos 0.05 veces la
mayor A de GPAW de su conjunto. (1) Signo correcto en los componentes de los modos activos. (2) A
de tbkit dentro de un factor 2 de la de GPAW en los modos activos. (3) Ninguna banda falsa: ningún
modo inactivo en GPAW con A de tbkit de modo activo. Conjunto de desarrollo: los cinco modos de
§11.5 (amina 1259 y 1388, grafítico 955 y 1252, pentágono 1252). Conjunto de prueba, a ciegas:
pentágono 1378 y la Ronda 3 (amina 1143, grafítico 0976, pentágono 1325).

**Desarrollo.** Criterio 1: se cumple (4 de 4 activos). Criterio 2: falla (A de tbkit entre 0.21 y
0.43 veces la de GPAW, uniformemente bajo). Criterio 3: se cumple (la amina 1388 sale inactiva en los
dos códigos con kT 0.01).

**Prueba a ciegas** (dα/dQ xx/yy/xy, Å²/amu^½):

| Modo | GPAW | tbkit | A GPAW | A tbkit |
|---|---|---|---|---|
| amina 1143 (1386 cm⁻¹) | +0.11/+1.10/−0.14 | +0.25/+0.00/−0.19 | 1.3 | 0.13 |
| grafítico 0976 (1241 cm⁻¹) | +1.82/+2.22/+1.96 | +3.78/+3.26/+1.63 | 15.9 | 30.2 |
| pentágono 1325 (1628 cm⁻¹) | −2.16/+5.23/−1.63 | −0.88/−3.28/−0.99 | 37.3 | 13.5 |
| pentágono 1378 (1681 cm⁻¹), ±s | +9.18/+3.04/−0.01 | +34.1/+21.4/+12.1 | 93 | 1905 |

- Los cuatro modos resultaron débiles en GPAW (A entre el 0.1 y el 2 % de los modos activos de
  desarrollo, ~1000–2400). Ningún modo del conjunto de prueba es activo, así que **los criterios 1
  y 2 no se evaluaron a ciegas**; es un defecto del diseño (los tres de la Ronda 3 se eligieron como
  controles débiles y el 1378 resultó débil) que se declara aquí. La prueba informa del criterio 3
  y de los signos en modos débiles.
- Grafítico 0976: los tres signos correctos y A dentro del factor 2 (1.9). Pentágono 1325: yy, el
  componente dominante, con el signo cambiado. Amina 1143: dentro del ruido.
- Pentágono 1378: con ±s, tbkit ×20 (banda falsa); se comprobó que no depende del paso (abajo).

**Linealidad de la referencia (F3-1, pentágono 1378).** Con el campo a la mitad (0.0025 V/Å), α(+s)
cambia ≤ 0.08 %: la respuesta es lineal en el campo. El paso doble (±2s, s = 0.183 amu^½·Å) dio en
+2s un α muy distinto (xx +39, yy −26 Å³), que primero se leyó como no linealidad en Q. La
comprobación de Maxwell lo descarta: ∂μ_y/∂E_x y ∂μ_x/∂E_y deben coincidir, y coinciden a ≤ 0.06 Å³
en todas las geometrías de la amina y el grafítico y a −0.5 Å³ (sistemático, proporcional al campo)
en las del pentágono, pero en +2s difieren en −68 Å³. Los cuatro elementos de α en +2s se desvían
juntos. La causa, encontrada en los registros de GPAW, es un error del guion de esa variante
(`gpaw_alpha_f3.py`): los SCF con campo x e y de +2s se calcularon en la geometría −2s (la posición
de cada átomo en sus registros es la de −2s, y su energía la de −2s), así que α(+2s) mezclaba el
dipolo sin campo de +2s con los dipolos con campo de −2s. El guion está corregido; el −2s es
válido. Sin el +2s, α en
−2s, −s y +s es casi lineal: **no hay prueba de no linealidad** y el veredicto del 1378 sin espín
es el de ±s (tbkit ×20). tbkit, en las mismas geometrías, es lineal (A = 1884, 1905 y 1956 con ±s/2,
±s y ±2s, `scripts/l5_escala_tbkit.py`). Desde entonces, toda geometría de GPAW pasa la comprobación
de Maxwell antes de entrar en una derivada (desviación > 1 Å³ respecto de su modo: no válida).

**Niveles cerca de E_F.** Los electrones de valencia son 1928 en la amina (par), 1921 en el
grafítico y 1917 en el pentágono (impares). En kz = 1/4, el k de GPAW (tbkit usaba kz = 0 y 1/2; con
los k de GPAW, dα/dQ del 1378 y del 1252 no cambia, `l5_hilo/kmp/`), ε − E_F en +s/−s:

| Banda | tbkit 1378 | GPAW 1378 | tbkit 1252 |
|---|---|---|---|
| 957 | −0.455/−0.495 | −0.368/−0.389 | −0.476/−0.485 |
| 958 (semilleno) | 0/0 | 0/0 | 0/0 |
| 959 | +0.075/+0.091 | +0.123/+0.128 | +0.082/+0.085 |
| 960 | +0.106/+0.111 | +0.136/+0.149 | +0.106/+0.111 |

- El hueco 958→959 de tbkit es 0.6 veces el de GPAW, y el 1378 lo mueve 0.016 eV en tbkit frente a
  0.005 en GPAW.
- En el grafítico 0976 el semilleno es el único nivel a ±0.15 eV de E_F; en el pentágono 1325 el
  959 está a +0.084 eV, como en el 1378 (`l5_hilo/niveles/`). Los fallos de la prueba caen en el
  sistema con un nivel vacío a menos de 0.1 eV del semilleno, no en cualquier sistema impar.

**Fragmentos y segundo código** (`validation/legion/fragmentos_alpha/TABLA_CORONENO.md`). Coroneno,
modo G (dα/dQ xx + yy frente a GPAW FD con h 0.18 Å):
- GPAW FD convergida: h 0.15 cambia α y dα/dQ < 0.1 %.
- GPAW LCAO dzp (la base de L5): 0.97 en el plano; α en el plano −8 %; α_zz −36 %; fuera del plano,
  dα/dQ_zz de la respiración −66 %.
- Quantum ESPRESSO (PBE, SSSP, sierra con corrección de dipolo): corte convergido (60 frente a
  80 Ry, ≤ 3 %); caja no convergida: 0.82 en la caja de GPAW y 0.89 con 8 Å más de vacío, hacia FD.
  No se extrapola (dos tamaños).
- tbkit: 1.28 en el G, 0.97 en la respiración, α en el plano +1.4 %. En un fragmento grafénico
  cerrado tbkit está bien; lo que falla en la hélice es propio de la hélice dopada.
- Sesgo de la dzp en la hélice: las normales de los anillos dan ⟨n_z²⟩ = 0.52, así que cada
  componente xx/yy lleva ~24 % de respuesta fuera del plano local. Orden de magnitud: la referencia
  dzp infravalora α del plano en ~15 % y A en ~30 %, según el modo. La referencia corregida sería
  mayor: en desarrollo, tbkit quedaría aún más bajo y el fallo del criterio 2 es, si acaso, más
  grave.

**Espín.** Sin polarización de espín, el pentágono queda con un nivel semilleno, que no es
el estado fundamental de un radical. GPAW con espín libre en el 1378 (±s y ±s/2, 12 SCF,
`cola_espin.sh` y `cola_espin_mitad.sh`); criterios fijados antes en `CRITERIOS_ESPIN.md`: el estado
con espín cuenta si M ≥ 0.1 μB y la energía extrapolada baja más de 1 meV en ±s; su A se usa solo si
dα/dQ con ±s/2 y ±s coinciden, comparando solo componentes por encima de 3σ numérica (σ de α por
geometría 0.15 Å³, de la comprobación de Maxwell; fijada antes del resultado de ±s/2). ±s terminado
(6 SCF): M = 0.9998 μB en todos; energía −47.1 (+s) y −46.9 meV (−s) frente a sin espín: el estado
con espín es el fundamental. El semilleno se separa en 958↑ −0.09 y 958↓ +0.09 eV; el grupo vacío
sigue a +0.11-0.22 eV, así que los denominadores pequeños se atenúan sin desaparecer. dα/dQ =
+2.13/+1.05/+0.36 (3.7σ, 1.8σ, 0.6σ), A = 5.9 frente a 93 sin espín. El ±s/2 se detuvo sin terminar
(decisión de Luis, 1-ene): con la mitad de la señal ningún componente superaría 3σ y el criterio de
linealidad saldría indeterminado por construcción. Según lo fijado, la linealidad con espín queda
sin comprobar y A = 5.9 ± 2.9 (σ propagada) se reporta como cota, no entra en el criterio 3. El
veredicto del 1378 no depende de ello: para revisarlo, A con espín tendría que llegar a 957.

**Figuras** (`scripts/figura_fase3.py`): `figuras/fase3_actividad.png` (A de tbkit frente a A de GPAW,
desarrollo y prueba) y `figuras/fase3_alfa_q.png` (α(Q) del 1378 en los dos códigos; el +2s de
GPAW, marcado como no válido); en inglés,
`fase3_activity_en.png` y `fase3_alpha_q_en.png`.

**Lo que no se calculó.** Una Ronda 4 con modos activos y la caja +16 Å de QE se prepararon y se
retiraron (uso de la Legión limitado a lo imprescindible). La Ronda 4 habría usado, además, las
geometrías piridínicas de xu_chn con la divacancia colapsada (§11.3), donde un acierto no diría nada
del piridínico real.

---

## 12. Errores y limitaciones del modelo

| Magnitud | Error de `xu_chn` | Fuente |
|---|---|---|
| Parámetro de red del carbono | −0.8 % frente a PBE-dzp | 11.4; fondo de fuerzas PBE de 0.78 eV/Å en la geometría de tbkit |
| Frecuencias C–C (banda G) | +6.5 % frente al experimento, +4.9 % frente a PBE | 11.4 |
| Enlace sencillo C–N | −0.05 Å | 11.2; coil de 204 átomos |
| Flexión H–N–H | −10 % | 11.2 |
| Estiramientos N–H | −1 % | 11.2 |
| Divacancia N₄V₂ | colapsada (N···N 1.97 Å frente a 2.64 Å en PBE) | 11.3 |
| Gap | +0.18 eV frente a PBE (pristine) | 11.1 |
| N 1s | RMS 0.40 eV frente a ΔSCF; separaciones < 0.5 eV no resueltas | 11.5 |
| C 1s | escala comprimida 1.6–2.5× en los C sp³ frente a ΔSCF (RMS 0.66 eV) | 11.5 |
| α estático en el plano (bordes abiertos) | −26 % frente a GPAW | 11.5 |
| ∂α/∂Q estático en el plano (bordes abiertos, kT 0.01) | A 0.21–0.43× GPAW en desarrollo (criterio 2 falla), signo correcto en 4 de 4 activos; a ciegas: banda falsa en el pentágono 1378 (×20) | 11.5, 11.6 |
| Niveles sobre un semilleno (pentágono) | primer nivel vacío a 0.075 eV frente a 0.123 en PBE, 3× más sensible al modo | 11.6 |

**Otras aproximaciones.**
- **Período fijo:** sin van der Waals, c no se optimiza.
- **Hessiana incrustada:** las constantes de fuerza a más de 6 Å del dopante son las de la pristine.
- **Raman:** solo un subconjunto de modos en las estructuras dopadas (sección 6.2).
- **Resonancias:** se evalúan con las energías de transición del modelo.
- **Electrones impares:** sin polarización de espín en tbkit; GPAW con espín solo en el pentágono 1378, ±s (§11.6).

Ninguno de estos errores se corrigió reajustando el modelo a la hélice: los parámetros son los del
conjunto publicado en tbkit, y cada error se declara junto al resultado al que afecta.

---

## 13. Presentación de los espectros

- **Raman:** lorentzianas de FWHM 12 cm⁻¹ en la figura comparativa (10 y 60 cm⁻¹ en la de origen de
  modos), en una malla de 1 cm⁻¹ entre 900 y 1900 cm⁻¹.
- **IR:** FWHM 10 cm⁻¹ entre 50 y 3500 cm⁻¹, en km/mol por cm⁻¹.
- **Escala común:** en cada panel, todas las curvas comparten la escala de la pristine (su máximo
  = 1), para que los cambios de intensidad absoluta sean visibles.
- **Archivos:** `dopados/spectra_broadened.csv` (curvas sin normalizar) y
  `dopados/spectra_lines.csv` (líneas sin ensanchar) permiten rehacer las figuras con cualquier
  programa.

---

## 14. Programas

- **tbkit 0.1.0:** este repositorio, `packages/tbkit`.
- **ASE 3.29.0** [7], **NumPy 2.4.6** y **SciPy 1.17.1**.
- **GPAW 26.11.0** [4] para los fragmentos y el grafeno. En los cálculos de la Legion, la versión
  consta en el encabezado de cada archivo de salida.
- **nanocarbon_lab:** construcción de candidatos.
- **Reproducibilidad:** cada paso es reanudable y deja su resultado en un archivo. Los scripts
  exactos que produjeron cada número están en `scripts/`.

---

## Referencias

1. C. H. Xu, C. Z. Wang, C. T. Chan, K. M. Ho, *J. Phys.: Condens. Matter* **4**, 6047 (1992).
2. M. Elstner *et al.*, *Phys. Rev. B* **58**, 7260 (1998).
3. A. Gillet, M. Giantomassi, X. Gonze, *Phys. Rev. B* **88**, 094305 (2013).
4. J. J. Mortensen *et al.*, *J. Chem. Phys.* **160**, 092503 (2024); A. H. Larsen *et al.*,
   *Phys. Rev. B* **80**, 195112 (2009) (LCAO).
5. J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
6. A. C. Ferrari *et al.*, *Phys. Rev. Lett.* **97**, 187401 (2006).
7. A. H. Larsen *et al.*, *J. Phys.: Condens. Matter* **29**, 273002 (2017).
8. T. Susi, T. Pichler, P. Ayala, *Beilstein J. Nanotechnol.* **6**, 177 (2015).
