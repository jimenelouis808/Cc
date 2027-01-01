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

## Ajustes de tbkit (fijados antes de la Ronda 3)

- kT = 0.01 eV, el de GPAW. Con 0.05 eV (el del estudio), la amina 1388 daba −32/−29 frente a
  GPAW −1.0/−1.3; con 0.01, −2.1/−2.1 (`l5_hilo/pruebas_amina_1388/`). Los gaps de tbkit de las
  hélices dopadas son 0.34–0.41 eV y el N grafítico y el del pentágono tienen el nivel donor a
  menos de 0.02 eV de E_F, así que el ensanchamiento entra en la respuesta. Las predicciones de
  la Ronda 3 se dan con kT 0.01 (y, como referencia, 0.05).

## Conjuntos

- **Desarrollo** (vistos al decidir el modelo; se reportan aparte): Ronda 1 (amina 1259,
  grafítico 955, pentágono 1252) y Ronda 2 (amina 1388, grafítico 1252). La versión de tbkit con
  bordes abiertos se hizo después de ver estos resultados de GPAW. No se ajustó ningún parámetro.
- **Prueba** (predicción de tbkit commiteada, con el SHA-256 de las geometrías, antes de que GPAW
  calcule): pentágono 1378 de la Ronda 2 (bordes abiertos, commit feafc77) y los tres modos de la
  Ronda 3 (`l5_hilo/kt/` y `prediccion_ronda3.json`). Modelo fijo: `xu_chn`,
  `polarizability_wire` con cargas (los dipolos cambian ∂α/∂Q menos de un 2 %), bordes abiertos,
  k = 2, kT = 0.01 eV, campo 0.005 V/Å. La del pentágono 1378 de commit feafc77 era con kT 0.05;
  se añade la de kT 0.01 antes de que llegue GPAW, y se reportan las dos.

## Barra de error de GPAW (F3-1)

- Dos contribuciones, reportadas por separado (propuesta de la Legión): σ_campo = |Δ| entre el
  campo de 0.005 y el de 0.0025 V/Å (error numérico de la respuesta, escalado a ∂α/∂Q), y
  Δ_2s = la diferencia entre ±2s y ±s (error numérico del desplazamiento más la anarmonía real,
  que no son ruido). Solo σ_campo decide la regla: un componente de GPAW con |∂α/∂Q| < 3σ_campo
  cuenta como cero. Si Δ_2s es mayor que σ_campo, se reporta como anarmonía y no se usa para
  anular componentes.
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

**Anexo (21-dic, 22:00 UTC, antes de cualquier GPAW de prueba).** Con kT 0.01 eV, el ajuste
fijado arriba, los modos de desarrollo dan (∂α/∂Q xx/yy/xy; A_tbkit/A_GPAW):
amina 1259 −9.4/−10.8/+2.7 (0.22); amina 1388 −2.1/−2.1/+0.1 (inactivo en los dos);
grafítico 955 −17.2/−15.7/−0.4 (0.43); grafítico 1252 +15.6/+16.3/+1.1 (0.21);
pentágono 1252 +16.5/+22.8/−1.4 (0.42). Criterio 1: se cumple (4 de 4). Criterio 2: falla
(0 de 4; tbkit queda uniformemente bajo, A ×0.21–0.43, amplitud ×0.45–0.65). Criterio 3: se
cumple. Predicciones de prueba commiteadas en d46d597: pentágono 1378 +34.1/+21.3/+12.1 y la
Ronda 3 (`prediccion_ronda3.json`).

**Anexo (22-dic, 07:00 UTC): pentágono 1378, primera prueba a ciegas.** GPAW (Legión,
90a8a1b, 06:17 UTC, posterior a la predicción d46d597 de las 22:01 UTC): ∂α/∂Q xx/yy/xy =
+9.18/+3.04/−0.01, A = 93.5 (el 4.9 % del pentágono 1252, A = 1910). tbkit con kT 0.01, la
predicción fijada: +34.1/+21.3/+12.1, A = 1909, A_tbkit/A_GPAW = 20.4 (ln 3.02). Las otras dos
versiones, que no cuentan como prueba: kT 0.05, ×6.2; caja, ×50.
- Criterio 1 (signo de xx e yy): se cumple. xy no entra en el criterio, pero tbkit da +12 frente
  a 0 en GPAW.
- Criterio 2 (factor 2 en A): falla.
- Criterio 3 (bandas falsas): falla. Con todos los modos medidos hasta hoy, desarrollo y prueba
  juntos, el 1378 queda por debajo de 0.05 veces la mayor A de GPAW y es la mayor A de tbkit. La
  evaluación formal por conjunto se hace con la Ronda 3.
- El modelo no cambia: la Ronda 3 se juzga con el modelo congelado.

Lo que se sabía antes de este resultado y conviene dejar escrito, sin usarlo para ajustar nada:
- El 1378 se eligió como «el más intenso» según tbkit (caja, kT 0.05). Elegir por el máximo de un
  modelo sesga hacia sus sobreestimaciones.
- Los tres modos «el más intenso» de amina, pentágono y piridínico están en 1681 cm⁻¹: son el
  mismo modo de la red de carbono, apenas tocado por el dopante. El 80 % del desplazamiento del
  1378 está a más de 20 Å del N.
- En la amina (número par de electrones), kT 0.01 lo llevó a la escala de GPAW. En el pentágono
  (impar, nivel semilleno en E_F) lo empeora.
- Diagnósticos en curso, sin cambiar el modelo:
  - descomposición por regiones (`helix480/scripts/l5_regiones.py`);
  - niveles cerca de E_F en ± (`l5_niveles.py`).

**Diagnósticos del 1378 (22-dic, 11:00 UTC), terminados, sin cambiar el modelo.**
- Niveles (`l5_hilo/niveles/`): el pentágono tiene 1917 electrones. La banda 958 está semillena en
  E_F y la 959, vacía, queda a +0.075 eV (+s) y +0.091 eV (−s). El modo modula ese hueco un 20 %.
  Ambos niveles llevan ~5 % de peso en N (red de carbono). La amina (par) no tiene niveles a
  ±0.15 eV de E_F.
- Regiones (`l5_hilo/regiones/`, cáscaras por distancia al N; solo se mueve una región, ±δ). La
  suma de las regiones reproduce el modo completo (1378: xx 34.5 frente a 34.1; 1252: 16.5 frente
  a 16.5), así que la respuesta es aditiva y no hay cancelación entre regiones que tbkit pierda.

  | Cáscara (Å) | 1378: peso | 1378: xx/yy/xy | 1252: peso | 1252: xx/yy/xy |
  |---|---|---|---|---|
  | 0–8 | 0.04 | +0.3/+0.2/+1.0 | 0.39 | +8.6/+11.2/−2.2 |
  | 8–20 | 0.16 | +10.4/+0.6/−2.5 | 0.41 | +0.6/+0.8/−2.3 |
  | 20–28 | 0.79 | +23.5/+20.6/+13.5 | 0.20 | +7.3/+10.8/+3.1 |
  | ≥ 28 | 0.01 | +0.3/+0.0/+0.3 | 0.00 | −0.1/−0.0/−0.1 |

  La respuesta del 1378 viene de la red de carbono lejana (20–28 Å: 69 % de xx, 97 % de yy), no
  del entorno del N. Por unidad de desplazamiento, esa cáscara responde igual en los dos modos
  (xx/peso ≈ 30 en el 1378 y 37 en el 1252). El 1252, que tbkit reproduce, recibe la mitad de su
  respuesta del entorno del N.
- Lectura: el exceso del 1378 está en la respuesta de la red de carbono a un modo que modula el
  par de niveles frontera casi degenerado del sistema impar. No es un error local del N. Falta
  confirmar con los autovalores de GPAW cerca de E_F en 1378 ± (pedidos a la Legión).

**Cambio de protocolo (23-dic, 04:00 UTC), pedido por Luis, antes de que empiece F3-1.** No cambia
ningún criterio ni el modelo; cambia qué modo recibe la barra de error de GPAW y el orden.
- F3-1 pasa de la amina (1259 y 1388) al pentágono 1378: ±2s y campo 0.0025 V/Å. El veredicto de la
  única prueba a ciegas depende de que el valor débil de GPAW en ese modo (A = 93) sea robusto. La
  amina 1388 ya no está en disputa (inactiva en los dos códigos con kT 0.01) y la 1259 es fuerte: un
  10 % de error de GPAW en ellas no cambia ningún veredicto. La regla de σ_campo y Δ_2s se aplica
  igual, ahora al 1378.
- Orden: F3-2 (hecho) y QE → F3-4 Ronda 3 → F3-1 reducido → freno. F3-3 (vacío 5 Å, amina 1259) queda
  después del freno, solo con `F3_VACIO=1`: hace falta solo para publicar la referencia GPAW sola.
- Para la Ronda 3 no hay barra de error propia: si sus veredictos caen dentro de σ_campo del 1378
  escalado a su magnitud, se dirá.

**Niveles de GPAW frente a tbkit en el 1378 (24-dic, 01:00 UTC), sin cambiar el modelo.**
- tbkit muestreaba kz = 0 y 1/2 (malla centrada en Γ) y GPAW kz = ±1/4. Con los k de GPAW
  (`scripts/l5_kmp.py`, `l5_hilo/kmp/`), dα/dQ no cambia: 1378 +34.1/+21.4/+12.1 (antes
  +34.1/+21.3/+12.1), 1252 +16.5/+22.8/−1.4 (antes igual). La malla k queda descartada.
- Niveles en kz = 1/4 (ε − E_F, eV), +s / −s:

  | banda | tbkit 1378 | GPAW 1378 | tbkit 1252 |
  |---|---|---|---|
  | 957 | −0.455 / −0.495 | −0.368 / −0.389 | −0.476 / −0.485 |
  | 958 (semilleno) | 0 / 0 | 0 / 0 | 0 / 0 |
  | 959 | +0.075 / +0.091 | +0.123 / +0.128 | +0.082 / +0.085 |
  | 960 | +0.106 / +0.111 | +0.136 / +0.149 | +0.106 / +0.111 |

- Lectura: el hueco 958→959 de tbkit es 0.6 veces el de GPAW y el 1378 lo mueve 0.016 eV (GPAW
  0.005, el 1252 de tbkit 0.003). Un término |μ|²/ΔE cambia con Q como ΔΔE/ΔE²: 2.3 eV⁻¹ en tbkit
  frente a 0.32 en GPAW (×7), antes de los elementos de matriz. Cuadra con el exceso del 1378 y con
  que empeore al bajar kT. El exceso es de la estructura electrónica del modelo cerca de un nivel
  semilleno, no de la malla ni de la incrustación.

**Sesgo de la base dzp de la referencia en la hélice (24-dic), estimación sin cambiar criterios.**
- Coroneno (`fragmentos_alpha/TABLA_CORONENO.md`): la dzp frente a FD convergida da −8 % en α del
  plano y −36 % en α_zz; en dα/dQ, −3/−6 % en el plano y −66 % fuera del plano (respiración).
- Hélice: las normales de los anillos dan ⟨n_z²⟩ = 0.52, así que cada componente xx/yy lleva
  ~24 % de respuesta fuera del plano local. Orden de magnitud: la referencia GPAW-dzp infravalora
  α del plano en ~15 % y dα/dQ en ~15 % (A en ~30 %), según el modo. Un solo fragmento: es una
  estimación, no una corrección.
- Signo: la referencia corregida sería mayor. En los modos de desarrollo, donde tbkit ya queda
  bajo (α ~35 % bajo, A entre 0.21 y 0.43 veces en los 4 activos), tbkit quedaría aún más bajo
  (α ~45 %). El fallo del criterio 2 en desarrollo es, si acaso, más grave de lo que dice la
  tabla. Solo en el 1378 (tbkit ×20 alto) el sesgo va a favor de tbkit, y es despreciable ahí.

**Ronda 3, prueba a ciegas (27-dic), frente a la predicción de d46d597.** Recalculado aquí desde
los dipolos de la Legión (11cabf6). dα/dQ xx/yy/xy en Å²/amu^½; A = xx² + yy² + 2·xy².

| modo | GPAW | tbkit | A GPAW | A tbkit | tbkit/GPAW |
|---|---|---|---|---|---|
| amina 1143 | +0.11/+1.10/−0.14 | +0.25/+0.00/−0.19 | 1.3 | 0.13 | 0.10 |
| grafítico 0976 | +1.82/+2.22/+1.96 | +3.78/+3.26/+1.63 | 15.9 | 30.2 | 1.9 |
| pentágono 1325 | −2.16/+5.23/−1.63 | −0.88/−3.28/−0.99 | 37.3 | 13.5 | 0.36 |

- Criterio 3 (sin bandas falsas): se cumple en los tres; los tres son débiles en GPAW (A entre
  el 0.1 y el 2 % de los modos activos) y tbkit no infla ninguno. En todo el conjunto de prueba
  (1378 + Ronda 3): 1 banda falsa de 4 (el 1378).
- Signo: grafítico 0976, los tres correctos. Pentágono 1325: yy, el componente dominante, con
  signo cambiado (−3.28 frente a +5.23). Amina 1143: A ~1, dentro del ruido que medirá F3-1.
- Tamaño: el grafítico entra en el factor 2 (1.9) y el pentágono 1325 no (0.36).
- Defecto de diseño, declarado: los modos de la Ronda 3 se eligieron como «débiles (control)» y el
  1378 salió débil en GPAW. El conjunto de prueba no tiene ningún modo activo en GPAW, así que los
  criterios 1 y 2 no se han evaluado a ciegas. La prueba a ciegas solo dice algo del criterio 3 y
  de los signos en modos débiles.
- Recuento de electrones: amina 1928 (par), grafítico 1921 (impar), pentágono 1917 (impar). El
  grafítico, también con número impar, pasa en signos y tamaño; los dos fallos son del pentágono.
  No basta con «impar»: lo que distingue al pentágono es el hueco 958→959 (0.075 eV en tbkit
  frente a 0.123 en GPAW, sección de niveles). Niveles de tbkit (kT 0.01, `l5_hilo/niveles/`):
  en el grafítico 0976 el semilleno (960) es el único nivel a ±0.15 eV de E_F en ±s; en el
  pentágono 1325 el 959 está a +0.084/+0.083 eV y el 960 a +0.11, como en el 1378. Los fallos
  caen en el sistema con un nivel vacío a menos de 0.1 eV del semilleno; el grafítico, impar
  pero con el semilleno aislado, pasa.

**Ronda 4: prueba a ciegas de los criterios 1 y 2 (diseño fijado el 28-dic, antes de la predicción
de tbkit con kT 0.01 y antes de cualquier GPAW).** Aprobada por Luis.
- Sistema: el piridínico (p037_038, 4N, 1916 electrones, número par), que GPAW nunca ha calculado.
  Sus modos de L5 se eligieron en diciembre por la actividad resonante de tbkit (`modes.json`):
  1219 «local intenso», 1376 «el más intenso» y 0992 «local débil (control)». Las geometrías ±s
  son las de entonces; no se eligen de nuevo.
- Entran 1219 y 1376 (los dos activos según tbkit). El 0992 entra solo si su A estática de tbkit
  con kT 0.01 es al menos 0.05 veces la mayor de los tres (regla del criterio 1, aplicada a tbkit);
  si no, queda fuera (ya hay cuatro modos débiles en la prueba).
- Predicción: `scripts/l5_kt_tbkit.py` (bordes abiertos, cargas, kT 0.01, k = 2), escrita en
  `prediccion_ronda4.json` con el SHA-256 de cada geometría y commiteada antes de lanzar GPAW.
- Se aplican los criterios 1-3 tal como están, sobre el conjunto de prueba completo (1378, Ronda
  3, Ronda 4), y por separado sobre la Ronda 4. Si ningún modo de la Ronda 4 sale activo en GPAW,
  los criterios 1 y 2 siguen sin evaluarse a ciegas, y así se dirá.

**Uso de la Legión limitado a lo imprescindible (28-dic, decisión de Luis).**
- Siguen: F3-1 del pentágono 1378 (casi terminado) y el SCF con espín del 1378 (`cola_espin.sh`).
  Sin el segundo, la referencia del pentágono no es el estado fundamental de un radical.
- No se corren: la Ronda 4 (`cola_ronda4.sh`) y la caja +16 Å de QE (`cola_caja16.sh`). Los
  guiones y la predicción de la Ronda 4 (`prediccion_ronda4.json`, con hash) quedan en el
  repositorio como registro; si se corren algún día, la predicción sigue valiendo.
- Consecuencia que se declara: los criterios 1 y 2 no se evalúan a ciegas. El veredicto sobre
  ellos es el del conjunto de desarrollo, donde el criterio 2 falla (A de tbkit entre 0.21 y 0.43
  veces la de GPAW), y una prueba a ciegas no lo podría revertir. QE frente a GPAW queda como
  tendencia (+8 Å de vacío lleva a QE de 0.82 a 0.89 de FD en el G), sin extrapolar.
- Además, el diseño de la Ronda 4 tenía un defecto que señaló la Legión y que no se había visto:
  las geometrías del piridínico (sin cambios desde 7beaa49) son las de xu_chn, con la divacancia
  colapsada (N33–N40 1.97 Å; PBE la reabre a 2.64 Å, `LEEME.md`). No son un mínimo de PBE y un
  acierto ahí no diría nada del piridínico real. Si alguna vez se retoma una Ronda 4, debe usar
  modos activos de tbkit en geometrías físicas (amina y/o grafítico, fuera del desarrollo y de la
  prueba), con predicción y hash antes. `cola_ronda4.sh` y `cola_caja16.sh` salen sin calcular
  salvo con `RETIRADA_OK=1`.

**F3-1, pentágono 1378 (29-dic): lineal en el campo, muy no lineal en Q.** Recalculado aquí desde los
dipolos de la Legión (63e263f). s = 0.183 amu^½·Å.
- Campo 0.0025 frente a 0.005, α(+s): xx 1180.02 frente a 1179.13, yy 1200.90 frente a 1200.45
  (≤ 0.08 %). σ_campo es despreciable.
- α en el plano (Å³) en −2s, −s, +s, +2s: xx 1175.2, 1175.8, 1179.1, 1218.4; yy 1199.2, 1199.3,
  1200.5, 1174.5. Plano del lado −s, salto entre +s y +2s. dα/dQ con ±2s: +58.97/−33.72/+12.63
  (A = 4933), frente a +9.18/+3.04/−0.01 con ±s (A = 93).
- Según la Legión: ocupaciones iguales en los cuatro puntos (958 con f = 1, sin espín) y energía
  cuadrática (residuos ±2 meV) con un término lineal grande (la geometría de tbkit no es un mínimo
  PBE en este modo). Lo que cambia es el grupo vacío 959-961, que se comprime en +2s (+0.110/
  +0.117/+0.131 eV). Con denominadores de ~0.1 eV, α(Q) no es armónica y la derivada por
  diferencias finitas depende del paso. La amplitud de punto cero del modo es ~0.10 amu^½·Å: ±s
  está en el borde, ±2s fuera.
- Veredicto: la A de GPAW del 1378 no está bien definida a estos pasos. El criterio 3 en el 1378
  no se puede evaluar: el «×20, banda falsa» pasa a no concluyente (con ±2s tbkit quedaría en
  ×0.39). El fallo de tbkit en los niveles (959 a 0.075 frente a 0.123 eV, ×3 más sensible al
  modo) sigue siendo un hecho aparte. Las diferencias finitas de todo el pentágono (1252, 1325,
  1378) quedan bajo sospecha por el mismo grupo de niveles; el grafítico (semilleno aislado) y la
  amina (capa cerrada) no tienen ese grupo cerca de E_F.
- tbkit a lo largo del mismo modo (`scripts/l5_escala_tbkit.py`, `l5_hilo/escala/`, kT 0.01,
  bordes abiertos): α xx en −2s … +2s = 773.9, 778.0, 780.5 (−s/2), 786.7 (+s/2), 790.4, 798.8;
  lineal. dα/dQ con ±s/2, ±s, ±2s: +34.0/+21.1/+11.9, +34.1/+21.3/+12.1, +34.0/+22.0/+12.6
  (A 1884, 1905, 1956). tbkit no reproduce la no linealidad de GPAW: su α(Q) es casi una recta
  con la pendiente que GPAW solo alcanza en +s → +2s. Con ±2s, A tbkit/GPAW = 0.40; con ±s, 20.

**Corrección (1-ene): el punto +2s de F3-1 no es válido; la «no linealidad» del 1378 queda sin
demostrar.** Comprobación de Maxwell (∂μ_y/∂E_x frente a ∂μ_x/∂E_y, que deben coincidir) en todas
las geometrías de L5: amina y grafítico ≤ 0.06 Å³; pentágono −0.5 Å³ sistemático (proporcional al
campo, se cancela en ±s); **el +2s del 1378 da −68.4 Å³** (∂μ_y/∂E_x −63.8 frente a ∂μ_x/∂E_y +4.6).
Los cuatro elementos de α en +2s se desvían juntos como si uno de sus SCF (el de campo cero, o los
dos con campo) hubiera convergido a otro estado [causa real, nota siguiente]: xx +39 y ∂μ_x/∂E_y +43; yy −26 y ∂μ_y/∂E_x −25. El
−2s es válido (−0.47). Con el +2s fuera, α en −2s, −s, +s es casi lineal y no hay prueba de no
linealidad. El veredicto del 1378 sin espín vuelve a ser el de ±s (tbkit ×20), con la reserva de
que GPAW tiene en el pentágono una respuesta de segundo orden en el campo diez veces mayor que en
los otros dopantes. Lo escrito arriba sobre la no linealidad queda corregido por esta nota.

**Causa del +2s (1-ene, la Legión desde los registros de GPAW, sin calcular):** no es otro estado
electrónico sino un error de `gpaw_alpha_f3.py` (variante escala). `atoms = new` hacía que el
calculador compartiera el objeto de geometrías["p"]; el `set_positions` del −s lo movía, y los SCF
de campo x e y de +2s se calcularon en −2s: C0 en p_x/p_y a 18.342479 (−2s) frente a 18.342337
(+2s) en p_0; energía de p_x/p_y −4069.47 eV, la de m_0. m_x y m_y dieron 0 iteraciones (dipolos
idénticos a p_x/p_y, devueltos de la caché). α(−2s) es válido. Con −2s, −s, +s: xx 1175.18/1175.76/
1179.13, yy 1199.21/1199.34/1200.45; pendiente central 9.18/3.04, curvatura 0.37/0.14 Å³ por s²
(moderada; no sesga la diferencia central). Corregido (`atoms = new.copy()` y comprobación de dipolo
idéntico en −s). Los guiones de ±s leen la geometría en cada paso y no estaban afectados; de los 12
JSON de L5, solo el de escala 2 tenía el error. El +2s real (2 SCF) no se recalcula: no cambia
ningún veredicto y la Legión queda para lo imprescindible.
