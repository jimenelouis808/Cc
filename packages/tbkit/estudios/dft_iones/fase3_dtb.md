# Fase 3: Na en diamond GC(1,0) (D_GC10, 224 C), DFT desde los mínimos TB

GPAW PBE+D3(BJ), LCAO dzp, h 0.2 Å, Fermi-Dirac 0.05 eV, espín, **solo Γ** (la malla 2x2x2 no
cabe en memoria: ~12 GB por proceso al iniciar). Carpetas `Dtb_GC10*`, escritas por
`../iones_desde_tb.py`; E_ins frente al Na metálico bcc (`tabla_iones.md`).

La corrección de malla es la de tbkit 3ob a geometría TB fija (`../iones_tb/k_gamma.md`):
ΔE(2x2x2) − ΔE(Γ). En el anfitrión, la energía total cambia −0.28 eV de Γ a 2x2x2 y solo
−0.03 eV de 2x2x2 a 3x3x3, así que 2x2x2 está cerca de convergida.

| sitio | E_ins DFT Γ (eV) | corrección k (eV) | E_ins DFT corregida (eV) | E_ins TB (eV) | Na–C mín (Å) |
|---|---|---|---|---|---|
| s1 | −1.15 | −0.055 | **−1.21** | −0.97 | 2.85 |
| se | −0.98 | −0.070 | −1.05 | −0.85 | 2.70 |
| s2 | −0.83 | −0.089 | −0.92 | −1.04 | 2.73 |

- Los tres sitios insertan Na con holgura (E_ins ≪ 0); el mejor en DFT es s1, no s2 como en TB.
- TB acierta el signo y la magnitud (errores de +0.18 a −0.21 eV), no el orden de los sitios.
- El Na apenas deforma el anfitrión (desplazamiento máximo de un C 0.08 Å, rms 0.01 Å): no hace
  falta la referencia de anfitrión distorsionado.

## Difusión (NEB en DFT, Γ, `neb/`)

Volumen libre del anfitrión (distancia de cada punto al C más cercano, `neb/` sin script: análisis
puntual): la superficie de carbono separa dos laberintos que no se comunican (el cuello entre
ellos es de 1.4 Å: el Na tendría que atravesar un anillo).

- **Laberinto de s1/s2:** un canal de holgura casi uniforme (2.6–2.8 Å). Llega a la imagen
  periódica de s1 con un cuello de 2.6 Å, y cada s2 está rodeado de sitios equivalentes a s1 a
  2.72–2.83 Å: el canal es s1 → s2 → s1′ → …
- **Laberinto de se:** aparte, con un cuello de 2.07 Å hacia su imagen periódica (más estrecho).

| trayecto | barrera de ida (eV) | de vuelta (eV) | notas |
|---|---|---|---|
| s1 → s2 | 0.34 | 0.02 | 3 imágenes, fmax 0.1 eV/Å; s2 apenas es mínimo |
| s2 → s1′ (equivalente por simetría, `neb/s1b.extxyz`) | 0.02 | 0.34 | E(s1′) = E(s1) a 10⁻⁹ eV: la simetría se comprueba sola |
| s2 → se | — | — | descartado: la recta cruza la pared (energías +17 a +23 eV) |
| se → se′ (equivalente a 5.53 Å, `neb/seb.extxyz`) | 2.63 | 2.63 | 3 imágenes, 16 pasos, fmax 0.1 eV/Å; el Na cruza la ventana del cuello a 2.28 Å del C más cercano |

**Difusión de largo alcance en el laberinto de s1/s2:** s1 → s2 → s1′ sube como mucho 0.34 eV
sobre s1 (los dos estados de transición, 0.343 y 0.337 eV, rodean un s2 que es casi una meseta).
Con un prefactor típico de 10¹³ s⁻¹ y saltos s1 → s1′ de ~5.5 Å, D ≈ (a²ν/6)·exp(−E_a/kT) da del
orden de 10⁻⁸ cm²/s a 300 K: una estimación de orden de magnitud (3 imágenes, fmax 0.1 eV/Å, Γ, sin
prefactor calculado), comparable o mejor que lo que se mide en carbones duros.

**Laberinto de se:** cerrado para el Na en la práctica. Salir de se hacia su imagen exige pasar por
la ventana de 2.07 Å, y eso cuesta 2.63 eV: unas 8 veces la barrera del canal de s1/s2. Con
exp(−2.63/kT) a 300 K el salto no ocurre (≈10⁻³¹ s⁻¹ con 10¹³ s⁻¹ de prefactor), así que un Na
que llegue a se queda atrapado. La difusión útil del anfitrión va toda por el laberinto de s1/s2.

## K en diamond GC(1,0) (mismos ajustes, Γ)

- **s1 es mínimo para el K:** relajación DFT convergida en 7 pasos (`Dtb_GC10_K_s1`, partiendo
  del Na de s1 relajado en DFT con el Na cambiado por K: en TB el K de s1 resbala a s2).
  E_ins = −1.10 eV (Na −1.15), K–C mín 2.94 Å (corrección k sin aplicar; la del Na fue pequeña).
- **s2 no es mínimo para el K:** la relajación desde el mínimo TB (`Dtb_GC10_K_s2`, parada a los
  12 pasos con |F|máx 0.65 eV/Å, se deja sin terminar a propósito) llevaba el K por la diagonal
  de 8.14 a 8.37 Å con la energía aún bajando, más de 1 eV por encima de s1. Para el K, s2 es el
  punto de paso entre s1 y s1′, no un sitio.
- **NEB s1 → s1′ por s2** (`neb/K_s1-K_s1b/`, 3 imágenes, 8 pasos, fmax 0.1 eV/Å; s1′ por
  simetría, `neb/K_s1b.extxyz`): energías relativas 0, 0.50, **1.27**, 0.50, 0 eV. El estado de
  transición es s2 (K en (8.07, 8.07, 8.07) Å, a 2.79 Å del C más cercano: el canal de 2.6–2.8 Å
  de holgura le queda justo al K).

| ion | E_ins s1 (eV) | barrera s1 → s1′ (eV) | saltos a 300 K (10¹³ s⁻¹) | D a 300 K (cm²/s) |
|---|---|---|---|---|
| Na | −1.15 | 0.34 | ~10⁷ s⁻¹ | ~10⁻⁸ |
| K | −1.10 | 1.27 | ~5·10⁻⁹ s⁻¹ (uno cada ~6 años) | ~10⁻²⁴ |

El K se inserta casi igual de bien que el Na, pero en este anfitrión no se mueve: con 1.27 eV de
barrera queda fijo en el sitio donde entra. Diamond GC(1,0) sirve para Na y no para K (misma
estimación de orden de magnitud que para el Na: 3 imágenes, Γ, sin prefactor calculado).

## Ca en diamond GC(1,0) (mismos ajustes, Γ)

3ob no vale para el Ca, así que no hay cribado TB: se parte de las geometrías del Na relajadas en
DFT con el Na cambiado por Ca (`../iones_desde_tb.py`).

- **s1 es mínimo para el Ca:** relajación convergida en 9 pasos (`Dtb_GC10_Ca_s1`).
  E_ins = **−1.68 eV** frente al Ca fcc (Na −1.15, K −1.10), E_b = −3.91 eV. El Ca no se mueve
  del centro de la cavidad: cuatro C a 2.75–2.77 Å y los cuatro siguientes a 3.27 Å.
- Es la inserción más favorable de los tres iones por átomo; por electrón (Ca²⁺ lleva dos) son
  −0.84 eV, menos que el Na. Sin corrección k (la del Na fue de −0.05 a −0.09 eV).
- **s2 es punto estacionario para el Ca:** relajación convergida en 6 pasos (`Dtb_GC10_Ca_s2`),
  E_ins = **−1.47 eV**, 0.21 eV por encima de s1; ocho C a 2.73–2.76 Å.
- **Cuidado:** en s1 y en s2 el Ca está en el centro de simetría de la cavidad (6.47 y 8.11 Å
  sobre la diagonal), donde la fuerza sobre él es nula por simetría, y no se movió nada. Converger
  ahí no prueba que s2 sea un mínimo: el K en el mismo punto resultó ser un estado de transición.
  Lo decide el NEB s1 → s1′ por s2 (`neb/Ca_s1-Ca_s1b/`, 3 imágenes, como el del K): si las
  imágenes a 1/4 y 3/4 quedan por encima de s2, s2 es un mínimo con barrera entre medias; si no,
  s2 es el punto de paso y la barrera es 0.21 eV.
- **NEB s1 → s1′ por s2** (`neb/Ca_s1-Ca_s1b/`, 3 imágenes, 17 pasos, fmax 0.1 eV/Å; s1′ por
  simetría, `neb/Ca_s1b.extxyz`): energías relativas 0, **−0.06**, 0.22, −0.06, 0 eV.
  - s2 es el punto de paso (0.22 eV sobre s1), como para el K.
  - **El centro de s1 tampoco es un mínimo:** la imagen 1, con el Ca a medio camino entre s1 y s2
    (7.27 Å sobre la diagonal, frente a 6.47 y 8.07), queda 0.06 eV por debajo. El mínimo
    verdadero está desplazado hacia s2, la E_ins real es al menos −1.74 eV y la barrera desde ese
    mínimo es al menos 0.28 eV.
- **Mínimo verdadero** (`Dtb_GC10_Ca_s1d`, relajación desde la imagen 1, 6 pasos): Ca en 7.26 Å
  sobre la diagonal, entre s1 (6.47) y s2 (8.07); seis C a 2.71–2.72 Å y dos a 2.81 Å.
  E_ins = **−1.74 eV** (E_b −3.98 eV), 0.07 eV por debajo del centro de s1.
- **Barrera del Ca:** s2 relajado (punto de silla por simetría, fmax 0.05) queda **0.27 eV**
  sobre el mínimo; la imagen trepadora del NEB (fmax 0.1), 0.29 eV. Cruzar el centro de s1 cuesta
  solo 0.07 eV, así que el paso que limita la difusión es s2.

| ion | E_ins mínimo (eV) | barrera (eV) | saltos a 300 K (10¹³ s⁻¹) | D a 300 K (cm²/s) |
|---|---|---|---|---|
| Na | −1.15 | 0.34 | ~2·10⁷ s⁻¹ | ~10⁻⁸ |
| Ca | −1.74 | 0.27 | ~3·10⁸ s⁻¹ | ~10⁻⁷ |
| K | −1.10 | 1.27 | ~5·10⁻⁹ s⁻¹ | ~10⁻²⁴ |

El Ca se inserta más fuerte que el Na por ion (por electrón, −0.87 frente a −1.15 eV) y difunde
unas diez veces más rápido en este anfitrión (misma estimación: salto de 5.55 Å, prefactor sin
calcular, Γ). La lección de método: un ion en el centro de simetría de una cavidad tiene fuerza
nula aunque no esté en un mínimo; una relajación que no lo saca de ahí no lo prueba.

## Fase 3b: ¿acierta el cribado la línea de corte? goldberg-primitive m2n1 (336 C)

El cribado TB deja a la mayoría del catálogo con E_ins > 0. Para ver si esa frontera es de fiar se
eligió el anfitrión más pequeño que el cribado parte en dos: goldberg-primitive m2n1, con s2
favorable y s1 desfavorable en TB. Carpetas `Ptb_GC21*` (`../iones_corte_tb.py`): **puntos
simples** de DFT en los mínimos TB, mismos ajustes que arriba (Γ). Una relajación de 337 átomos
serían ~10 h por carpeta; en D GC(1,0) el punto simple en el mínimo TB dio E_ins entre +0.05 y
+0.13 eV por encima de la relajada, con el mismo orden de sitios (primer y último paso de
`Dtb_GC10*/tareas/relax/relax.traj`). La columna «relajación» de `tabla_iones.md` no aplica aquí.

| sitio | E_ins DFT, punto simple (eV) | E_ins TB (eV) | DFT − TB (eV) | Na–C mín (Å) |
|---|---|---|---|---|
| s2 | **−0.65** | −0.42 | −0.23 | 2.62 |
| s1 | +0.02 | +0.16 | −0.14 | 2.70 |

- **Diferencia entre sitios:** E(s2) − E(s1) = −0.66 eV en DFT y −0.58 eV en TB. El orden se
  mantiene.
- **Signos:** DFT reproduce el de TB en los dos sitios. s2 inserta Na con holgura. s1 queda en
  el borde: relajar lo bajaría unos 0.05–0.13 eV, hasta ≈ −0.1 eV, así que está en ≈ 0 dentro
  del error.
- **Sesgo de TB:** aquí TB liga de menos, 0.14–0.23 eV. En D GC(1,0) ligaba de menos en s1 y se
  (+0.18 a +0.24 frente a la DFT corregida) y de más en s2 (−0.12).
- **Uso del cribado:** sirve para ordenar el catálogo y para separar lo claramente favorable de
  lo claramente desfavorable. La frontera tiene una incertidumbre de ±0.25 eV: un anfitrión con
  E_ins TB entre 0 y +0.25 eV puede insertar Na en DFT, y conviene confirmarlo antes de
  descartarlo.
- **Malla k:** falta su corrección. En D GC(1,0) bajaba E_ins 0.05–0.09 eV, y en esta celda de
  19 Å debería ser menor.
- **Cálculo:** el anfitrión solo se quedó sin memoria con 2 procesos MPI (15 GB en el contenedor)
  y se hizo con 1 proceso (36 min). Los sitios con Na sí cupieron con 2 (unos 24 min cada uno).
