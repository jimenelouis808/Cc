# Criterios del SCF con espín del pentágono 1378 (fijados antes del resultado)

Escrito el 24-dic-2026, antes de lanzar `cola_espin.sh`. No se cambian después de ver el
resultado. El modelo de tbkit no se toca en ningún caso.

## Punto de partida (spin-paired, `mode_1378.json`)

- GPAW: dα/dQ = xx +9.18, yy +3.04, xy −0.015 Å²/amu^½; A = xx² + yy² + 2·xy² = 93.5.
- tbkit (kT 0.01, bordes abiertos): +34.1 / +21.4 / +12.1; A ≈ 1913, unas 20 veces la de GPAW.
- σ_campo: la de F3-1 en este mismo modo (campo 0.0025 frente a 0.005), cuando esté. Si F3-1 no
  ha terminado, se usa el 10 % de cada componente.

## Qué se mira primero (validez del estado con espín)

1. Momento total M de p_0 y m_0. Si |M| < 0.1 μB, el SCF volvió al estado sin espín: el
   resultado spin-paired queda como referencia y no hay nada más que decidir.
2. Energía: E(espín) − E(spin-paired) en p_0 y en m_0, con la energía extrapolada a kT → 0 de
   los dos (`energia_eV` del JSON de espín frente a «extrapolated» de
   `pentagono_q029_034_030/energia_1378_spinpaired.json`: p_0 −4068.743236, m_0 −4069.561653 eV,
   misma referencia atómica). La energía libre no sirve aquí: el spin-paired lleva −TS = −2kT·ln2
   = −13.9 meV del nivel semilleno, que el estado con espín pierde. El estado con espín cuenta
   como más bajo si lo es en más de 1 meV en las dos geometrías; si no, no es el fundamental y no
   sustituye a la referencia. La energía libre se reporta aparte.
3. Separación del SOMO: ε(958↑) frente a ε(958↓) respecto de E_F, y el hueco al primer nivel
   vacío de cada espín. Se reporta, no decide.

## Cuándo el cambio es significativo

Con M ≥ 0.1 μB y energía más baja:

- **A.** Cambio significativo de A_GPAW(1378) si A_espín / A_paired ≥ 2 o ≤ 0.5 y además la
  diferencia en cada componente que más contribuye supera 3σ_campo.
- **Signo.** Un cambio de signo en xx o yy cuenta solo si el componente supera 3σ_campo en los
  dos cálculos. xy spin-paired es cero dentro de cualquier barra (−0.015): xy con espín cuenta
  como distinto de cero solo si |xy| > 3σ_campo, y entonces se compara su signo con el de tbkit
  (+12.1).

## Qué cambia en el veredicto de la prueba a ciegas

- El veredicto (tbkit ×20 en el 1378) se revisa solo si con espín A_GPAW ≥ 957, es decir, si
  tbkit queda dentro del factor 2 del criterio 2. Por debajo de eso el veredicto se mantiene,
  aunque A cambie de forma significativa según el apartado anterior.
- Si el estado con espín es el fundamental, ese resultado pasa a ser la referencia GPAW del 1378
  para el artículo, sea cual sea el veredicto. Se informa también el spin-paired.
- tbkit corre sin espín (xu_chn sin W): con espín la comparación es de tbkit sin espín frente a
  GPAW con espín, y así se dirá.

## Añadido el 30-dic, antes del resultado: linealidad en Q con espín (±s/2)

Sin espín, GPAW en el 1378 no es lineal en Q (F3-1: A = 93 con ±s y 4933 con ±2s), y tbkit sí lo
es (A 1884/1905/1956 con ±s/2, ±s, ±2s). Se añaden 6 SCF con espín en ±s/2
(`cola_espin_mitad.sh`, `gpaw_alpha_espin_escala.py`), después de los de ±s.
- **Lineal con espín** si dα/dQ con ±s/2 y con ±s coinciden: cada componente con |dα/dQ| > 1
  Å²/amu^½ difiere menos del 20 %, y A difiere menos de un factor 1.5. Entonces la A con espín es
  un número bien definido, se usa en el criterio 3 del 1378 y se aplican los apartados de arriba.
- **No lineal con espín** si no: el 1378 queda no concluyente también con espín y no se compara
  la intensidad con tbkit; se reporta la curva α(Q) de los dos códigos.
- Los criterios de validez del estado con espín (momento y energía, arriba) se aplican también
  en ±s/2.

## Añadido el 1-ene, antes del resultado de ±s/2: ruido numérico y validez de cada geometría

Comprobación de Maxwell en cada geometría: ∂μ_y/∂E_x y ∂μ_x/∂E_y deben coincidir. En la amina y el
grafítico difieren ≤ 0.06 Å³ (todas las geometrías). En el pentágono hay un desfase sistemático de
−0.5 Å³, proporcional al campo (−0.25 con la mitad; efecto de segundo orden en E, que se cancela en
±s), y su variación entre +s y −s de un mismo modo es 0.03-0.14 Å³.
- **σ numérica de α por geometría: 0.15 Å³** (la mayor variación observada). σ(dα/dQ) con paso k·s =
  √2 · 0.15 / (2·k·s): 0.58 Å²/amu^½ con ±s y 1.16 con ±s/2.
- **Validez:** una geometría cuya asimetría de Maxwell se aparte más de 1 Å³ de la de su modo (−0.5
  en el pentágono) se declara SCF no válido y no entra en ninguna derivada.
- **Linealidad (sustituye al umbral fijo de 1 Å²/amu^½ de arriba):** se comparan solo los
  componentes con |dα/dQ| > 3σ en los dos pasos; coinciden si difieren menos del 20 % o menos de
  2σ combinada. Si ningún componente supera 3σ en ±s/2, la linealidad queda indeterminada y la A con
  espín se reporta solo como cota (A con ±s y su σ), sin usarla en el criterio 3.
- Con espín en ±s (ya conocido al fijar esto): dα/dQ = +2.13/+1.05/+0.36, es decir 3.7σ, 1.8σ y
  0.6σ; asimetría de Maxwell −0.52/−0.50 (válido). Momento 0.9998 μB en los 6 SCF; energía −47.1
  (p_0) y −46.9 meV (m_0) frente a sin espín: el estado con espín es el fundamental.

## Retirada del ±s/2 (2-ene)

Luis detuvo el ±s/2 con espín el 1-ene a las 19:20 CST, sin terminar (p_0 en la iteración 48; no se
escribió `mode_1378_espin_escala0.5.json`). Motivo: con σ_α = 0.15 Å³, la mitad de la señal de ±s
deja todos los componentes por debajo de 3σ (xx ~1.8σ), así que la regla de arriba daría
«linealidad indeterminada» por construcción; y la sospecha de no linealidad venía del error del +2s
de F3-1 (CRITERIOS_F3.md). Se aplica lo fijado para ese caso: la A con espín en ±s, 5.9 ± 2.9, se
reporta como cota y no entra en el criterio 3. El veredicto del 1378 (banda falsa de tbkit) no
cambia: para revisarlo, A con espín tendría que llegar a 957. La Legión queda libre.
