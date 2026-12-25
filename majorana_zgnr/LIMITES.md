# Límites del modelo y cómo se amplían

Orden: primero lo que puede tumbar la idea. Cada paso tiene un resultado que la descartaría.
Caso de trabajo: Janus (4,2) sobre NbSe2, salvo que se diga otra cosa. Energías en Δ = 0.5 meV.

## Hecho

| Límite | Cómo se amplía | Resultado |
|---|---|---|
| Una sola banda | Todos los orbitales y los dos espines; metal integrado de forma exacta | La fase cambia de sitio (abajo) |
| "Un nivel a cero" como prueba | Invariante: enrollamiento de det Q(K) con todas las bandas | -1 a 40 meV y +1 a 100 meV |
| Metal perfecto | Impurezas en Born autoconsistente, Γ = ħ/2τ | Imprescindibles: ver abajo |
| Cinta reducida a una cadena | Cinta finita átomo a átomo, 200 celdas | Par en la frontera, también con ±100 meV por átomo |
| Imán exactamente en el plano | Ángulo fuera del plano | El par se separa unos 0.004 Δ por grado |
| Sin Rashba | Rashba en cada enlace de la cinta | Inofensivo con el imán a lo largo de la cinta |
| Magnetismo y bandas supuestos | DFT (PBE) de la Janus y de la zigzag de 4 filas | El modelo acierta; la pareja sobrevive (abajo) |

### Rectificación

La pareja 40/100 meV se anunció con el modelo de una banda. Con todas las bandas y un metal **sin impurezas**, los dos
tramos tienen la misma fase y no hay par. Con Γ de 2 meV o más vuelve a haberlo.

### Dónde aguanta (fases opuestas con acoplamiento t y Γ, en meV)

| Pareja | t = 10 | t = 20 | t = 30 | t = 40 |
|---|---|---|---|---|
| giro 0°, 40/100 | sí (Γ 2 a 50) | sí (Γ 2 a 50) | sí desde Γ = 5; a Γ = 5 el gap es 0.03 | solo Γ de 20 o más |
| giro 4°, 130/170 | sí (Γ 2 a 50) | sí (Γ 2 a 50) | sí desde Γ = 5; a Γ = 5 el gap es 0.09 | solo Γ de 20 o más |

Con t = 20 y Γ = 5: gaps 0.23 y 0.52 (giro 0°); 0.28 y 0.35 (giro 4°).

### La frontera (t = 20, Γ = 5)

| Caso | Dos niveles más bajos | Siguiente |
|---|---|---|
| giro 0°, 148 nm | 0.010 y 0.017 | 0.37 |
| giro 0°, 295 nm | 0.000 y 0.010 | 0.28 |
| giro 0°, 443 nm | 0.000 y 0.001 | 0.25 |
| giro 4°, 443 nm | 0.0002 y 0.0004 | 0.30 |
| giro 0°, 295 nm, desorden de 20 meV por celda (4 sorteos) | hasta 0.029 | 0.20 a 0.24 |
| átomo a átomo, 148 nm, ±100 meV por átomo (1 sorteo) | 0.002 y 0.011 | 0.24 |
| imán 10° fuera del plano, 295 nm | 0.000 y 0.049 | 0.27 |
| Rashba 5 meV, imán a lo largo, 221 nm | 0.000 y 0.023 | 0.31 |
| Rashba 5 meV, imán en el plano y cruzado, 221 nm | 0.000 y 0.100 | 0.24 |

El nivel que se separa es el de la frontera. El de los extremos sigue a cero.

### DFT frente al modelo (`dft/`)

| Janus (4,2) | DFT | Modelo, t = U = 2.88 eV |
|---|---|---|
| Momento por celda | 1.00 μB | 1.00 μB |
| Entre las dos bandas magnéticas | 0.27 eV | 0.27 eV |
| Siguiente banda ocupada, del otro espín | -0.76 eV | -0.75 eV |
| Ancho de la banda útil | 0.36 eV | 0.27 eV |

El imán baja la energía 118 meV por celda en la Janus y 45 en la zigzag. La banda útil es más ancha en DFT, así que la fase
se recalculó con ella (`fase_con_banda_dft.py`; Γ = 5, t = 20):

- Giro 0°: 40 meV fase -1, gap 0.23; 100 meV fase +1, gap 0.53. La pareja no cambia.
- Giro 4°: hay que mover los tramos a 140/220 meV (gaps 0.30 y 0.40). La pareja 130/170 depende de este detalle.

### Prueba experimental que sale de aquí

Girar el campo dentro del plano, de paralelo a perpendicular a la cinta, debe separar los dos niveles de la frontera sin
tocar los de los extremos, y al volver deben juntarse. Un nivel trivial no tiene por qué hacerlo.

### Cintas dopadas (zigzag de 3 filas, un dopante de cada tipo cada 4 celdas)

| | DFT | Modelo con los parámetros N/B de tbkit |
|---|---|---|
| Solo N: momento por celda | 1.00 μB (60 meV más estable que sin imán) | 1.00 μB |
| Solo N: ancho de la banda útil | 0.60 eV | 0.46 eV |
| Solo N: hueco hasta la banda del otro espín | 0.06 eV | 0.23 eV |
| N/B: momento de cada borde | 0: el cálculo parte con imán y lo pierde | 0 |

- El modelo acierta en lo esencial: el N solo conserva el imán y el par N/B lo apaga. No hace falta cambiar la energía de sitio.
- Los guiones de codopaje con ±1 eV puestos a mano daban una cinta magnética. El DFT no lo confirma a esta concentración: sus
  resultados no sirven aquí. Con menos dopante no se ha calculado en DFT (el modelo recupera imán en los bordes).

## Pendiente, por orden

1. **Acoplamiento real cinta-NbSe2 (lo más importante).** El margen está entre 10 y 30 meV y se usa 20, que es de grafeno.
   DFT de la Janus sobre NbSe2: carga transferida, altura, magnetismo y desdoblamiento de bandas. Son cientos de átomos:
   necesita el clúster. Descarta: t de 40 meV o más, o pérdida del imán.
   En marcha con una celda de 155 átomos (`dft/contacto/`, cinta a 23.4°). El método, probado en grafeno a 3.5 Å, da de
   25 a 28 meV frente a los ~20 publicados a 3.57 Å. El dato de la Janus está pendiente.
2. **Γ real.** Buscar o medir el recorrido libre de la monocapa de NbSe2. Descarta: Γ menor de unos 2 meV.
3. **Δ autoconsistente.** El imán de la cinta puede debilitar el Δ de debajo.
4. **Fluctuaciones del imán.** El campo medio da un imán fijo. Falta su temperatura y el campo necesario para orientarlo.
5. **Señal medible.** Conductancia local y no local de la cinta finita.
6. **Estadística.** Cientos de sorteos de desorden, con vacantes y bordes imperfectos.
