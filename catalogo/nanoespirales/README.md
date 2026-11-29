# Nanoespirales periódicas con pentágonos y heptágonos aislados

Celdas de una vuelta, periódicas a lo largo del eje (`pbc = (F, F, T)`, la
celda en z es el paso), construidas por `build_knee_periodic_coil` de
nanocarbon_lab y relajadas con su campo de fuerzas de valencia. Cada archivo
es extxyz con la celda y, en la línea de comentario, el preset, el censo y si
los defectos están aislados.

## Por qué existen

Dos espirales generadas aparte (`Helice_600_atom.xtl`, 660 átomos, y
`HELICAL.xtl`, 480) tenían los pentágonos **separados**: en cada rodilla,
un hexágono entre los dos pentágonos y otro entre los dos heptágonos, y
ningún anillo de 5 o 7 compartiendo un átomo con otro. Los presets
periódicos de nanocarbon_lab los tenían **pegados**: los dos pentágonos de
cada rodilla compartían un enlace (seis pares en la celda DFT-ready). El
censo era exacto y el informe sp2 limpio, así que ningún chequeo lo veía.

Medido sobre toda la familia periódica (brazos zigzag y armchair, 6 a 12
rodillas por vuelta, paso 10-20 Å, radio en pasos de 0.05 Å):

- Con brazos **zigzag** (k,0) la disposición aislada es común desde (7,0)
  hasta (12,0); (6,0) no la tiene nunca. El preset anterior simplemente
  caía en una ventana de radio con pares pegados; la segunda ventana de la
  misma celda está aislada y es la pared más suave medida. Ahora es el
  preset DFT-ready (R 15.35 Å, 720 átomos).
- Tus espirales tienen brazos **armchair** (5,5): enlaces perpendiculares
  al eje del tubo. Se añadió esa red de brazos (`arm="armchair"`); en una
  celda periódica sólo (5,5) con seis rodillas por vuelta da ventanas
  aisladas, a 540 y 780 átomos. La de 540 sólo abre con paso 9-10 Å y las
  vueltas quedan a 2.2 Å (se tocan), así que el preset es la de 780.
- La espiral finita (con bordes) y el toroide de rodillas ya tenían los
  defectos aislados. En una hélice finita los brazos armchair dan cuadrados
  y octágonos en las rodillas, por eso ahí se rechazan.

`comparacion_pentagonos.png`: tu Helice_600, el preset anterior, el nuevo
DFT-ready y el nuevo armchair; arriba la vuelta vista por el eje, abajo una
rodilla vista desde fuera.

## Los presets

Criterio para entrar: censo exacto (dos pares 5-7 por rodilla), cada 5 fuera
y cada 7 dentro de la línea central, ningún 5 o 7 tocando a otro, enlaces
relajados 1.30-1.55 Å, ángulos 100-135°, hueco central de más de 2 Å y
vueltas a más de 2.9 Å entre sí. La banda publicada de D/d para espirales de
pared simple es 3.5-3.9.

| Preset | Archivo | Átomos | Tubo | d tubo (Å) | Rodillas/vuelta | Paso (Å) | R (Å) | D/d | Censo | Enlaces (Å) | Ángulos (°) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Nanocoil isolated 5/7: (7,0), 6 knees, p 14 (smallest) | `coil-periodic-zigzag-7-0_s6_p14_R8.95.xyz` | 252 | (7,0) | 5.48 | 6 | 14 | 8.95 | 3.16 | 5:12 6:102 7:12 | 1.366–1.499 | 106.4–124.7 |
| Nanocoil isolated 5/7: (8,0), 6 knees, p 17 | `coil-periodic-zigzag-8-0_s6_p17_R12.5.xyz` | 468 | (8,0) | 6.26 | 6 | 17 | 12.5 | 3.89 | 5:12 6:210 7:12 | 1.353–1.520 | 105.2–126.6 |
| Nanocoil isolated 5/7: (9,0), 6 knees, p 16 | `coil-periodic-zigzag-9-0_s6_p16_R12.6.xyz` | 532 | (9,0) | 7.05 | 6 | 16 | 12.6 | 3.50 | 5:12 6:242 7:12 | 1.350–1.508 | 106.1–127.9 |
| Nanocoil isolated 5/7: (10,0), 6 knees, p 19 | `coil-periodic-zigzag-10-0_s6_p19_R15.2.xyz` | 720 | (10,0) | 7.83 | 6 | 19 | 15.2 | 3.82 | 5:12 6:336 7:12 | 1.385–1.473 | 106.8–123.9 |
| Nanocoil isolated 5/7: (11,0), 6 knees, p 16 | `coil-periodic-zigzag-11-0_s6_p16_R15.9.xyz` | 816 | (11,0) | 8.61 | 6 | 16 | 15.9 | 3.64 | 5:12 6:384 7:12 | 1.401–1.445 | 106.8–122.9 |
| Nanocoil isolated 5/7: (12,0), 6 knees, p 15 | `coil-periodic-zigzag-12-0_s6_p15_R18.35.xyz` | 1104 | (12,0) | 9.40 | 6 | 15 | 18.35 | 3.86 | 5:12 6:528 7:12 | 1.373–1.488 | 107.3–123.2 |
| Nanocoil isolated 5/7: (8,0), 8 knees, p 16 | `coil-periodic-zigzag-8-0_s8_p16_R11.9.xyz` | 392 | (8,0) | 6.26 | 8 | 16 | 11.9 | 3.70 | 5:16 6:164 7:16 | 1.343–1.504 | 104.2–127.4 |
| Nanocoil isolated 5/7: (8,0), 8 knees, p 20 | `coil-periodic-zigzag-8-0_s8_p20_R11.9.xyz` | 400 | (8,0) | 6.26 | 8 | 20 | 11.9 | 3.70 | 5:16 6:168 7:16 | 1.344–1.509 | 104.1–128.9 |
| Nanocoil isolated 5/7: (12,0), 8 knees, p 17 | `coil-periodic-zigzag-12-0_s8_p17_R16.95.xyz` | 960 | (12,0) | 9.40 | 8 | 17 | 16.95 | 3.57 | 5:16 6:448 7:16 | 1.375–1.493 | 105.4–127.4 |
| Nanocoil isolated 5/7: (10,0), 10 knees, p 16 | `coil-periodic-zigzag-10-0_s10_p16_R14.6.xyz` | 612 | (10,0) | 7.83 | 10 | 16 | 14.6 | 3.67 | 5:20 6:266 7:20 | 1.346–1.523 | 104.0–127.7 |
| Nanocoil isolated 5/7: (11,0), 12 knees, p 19 | `coil-periodic-zigzag-11-0_s12_p19_R16.85.xyz` | 800 | (11,0) | 8.61 | 12 | 19 | 16.85 | 3.86 | 5:24 6:352 7:24 | 1.344–1.548 | 104.9–130.1 |
| Nanocoil isolated 5/7: (5,5) armchair, 6 knees, p 13.5 | `coil-periodic-armchair-5-5_s6_p13.5_R18.3.xyz` | 780 | (5,5) | 6.78 | 6 | 13.5 | 18.3 | 5.31 | 5:12 6:366 7:12 | 1.382–1.484 | 106.0–124.8 |
| Nanocoil (knees, periodic, DFT-ready) | `coil-periodic-zigzag-10-0_s6_p15_R15.35.xyz` | 720 | (10,0) | 7.83 | 6 | 15 | 15.35 | 3.86 | 5:12 6:336 7:12 | 1.405–1.446 | 107.1–122.0 |

d tubo es el diámetro nominal del tubo de los brazos (k·2.46/π para (k,0),
n·√3·2.46/π para (n,n)). Los 21 casos medidos, incluidos los que no pasan, están
en `MEASURED_PERIODIC_COILS` (`builders/knee.py`) y en el menú "Measured
shapes" de la ventana, con la marca IPR cuando los defectos están aislados.

Sin relajar con DFT: geometría del campo de fuerzas de valencia. Para
cálculos, estas celdas son el punto de partida, no el resultado.
