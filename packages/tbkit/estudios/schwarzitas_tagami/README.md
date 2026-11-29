# tbkit contra las schwarzitas P de Tagami et al. (2014)

**Fuente.** M. Tagami, Y. Liang, H. Naito, Y. Kawazoe, M. Kotani, «Negatively curved
cubic carbon crystals with octahedral symmetry», *Carbon* **76**, 266-274 (2014),
doi:10.1016/j.carbon.2014.04.077, acceso abierto (CC BY-NC-ND 3.0). Las coordenadas
salen de su material suplementario: figuras de MATLAB (`mmc2/4/6/8.fig`, configuración
relajada) que dibujan cada átomo como una esfera. `figatoms.py` toma el centro de cada
esfera; `tagami_build.py` pliega a la celda (las figuras dibujan dos veces los átomos de
las caras), escala a la arista publicada y comprueba: 176, 152, 152 y 168 átomos, todos
de coordinación 3, enlaces 1.35-1.48 Å. Las figuras no se incluyen aquí.

Las cuatro con su DFT publicado (VASP, PBE, 2×2×2) y la de Weng et al., *PRB* **92**,
045108 (2015) (OpenMX, LDA) para la 6-1-1-p:

| estructura | átomos | a (Å) | anillos | DFT | π vecinos | sp³ Xu |
|---|---|---|---|---|---|---|
| 6-1-1-p | 176 | 14.48 | 60 hex, 24 hept | metal; líneas nodales en k_i = π/a alrededor de R | metal | **cruces en X-R y R-M; anillo de brecha nula alrededor de R** |
| 6-1-2-p | 152 | 13.52 | 48 hex, 24 hept | metal | metal | semiconductor, 0.20 eV ✗ |
| 6-1-3-p | 152 | 13.12 | 5, 6, 7 y 8 | metal | metal | metal |
| 8-4-2-p | 168 | 14.25 | 68 hex, 12 oct | semiconductor, 0.38 eV indirecta (M → X) | 1.15 eV (Γ → R) | 0.09 eV directa en X |

**La línea nodal (Xu, `nodeline.py`).** En el plano k_z = π/a la brecha directa cae por
debajo de 10 meV en 17 de 676 puntos, todos a 0.063-0.102 (2π/a) de R, formando un
arco alrededor de R; los cruces están en 7 meV de energía (Weng: ~25 meV de dispersión).
Es la línea nodal de Weng, en la posición que él da.

**Lo que dice de los modelos.** Ninguno es cuantitativo en brechas: el π clasifica bien
los cuatro (metal o semiconductor) pero da la brecha de 8-4-2-p tres veces mayor y en
otros puntos k; el sp³ de Xu reproduce la topología de 6-1-1-p (líneas nodales) y la
metalicidad de 6-1-3-p, pero abre 0.20 eV en 6-1-2-p y cierra la brecha de 8-4-2-p a
0.09 eV. Para cribar el catálogo: el π para metal/semiconductor, el Xu para cruces y
líneas nodales, y DFT para cualquier brecha que se vaya a citar.
