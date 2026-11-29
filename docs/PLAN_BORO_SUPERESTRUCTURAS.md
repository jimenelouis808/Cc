# Boro en los heptágonos de las superestructuras: estructura electrónica, H₂ y CO₂

Plan acordado el 29-11-2026. Tres líneas que comparten estructuras y
herramientas; cada paso nuevo se apoya en uno que se pueda validar contra
algo publicado.

## Lo que dice la literatura (revisado el 29-11-2026)

- **B y H₂: real pero discutido.** Firlej, Kuchta, Pfeifer et al., *J. Chem.
  Phys.* **131**, 164702 (2009): 5-10 % de B sube la energía de enlace de ~5 a
  10-13.5 kJ/mol (ab initio + GCMC). Experimento: el doble en carbones de arco
  (Firlej et al., *Nanomaterials* **11**, 2173, 2021); 11.4 kJ/mol por RMN
  (*J. Phys. Chem. C* **114**, 13705, 2010). En contra: Rowsey, Stadie et al.,
  *PCCP* **24**, 28121 (2022), sin efecto relevante en superficies abiertas.
  DFT con dispersión en grafeno: −5 → −7 kJ/mol, más cuando el H₂ está
  confinado entre paredes a ~7 Å (*C* **6**, 15, 2020).
- **El B prefiere los heptágonos** (curvatura negativa) y el N los pentágonos:
  DFT de uniones de nanotubos, *Sci. Rep.* **2**, 363 (2012).
- **No encontrado:** B en schwarzitas o superestructuras para H₂; O colocado por
  curvatura en schwarzitas.
- **Estructura electrónica.** El cristal de Mackay-Terrones (schwarzita P de
  anillos 6 y 8, 176 átomos, Pm-3m, a = 14.48 Å; Tagami et al., *Carbon* **76**,
  266, 2014) es un semimetal de líneas nodales: tres círculos alrededor de R en
  los planos k_i = π/a, en el nivel de Fermi, por inversión entre bandas
  triplemente degeneradas T1g (ocupada) y T2u (vacía) (Weng et al., *PRB* **92**,
  045108, 2015; OpenMX, LDA). Las coordenadas no están en ese artículo.
  Magnetismo sin enlaces colgantes en carbono de curvatura negativa (*PRL* 2003,
  PubMed 14683212); ~11 μB por celda en la schwarzita C136 y supresión por
  dopaje de huecos (preprints de 2026, arXiv 2605.02082 y 2605.09690).
- **CO₂.** C168 (Jiang y Sandler, *JACS* **127**, 11989, 2005): selectividad
  CO₂/N₂ alta y muy sensible al potencial; C168 es nuestro Goldberg D GC(1,1).

## Qué corre dónde

| | aquí (tbkit, GCMC, LAMMPS) | portátil (GPAW, 32 GB) | clúster (en ~2 semanas) |
|---|---|---|---|
| validar tbkit en schwarzitas | modelos π y sp³ (Xu) | bandas DFT de Goldberg P GC(1,1) y GC(2,0) | — |
| B: dónde se coloca | `xu_chnob` (validado en grafeno+B frente a GPAW) | sustitución de B en C168 primitiva (168 átomos), heptágono contra hexágono | celdas grandes |
| B: estructura electrónica y magnetismo | bandas, DOS, Hubbard | — | — |
| B y H₂ | — | referencia en grafeno+B (reproducir −5 → −7 kJ/mol) y parches curvos | rejilla de energía para el GCMC |
| CO₂ | reproducir Jiang y Sandler en C168, después O colocado por curvatura | — | — |

## Primeros números (tbkit, sin validar aún en schwarzitas)

| | π (vecinos) | sp³ Xu |
|---|---|---|
| Goldberg P GC(1,1), 144 átomos | brecha 1.37 eV | brecha 1.05 eV |
| Goldberg P GC(2,0), 192 átomos | semimetal (dos estados en E_F en Γ) | brecha 0.97 eV |

Ambos con el patrón de Weng (triplete ocupado y triplete vacío en Γ), pero a
1 eV y sin inversión. Los dos modelos discrepan en GC(2,0): hace falta DFT en
la misma geometría antes de cribar el catálogo. `xu_chn` reproduce GPAW en una
nanoespiral curva (brecha 0.19 frente a 0.22 eV), por eso es el de partida.

## Boro en GC(2,0) con tbkit (29-11-2026)

Goldberg D GC(2,0), celda primitiva de 224 átomos, `xu_chnob` con SCC
(`packages/tbkit/estudios/boro_gc20/`). Sin relajar, el mejor sitio junto a un
heptágono ganaba por 0.065 eV; relajando primero el prístino en el propio modelo
(estaba a 1.9 eV/Å) y luego cada B, la ventaja cambia de signo (+0.022 eV) y la
dispersión dentro de cada clase baja de 0.75 a 0.36 eV. La clase de anillos no
decide; la longitud de los enlaces B-C relajados sí (1.51 Å en el mejor sitio,
1.48-1.49 en el peor). Tres puntos simples DFT sobre esas geometrías esperan en
`packages/tbkit/estudios/dft_portatil/`.

## Carpetas DFT para la portátil

`packages/tbkit/estudios/dft_portatil/` (GPAW; README con lo que hace falta instalar):
bandas de las cuatro schwarzitas de Tagami y de Goldberg P GC(1,1)/GC(2,0) en Γ, X, M,
R en LCAO dzp; H₂ en grafeno y BC31 con PBE-D3 en ondas planas; boro en tres sitios de GC(2,0).

## Pendiente del usuario

- `pip install dftd3` junto a GPAW en la portátil, y correr las carpetas de
  `dft_portatil/` (empezando por las de H₂).
- El PDF de Jiang y Sandler, *JACS* 127, 11989 (2005): el resumen dice que el
  potencial ab initio da más selectividad CO₂/N₂ que el de Steele, pero los
  números (isotermas, selectividad, parámetros) sólo están en el texto.
