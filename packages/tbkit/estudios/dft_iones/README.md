# Na, K y Ca en carbones curvos: cálculos DFT para la portátil (GPAW)

Paso 4 del plan. Solicitudes `nanocarbon-dft/1` (ver `docs/INTERCAMBIO_DFT.md`), cada una con
`solicitud.json`, `estructura.extxyz` y `run_dft.py` ya copiado. Las escribe
`estudios/iones_escribir.py` y las lee `estudios/iones_analizar.py`.

Todas: PBE + D3(BJ), LCAO dzp, h 0.2 Å, Fermi-Dirac 0.05 eV, con espín (el metal arranca con
1 μB), celda fija. Las de anfitrión y anfitrión + metal se relajan (fmax 0.05 eV/Å) y la energía
es la del punto simple final.

## Preparar la portátil (una vez)

```bash
pip install dftd3            # D3 de Grimme; GPAW no trae la suya
export OMP_NUM_THREADS=1
```

## Correr

```bash
cd ref_Na_atomo
mpiexec -n 4 gpaw python run_dft.py
```

Se puede matar y relanzar: sigue donde quedó. Al terminar deja `resultado.json` con
`"terminado": true`. Con las carpetas de vuelta en este directorio:

```bash
uv run python estudios/iones_analizar.py estudios/dft_iones   # escribe tabla_iones.md
```

El análisis se puede correr en cualquier momento: lista lo que falta y salta lo no terminado.

## Qué hay y en qué orden

| Carpetas | Átomos | Qué decide | k | Tiempo aprox. |
|---|---|---|---|---|
| `ref_{Na,K,Ca}_atomo` | 1 | referencia de E_b (átomo libre, caja de 14 Å) | Γ | minutos |
| `ref_{Na,K,Ca}_metal` | 2 / 4 | referencia de inserción frente a depósito (red experimental) | 15³ | minutos |
| `grafeno_4x4`, `grafeno_4x4_{Na,K,Ca}` | 32 / 33 | validación: M sobre el hueco, a comparar con la literatura PBE-D3 | 4×4×1 | < 1 h cada una |
| `P_GC10`, `P_GC10_{M}_s1` | 48 / 49 | schwarzita P más densa (cavidades de 3.4 Å, cerradas al gas pero no a un ion) | 3³ | 2-4 h |
| `P_GC11`, `P_GC11_{M}_s1` | 144 / 145 | P GC(1,1) | 2³ | horas |
| `P_GC20`, `P_GC20_{M}_s{1,2}` | 192 / 193 | P GC(2,0): jaula grande y ventana de 3.4 Å | 2³ | horas |
| `D_GC10`, `D_GC10_{M}_s{1,2}` | 224 / 225 | D GC(1,0), todo heptágonos: dos cavidades distintas | 2³ | horas (las más caras) |

Los anfitriones usan la regla de 20 Å para k (3³ en P GC(1,0), 2³ en las demás), no la de 30 Å
del resto: con 30 Å P GC(1,0) pedía 5³ con espín y GPAW se quedó sin memoria en el contenedor
(15 GB). tbkit lee la misma malla de cada solicitud.

`P_GC10_dist` es el anfitrión P GC(1,0) relajado desde el armazón que deja el Na: en DFT, al
romper el Na la simetría, la energía de `P_GC10_Na_s1` bajó unos 2.7 eV con la topología intacta
(todos los C con tres enlaces), y una traslación rígida de la celda dio la misma energía y fuerzas,
así que la caída es física. `P_GC10` se había quedado en el punto simétrico; si `P_GC10_dist` baja
también, es la referencia de las energías de inserción en esa celda
(`../anfitrion_distorsionado.py` escribe la carpeta).

`correr_todas.sh` corre por defecto solo referencias, grafeno y P GC(1,0) (fase 0). Las tres
celdas grandes esperan a que la fase 1 diga si TB basta: `ORDER="P_GC11 P_GC20 D_GC10" bash
correr_todas.sh` las corre.

Orden recomendado: referencias y grafeno primero (si el grafeno no se parece a la literatura,
no vale la pena seguir), después de la celda más pequeña a la más grande.

En las jaulas grandes el metal arranca a 2.7 Å del carbono más cercano y no en el centro: en el
centro las fuerzas se anulan por simetría y la relajación lo dejaría flotando.

## Lo que todavía no está

Las **barreras de difusión** necesitan NEB, que el conductor (`run_dft.py`) aún no tiene. Se
añaden cuando estas energías digan qué anfitrión y qué ion vale la pena.
