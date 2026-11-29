# Cálculos DFT para la portátil (Quantum ESPRESSO)

Solicitudes `nanocarbon-dft/1` (ver `docs/INTERCAMBIO_DFT.md`), cada una en su carpeta con
`solicitud.json`, `estructura.extxyz` y `run_dft.py` ya copiado. El conductor sólo necesita
ASE, numpy y `pw.x`: no hace falta instalar tbkit ni carbonforge en la máquina que calcula.
Las escribe `estudios/dft_portatil_escribir.py`; las de boro, `estudios/dft_boro_escribir.py`.

## Preparar la portátil (Ubuntu, una vez)

```bash
sudo apt install quantum-espresso openmpi-bin
pip install ase numpy                       # o el entorno del workspace
# Pseudopotenciales SSSP efficiency (materialscloud.org/discover/sssp): de ese paquete hacen
# falta tres archivos; ponlos en una carpeta y apunta ESPRESSO_PSEUDO a ella.
#   C.pbe-n-kjpaw_psl.1.0.0.UPF   b_pbe_v1.4.uspp.F.UPF   H.pbe-rrkjus_psl.1.0.0.UPF
export ESPRESSO_PSEUDO=$HOME/pseudos/sssp
export ASE_ESPRESSO_COMMAND="mpirun -np 4 pw.x -in PREFIX.pwi > PREFIX.pwo"
export OMP_NUM_THREADS=1
```

Con 32 GB, 4 procesos MPI es lo razonable para las celdas de 150-225 átomos. D3 entra como
`vdw_corr='dft-d3'`, que pw.x acepta desde la versión 6; la de los repositorios de Ubuntu
recientes es más nueva.

## Correr

```bash
cd bandas_tagami_8-4-2-p
python run_dft.py            # se puede matar y relanzar: sigue donde quedó
```

Cada cálculo deja `tareas/<id>/…json` y al final `resultado.json` con `"terminado": true`.
Se lee de vuelta aquí con `tbkit.dft_exchange.read_result`. Si cambias `solicitud.json` después
de empezar, el conductor se niega a seguir: crea otra carpeta.

## Qué hay y en qué orden

| Carpeta | Átomos | Qué decide | Tiempo aprox. |
|---|---|---|---|
| `h2_molecula`, `h2_grafeno`, `h2_grafenoB` | 2 / 32 | referencias para la energía de enlace | minutos |
| `h2_grafeno_con_H2`, `h2_grafenoB_con_H2` | 34 | E_enlace(H2) en grafeno y BC31 con PBE-D3: la literatura da ≈ −5 → −7 kJ/mol | 1-3 h cada una |
| `bandas_tagami_8-4-2-p` | 168 | brecha indirecta 0.38 eV M→X (Tagami 2014); π da 1.15 eV Γ→R, Xu 0.09 eV en X | horas |
| `bandas_tagami_6-1-1-p` | 176 | metal con líneas nodales alrededor de R (Weng 2015) | horas |
| `bandas_tagami_6-1-2-p`, `_6-1-3-p` | 152 | metales en su DFT; Xu da brecha 0.20 eV en 6-1-2-p | horas |
| `bandas_goldberg_P_GC11`, `_GC20` | 144 / 192 | π y Xu discrepan en GC(2,0) (semimetal contra 0.97 eV) | horas |
| `boro_*` (si están) | 224 | B en un sitio (6,6,6) contra uno (6,6,7), geometrías relajadas con tbkit | horas |

Empieza por las de H₂ (pequeñas: sirven para comprobar la instalación y D3) y luego
`bandas_tagami_8-4-2-p`, que es la validación con un número publicado.

## Ajustes y por qué

- **Bandas:** PBE (el de los pseudopotenciales), 45/360 Ry (SSSP efficiency para C), malla
  Γ-centrada 2×2×2, que en una celda cúbica simple contiene exactamente Γ, X, M y R: los
  autovalores en esos cuatro puntos dan la brecha de 8-4-2-p sin un cálculo de bandas aparte.
  Ensanchamiento Fermi-Dirac 0.02 eV.
- **H₂:** PBE-D3, 60/480 Ry (lo que pide el H de SSSP), malla 6×6×1, 20 Å de vacío. El H₂
  empieza vertical a 3 Å sobre el centro de un hexágono (en BC31, el hexágono que contiene
  al B) y se relaja con todo lo demás (fmax 0.01 eV/Å).
  E_enlace = E(lámina+H₂) − E(lámina) − E(H₂); multiplicar por 96.485 para kJ/mol.
- **Boro:** mismas opciones que las bandas más B; un punto simple sobre la geometría
  relajada por tbkit. La relajación DFT de 225 átomos es para el clúster.

Sin resultados todavía: nada de esto se ha corrido aquí (no hay QE en este entorno). La
mecánica de las carpetas se probó con el motor de pruebas EMT.
