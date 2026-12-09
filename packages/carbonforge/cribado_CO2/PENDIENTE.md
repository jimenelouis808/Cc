# Pendiente del cribado de CO₂/N₂

Estado al 9 de diciembre de 2026. Los pasos 1 a 3 están hechos y en `README.md`. No hay
cálculos en marcha. El informe para leer está en `informe/` (figuras) y en el documento
"Cribado de carbonos porosos para CO₂/N₂: informe de resultados".

## Cabos sueltos de los pasos 1–3

| pendiente | por qué importa | cómo se corre | estado |
|---|---|---|---|
| Steele frente a PBE-D3 | Todo el orden descansa en Steele; el potencial "ab initio" pone la rodilla D por delante de C168 | `pared/dft_steele/correr_todas.sh` en la Legion (GPAW); 10 carpetas con `solicitud.json` | sin resultados |
| Epóxido de C168 abierto en éter | tbkit abre el C–C bajo el O a 2.1 Å; la DFT de cargas es en un punto | relajar `tbkit/estudios/pared_co2/fragmentos/C168_epoxi_e67_p15_p81.extxyz` con DFT (GPAW en la Legion, o PySCF aquí) | sin empezar |
| Densidad de grupos | Todo se hizo con un grupo por cada 170–190 C | `pared/funcionalizar.py` con 2–4 N piridínicos en Goldberg P, el único con ganancia (+3 a 1 bar) | sin empezar |
| Réplicas | Rodilla lonsdaleíta y súper-bcc tienen 1 réplica de GCMC | `gcmc_humos.py` con semillas 21–23 | no cambia a las finalistas |

## Pasos en pausa

1. **Paso 4: agua.** Empezar por Henry del H₂O (K_H y selectividad H₂O/CO₂) en las dos
   finalistas limpias y con N piridínico, –OH y –COOH; decidir con eso el GCMC ternario.
2. **EDLC** con las mismas estructuras, después capacitancia cuántica.

## Cómo rehacer lo que no está versionado

- `configuraciones/` y `pared/configuraciones/`: rehacer con `gcmc_humos.py` y
  `pared/gcmc_pared.py` (cada cadena continúa desde su último punto).
- `tbkit/estudios/pared_co2/dft/*.chk`: rehacer con `correr_dft.sh` (PySCF en un entorno
  propio, `requisitos_pyscf.txt`). Los resultados (`dft/*.json`) sí están versionados.
- Figuras del informe: `python informe/figuras.py finalistas | grupos | instantanea`.
