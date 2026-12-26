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
| s2 → s1′ (equivalente por simetría) | en curso | | cierra el canal de largo alcance |
| s2 → se | — | — | descartado: la recta cruza la pared (energías +17 a +23 eV) |
