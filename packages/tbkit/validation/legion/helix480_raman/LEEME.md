# Hélice de 480 dopada: Raman por campo finito con GPAW (L5)

**Estado (2026-12-07): se llena por dopante.** Cada carpeta aparece cuando termina el
Raman de tbkit de ese dopante (amina, grafítico g024, piridínico, N en pentágono q029);
`run_all.sh` se reescribe entonces con lo que haya. Correr después de L4 (`../helix480_xps`).

Escrito por `out/helix480/legion_l4_l5.py l5 NOMBRE`. Por dopante, hasta tres modos de su
hessiana incrustada: el local más intenso en el Raman resonante de tbkit (lo propio del
dopante), el más intenso de todos si es otro (banda G o D) y un local débil en 1200-1700
cm⁻¹ como control. Cada modo tiene dos geometrías, `mode_K_p` y `mode_K_m` (x₀ ± s·L, el
átomo que más se mueve lo hace 0.01 Å), y en cada una tres SCF: sin campo, campo en x y
campo en y.

```bash
NP=2 nohup bash run_all.sh > todas.log 2>&1 &
python compare.py        # en cualquier momento: compare.json
```

- LCAO dzp, PBE, h 0.2 Å, k (1,1,2) como tbkit, Fermi-Dirac 0.01 eV, campo 0.005 V/Å.
- Por rondas: primero el modo local intenso de cada dopante, luego el más intenso, luego
  los controles. Solo el primer SCF de cada modo parte de cero; los otros cinco reutilizan
  la densidad anterior (si la versión de GPAW no lo permite, rehacen desde cero y lo dicen
  en la salida). Estimado: ~10 GB y unas 8 h por modo con reutilización (~20 h sin ella).
- Se reanuda: cada dipolo se guarda en `mode_K.json` en cuanto converge.

## Qué se compara

GPAW da α estático; tbkit también se calcula estático (ω = 0) en los mismos modos y
desplazamientos (`tb_static_dalpha_dQ` en `modes.json`), así que dα/dQ se compara
componente a componente (xx, yy, xy, en el plano: el eje periódico necesitaría la fase de
Berry). El Raman resonante de tbkit va al lado como contexto: GPAW no da la resonancia.

Sube `compare.json` y los `mode_*.json` de cada carpeta.
