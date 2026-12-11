# Hélice de 480 dopada: Raman por campo finito con GPAW (L5)

**Piridínico fuera de la cola (2026-12-11).** Sus modos (`piridinico_p037_038/`) salen de la geometría de xu_chn, que colapsa la divacancia (N33–N40 1.97 Å; PBE la reabre a 2.64 Å, `../helix480_xps/LEEME.md`): sobre ella PBE da fuerzas de hasta 8 eV/Å y un dα/dQ ahí no compara nada útil. Un modo sobre la geometría corregida tampoco: tbkit no está en equilibrio ahí y no tiene modos propios que comparar. El piridínico queda en el estudio como límite del modelo, así que se quitó de `run_all.sh` (ahorra unas 45-60 h). La carpeta se deja como registro.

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
  los controles. Un calculador por campo (0, x, y): el SCF en −s parte de la densidad de +s.
  Cambiar el campo con `set()` no ahorra nada en GPAW 26 (descarta la densidad: medido, mismo
  dipolo bit a bit y mismas iteraciones que desde cero). Medido en una cadena pequeña: −s en
  11 iteraciones frente a 13, y dα/ds igual al de seis SCF desde cero dentro de 0.1-0.7 %.
- Estimado con los tiempos de L1 (k 2, ~10 GB): unas 15-20 h por modo. La ronda 1 (un modo por
  dopante) son ~3 días; las tres rondas, más de una semana: lo razonable es la ronda 1 y
  decidir después de verla.
- Se reanuda: cada dipolo se guarda en `mode_K.json` en cuanto converge.

## Qué se compara

GPAW da α estático; tbkit también se calcula estático (ω = 0) en los mismos modos y
desplazamientos (`tb_static_dalpha_dQ` en `modes.json`), así que dα/dQ se compara
componente a componente (xx, yy, xy, en el plano: el eje periódico necesitaría la fase de
Berry). El Raman resonante de tbkit va al lado como contexto: GPAW no da la resonancia.

Sube `compare.json` y los `mode_*.json` de cada carpeta.
