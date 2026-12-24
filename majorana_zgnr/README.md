# majorana_zgnr

Nanocintas de grafeno zigzag codopadas con N/B sobre un superconductor Ising (BdG de enlace fuerte).
Objetivo, modelo, supuestos e hitos: `CLAUDE.md`. Estado de H1: `RESULTADOS_H1.md`. Notas de lectura: `ARTICULOS.md`.
Proyecto independiente de los paquetes de `packages/`.

    pip install -r requirements.txt
    OMP_NUM_THREADS=1 python test_regresion.py            # unos 10 s
    cd h1 && PYTHONPATH=.. OMP_NUM_THREADS=1 python h1_mas025.py   # scripts de H1

Los artículos no se incluyen (derechos de autor): Ma et al., arXiv:2506.14999v3; Liu et al., arXiv:1305.6089v4.
`datos/ma_v3_fig2d.npy`: curva (mu en eV, 2Eg en meV) extraída de la Fig. 2(d) de Ma v3; tiene un desfase vertical de ~0.007 meV.
