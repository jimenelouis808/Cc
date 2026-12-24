# Idea candidata: Majoranas de esquina en un cable semimetálico doblado sobre un superconductor Ising

**Principio.** El espín-órbita Ising de una capa tipo NbSe2 cambia de signo cada 60 grados. El apareamiento tipo p inducido en un cable
de un solo espín hereda ese signo. Un giro de 60 grados invierte el signo (unión pi, sin campo ni flujo); uno de 120 no.

**Prueba de concepto** (`doblez*.py`; cadena de un orbital, red triangular, Delta = 0.3 t exagerado, no es un material):

| Caso (brazos de 80 sitios) | Modos con E < 0.001 Delta | Siguiente nivel |
|---|---|---|
| recta | 2 (extremos) | 0.36 Delta |
| giro 120 | 2 (extremos) | 0.29 Delta |
| giro 60 | 4 (2 extremos + 2 en la esquina) | 0.37 Delta |

- Desorden de sitio de hasta 0.3 t (3 realizaciones, brazos de 100): los 4 modos siguen a cero.
- Inclinar el espín hasta 30 grados fuera del plano, o girarlo en el plano en un brazo: siguen a cero.
- Rashba separa el par de la esquina: 0.0026 Delta con 0.03 t y 0.0085 Delta con 0.1 t. Posible mando eléctrico; también es el riesgo.
- El par de la esquina depende de una simetría; no tiene la protección topológica completa de los extremos.

**Lo que puede matarla**
1. Prioridad: arXiv:1308.5664 discute Majoranas en esquinas de 60 y 120 grados en bordes de MoS2; arXiv:1912.03279, cables curvos. Sin leer.
2. En grafeno, un giro de 60 grados cambia la subred del borde exterior, y con ella el espín del borde; uno de 120 la conserva.
   Hay que calcular la esquina real.
3. Gap: con w ~ 20 meV puede ser muy pequeño (ver `RESULTADOS_H1.md`).
4. No se ha encontrado síntesis de cintas zigzag con dobleces de 60 grados.
