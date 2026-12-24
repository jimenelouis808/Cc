# Majorana en nanocintas de grafeno dopadas sobre un superconductor Ising

## Objetivo
1. Reproducir el modelo de Ma, Pizzochero y Chaudhary (arXiv:2506.14999).
2. Probar una hipótesis propia: el codopaje ordenado N/B en bordes opuestos puede sustituir al campo eléctrico externo y sostener la fase topológica.
3. Optimizar la secuencia de dopantes para maximizar el gap topológico con desorden.

## Modelo
H = H_cinta + H_SC + H_túnel, en formalismo Bogoliubov-de Gennes (BdG).
- Cinta: orbital pz, W = 3 cadenas zigzag, t = U = 2.88 eV, campo medio de Hubbard autoconsistente y congelado, F = 0.12 V/Å, magnetización en el plano (eje x).
- SC: red triangular bajo la subred B, orbitales dxy y dx²-y², λ' = 0.2 eV, μ' = 1.0 eV, Δ = 1 meV local singlete, espín cuantizado en z.
- Túnel vertical: w = 0.1 eV, conserva espín en la base z.
- Invariante: ν = signo Pf(k=0) · signo Pf(k=π). ν = -1 es topológico.

## Supuestos nuestros (el artículo no los especifica en el texto consultado)
- Hoppings del SC: t11, t12, t22 = 0.218, 0.338, 0.057 eV, MoS2-GGA. VERIFICADOS contra la Tabla II de Liu et al. 2013 (PRB 88, 085433; arXiv:1305.6089v4). Ma et al. solo citan a Liu; no dicen qué material usan.
- Energía de sitio del SC: eps2 = 0. La Tabla II de Liu da 2.104 eV; con ese valor cambia mucho el gap. Ma et al. no dicen cuál usan.
- Las versiones del preprint usan parámetros distintos: v1 y v2, Δ = 40 meV, F = 0.12 V/nm y ejemplo en μ = +0.25 eV; v3, Δ = 1 meV, F = 0.12 V/Å y ejemplo en μ = -0.23 eV. Anotar siempre qué versión se compara.
- Potencial del dopante V: parámetro libre. Debe salir de DFT.

## Resultados de referencia (test_regresion.py)
- μ = -0.25 eV: ν = -1, gap = 0.111 Δ. El artículo (v3, Fig. 2d) da cerca de 0.365 Δ. NO reproducido.
- μ = +0.25 eV: ν = -1, gap = 0.100 Δ. El artículo (v3) da 0.149 Δ. NO reproducido. El pie de la Fig. S4 atribuye el 0.149 a μ = -0.25, pero sus paneles dicen 0.25 y la Fig. 2d lo confirma en +0.25.
- Δ = 40 meV, 1000 celdas: par de modos en 0.005 Δ, siguiente nivel en 0.12 Δ.
- El ancho del SC importa: con 3 a 31 filas, ν se mantiene en -1 casi siempre, pero el gap a μ = -0.25 va de 0.11 a 0.99 Δ. Los gaps con 3 filas NO están convergidos.
- F = 0 sin dopantes: ν = +1. F = 0 con N/B cada 3 o 4 celdas y V de 0.5 a 1 eV: ν = -1 en todos los μ probados (3, 7 y 11 filas de SC).
- V de 1.5 eV o más con m = 3 o 4: se pierde el magnetismo y no hay fase topológica por esta vía.

## Archivos
- zgnr_bdg.py: modelo base, SCF, Pfaffiano, gap, cadena finita.
- codopaje.py: supercelda con N/B y SCF.
- ancho_sc.py: SC de ancho variable (usar siempre blocks_wide para resultados finales).
- codopaje_ancho.py: codopaje con SC ancho (tarda unos 10 min en 2 núcleos).
- test_regresion.py: correr antes y después de cada cambio.

## Hitos
- H1. Verificar hoppings y eps2; cerrar la diferencia 0.111 vs 0.149, o escribir a los autores.
- H2. Sustituir la tira de SC por una función de Green semi-infinita. Sin esto no se publica ningún gap.
- H3. DFT (SIESTA o QE) de ZGNR con N/B: extraer V y comprobar que hay semimetalicidad con F = 0. Criterio de paro: si V efectivo destruye el magnetismo a toda distancia razonable, probar dopantes en filas interiores.
- H4. DFT de la interfaz con NbSe2 (7 celdas de cinta por 5 de NbSe2): w, λ inducido y Rashba.
- H5. Desorden: posiciones de dopantes, vacancias, μ. Reportar distribuciones, no el mejor caso.
- H6. Optimizar la secuencia de dopantes. Objetivo: percentil 10 del gap con desorden, con ν = -1. Empezar con CMA-ES o algoritmo genético; pasar a JAX en GPU si hace falta gradiente.

## Reglas
- Nunca afirmar "Majorana" solo por un estado a energía cero. Exigir ν = -1, cierre y reapertura del gap, localización en ambos extremos y estabilidad con desorden.
- Cambiar parámetros solo por argumentos, no editando P.
- Marcar cada resultado como: reproducido, nuevo o no convergido.
- No inventar parámetros de literatura: citar tabla y artículo, o marcar como supuesto.
