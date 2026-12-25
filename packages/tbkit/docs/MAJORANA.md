# `tbkit-majorana`: Majoranas en cintas de carbono

Ventana guiada para probar una pregunta con cualquier cinta de carbono plana: puesta sobre un
superconductor Ising (NbSe2, MoS2, WS2), ¿atrapa Majoranas, y cómo de protegidos?

```bash
uv sync --all-packages --extra dev --extra gui
uv run tbkit-majorana                                  # ventana
uv run tbkit-majorana --plantilla caso.json            # un caso para editar
uv run tbkit-majorana caso.json --sin-ventana -o r.json
```

En Linux la ventana necesita libEGL, libxkbcommon y las libxcb-* del sistema.

## Recorrido

| Página | Qué hace |
|---|---|
| Inicio | Ejemplos con un clic, recorrido y palabras clave |
| 1 · Cinta | Magnetismo y bandas de la cinta (Janus, zigzag o tu archivo) |
| 2 · Superconductor | Material, Δ y acoplamiento; contornos de Fermi por espín |
| 3 · Punto | Fase topológica, gap y longitud en un nivel de Fermi y un giro; imán y Rashba |
| 4 · Mapa | Lo mismo en una rejilla; propone parejas de tramos de fase opuesta |
| 5 · Pared | Cinta finita con dos tramos: niveles y dónde está cada uno |
| 6 · Informe | Resumen; guarda el caso, los resultados y el mapa |

Cada página dice qué se hace, cómo leerlo y sus límites. Al dejar el ratón sobre un campo sale
su explicación.

## Probar otro sistema

- **Otra cinta.** Página 1, «Desde un archivo». Vale un extxyz de `nanocarbon_lab`: plana, con un
  solo eje periódico, y los dopantes N o B ya puestos. Los H se ignoran.
- **Otro superconductor.** Añade una entrada a `tbkit/parameters/majorana/superconductors.json` con
  la forma de las que hay (modelo de tres orbitales hasta terceros vecinos) y su referencia.

## Qué calcula

1. **Cinta** (`wire.py`). Modelo π de tbkit con Hubbard de campo medio.
2. **Superconductor** (`superconductor.py`). Tres orbitales d por espín, espín-órbita Ising, Δ de
   onda s.
3. **Salto cinta-metal** (`superconductor.py`). Slater-Koster pz-d, normalizado para que valga el
   acoplamiento pedido en el punto K del grafeno.
4. **Metal integrado** (`nambu.py`). Todos los orbitales y los dos espines de la cinta. La
   autoenergía de un superconductor de campo medio es exacta: parte normal A(K), apareamiento
   B(K) y renormalización B(K)/Δ. Las impurezas del metal cambian Δ por Δ + Γ en las integrales.
5. **Fase**. Con el imán en el plano y sin Rashba, H = Xτz + Yτx. El enrollamiento de
   det(X + iY) es un entero exacto; su diferencia entre dos tramos cuenta los Majoranas de la
   frontera.
6. **Gap**. Menor |E| de H v = E(1 + B/Δ)v en toda la zona. Lineal en E: vale para E mucho menor que Δ.
7. **Pared** (`wall.py`). Cadena con la banda que cruza el nivel de Fermi y las demás integradas
   (complemento de Schur). `nambu.finita` lo hace átomo a átomo, sin ventana.
8. **Versión rápida** (`proximity.py`). Una banda y solo el apareamiento. Da D0 y ξ = v/|D0|,
   nunca la fase: sin la parte normal puede equivocarse.

## Lo que no incluye

- Γ (impurezas) es un supuesto, y la fase depende de él: con un metal perfecto algunas parejas
  de tramos desaparecen.
- El acoplamiento (20 meV) es de grafeno extendido sobre NbSe2, no de una cinta. Alcance y Vπ/Vσ
  son supuestos: usa «¿Depende de lo supuesto?».
- La energía de sitio de N y B es la de Hückel de libro. Un par N/B cada 4 celdas apaga el
  magnetismo y solo N lo conserva; el DFT da lo mismo (`majorana_zgnr/LIMITES.md`).
- Δ y nivel de Fermi de MoS2 y WS2 son supuestos.
- No hay transferencia de carga, relajación, onda de densidad de carga ni magnetismo recalculado
  sobre el metal.
- El desorden de la pared es una energía al azar por celda.
- Los dos Majoranas de una pared comparten sitio. Solo los protege una simetría (imán en el plano,
  a lo largo de la cinta si hay Rashba, y sin corriente). No equivalen a dos Majoranas separados.
- Un nivel a cero no demuestra un Majorana. Repite con más celdas, otro desorden, tramos iguales y
  espín-órbita a cero.

- El modelo π acierta con el DFT de la Janus (4,2) aislada en momento y separación magnética, pero su banda
  útil es un cuarto más estrecha: los niveles de puerta son orientativos.

## Comprobaciones (`tests/test_majorana.py`)

- Superconductor: periodicidad, giro de 120° e inversión temporal, exactos.
- Autoenergía completa contra el metal puesto estado a estado: 0.5 %.
- Fase y par de la frontera también en la cinta átomo a átomo con desorden.
- Integral de la autoenergía contra una suma directa: 0.1 %.
- Sin espín-órbita o a 30° el apareamiento es cero; girar 60° cambia el signo.
- Valores del guion original, contrastado aparte con una tira real de 750 Nb (0.04 %).
- Pared con solución conocida: dos Majoranas en la frontera si cambia el signo y ninguno si no.
