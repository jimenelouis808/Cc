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
| 3 · Punto | Gap, signo y longitud en un nivel de Fermi y un giro |
| 4 · Mapa | Lo mismo en una rejilla; propone parejas de tramos de signo opuesto |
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
4. **Apareamiento inducido** (`proximity.py`). Autoenergía de segundo orden sobre la banda que
   cruza el nivel de Fermi. D0 es su parte anómala a energía cero; el gap resuelve
   E·(1 + masa(E)) = |anómala(E)|; la longitud es ξ = v/|D0|, y el signo, el de D0·v.
5. **Pared** (`wall.py`). Cadena de una banda con esos E(K) y D(K), y un nivel de Fermi distinto
   en cada mitad.

## Lo que no incluye

- El acoplamiento (20 meV) es de grafeno extendido sobre NbSe2, no de una cinta. Alcance y Vπ/Vσ
  son supuestos: usa «¿Depende de lo supuesto?».
- La energía de sitio de N y B es la de Hückel de libro. Con ella, un par N/B cada 4 celdas apaga el
  magnetismo; solo N lo conserva.
- Δ y nivel de Fermi de MoS2 y WS2 son supuestos.
- No hay transferencia de carga, relajación, onda de densidad de carga ni magnetismo recalculado
  sobre el metal.
- La pared usa una sola banda, y su desorden es una energía al azar por celda.
- Los dos Majoranas de una pared comparten sitio. Solo los protege una simetría (espín en el plano,
  sin corriente). No equivalen a dos Majoranas separados.
- Un nivel a cero no demuestra un Majorana. Repite con más celdas, otro desorden, tramos iguales y
  espín-órbita a cero.

## Comprobaciones (`tests/test_majorana.py`)

- Superconductor: periodicidad, giro de 120° e inversión temporal, exactos.
- Integral de la autoenergía contra una suma directa: 0.1 %.
- Sin espín-órbita o a 30° el apareamiento es cero; girar 60° cambia el signo.
- Valores del guion original, contrastado aparte con una tira real de 750 Nb (0.04 %).
- Pared con solución conocida: dos Majoranas en la frontera si cambia el signo y ninguno si no.
