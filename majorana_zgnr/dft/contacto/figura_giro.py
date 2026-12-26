"""Figura: fase y gap según el giro y el nivel. El codo une dos giros al nivel del contacto.

    uv run --with matplotlib python majorana_zgnr/dft/contacto/figura_giro.py SALIDA.png fases_giro_fino.txt
"""

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TINTA, GRIS = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": GRIS,
                     "xtick.color": GRIS, "ytick.color": GRIS})
# --- Lectura: {metal: {giro: [(nivel, fase, gap)]}} ---
datos = {}
for linea in open(sys.argv[2]):
    metal, giro = re.match(r"(\S+) giro ([+-]\d+)", linea).groups()
    datos.setdefault(metal, {})[int(giro)] = [
        (int(d), int(f), float(g)) for d, f, g in re.findall(r"(\d+):([+-]\d)·([\d.]+)", linea)]

# --- Una casilla por cálculo: color = fase por gap, número = gap ---
mapa = LinearSegmentedColormap.from_list("fase", ["#f47230", "#efefef", "#257de0"])
fig, ejes = plt.subplots(1, len(datos), figsize=(9.6, 5.6), sharey=True)
for eje, (metal, filas) in zip(ejes, sorted(datos.items()), strict=True):
    giros = sorted(filas)
    niveles = [d for d, _, _ in filas[giros[0]]]
    v = np.array([[f * g for _, f, g in filas[a]] for a in giros]).T
    eje.imshow(v, origin="lower", aspect="auto", cmap=mapa, vmin=-0.4, vmax=0.4)
    for (i, j), x in np.ndenumerate(v):
        eje.text(j, i, f"{'+' if x > 0 else '−'}{abs(x):.2f}", ha="center", va="center", fontsize=9)
    eje.set_xticks(range(len(giros)), [f"{g}°" for g in giros])
    eje.set_yticks(range(len(niveles)), niveles)
    fila = niveles.index(210)
    eje.axhline(fila - 0.5, color=TINTA, lw=1.2)
    eje.axhline(fila + 0.5, color=TINTA, lw=1.2)
    eje.set_title(metal, loc="left", fontsize=11)
    eje.set_xlabel("giro de la cinta sobre el NbSe2")
    eje.tick_params(length=0)
    eje.spines[:].set_visible(False)
ejes[0].set_ylabel("nivel (meV bajo el tope de la banda)")
fig.suptitle("Signo = fase; número = gap (Δ). Entre las líneas, el nivel que deja el contacto",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=170, facecolor="white")
