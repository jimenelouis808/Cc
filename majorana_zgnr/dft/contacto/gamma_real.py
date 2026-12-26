"""De un recorrido libre medido al Γ del modelo: Γ = ħ/2τ = ħ·v/(2·recorrido).

    uv run python majorana_zgnr/dft/contacto/gamma_real.py RECORRIDO_NM [RECORRIDO_NM...]

La velocidad es la media sobre la superficie de Fermi del NbSe2 del modelo. SUPUESTO: el
recorrido de transporte vale como recorrido entre choques. El de transporte es igual o mayor
(no cuenta los choques a ángulo pequeño), así que el Γ que sale es un mínimo.
"""

import sys

import numpy as np

from tbkit.majorana.superconductor import Superconductor

for metal in ("NbSe2", "NbSe2-DFT", "NbSe2-DFT-b"):
    sc = Superconductor.cargar(metal)
    # --- Velocidad en una malla de la zona completa, con peso en el nivel de Fermi (10 meV) ---
    n = 400
    b = 2 * np.pi / sc.a * np.array([[1, -1 / np.sqrt(3)], [0, 2 / np.sqrt(3)]])
    k = (np.indices((n, n)).reshape(2, -1).T / n) @ b
    v2, peso = [], []
    for s in (1, -1):
        def e(dx=0.0, dy=0.0, s=s):
            return np.linalg.eigvalsh(sc.h(k[:, 0] + dx, k[:, 1] + dy, s))[:, sc.band]
        h = 1e-3
        v2.append(np.hypot((e(h) - e(-h)) / (2 * h), (e(0, h) - e(0, -h)) / (2 * h)))
        peso.append(np.exp(-(e() / 0.01) ** 2))
    v, w = np.concatenate(v2), np.concatenate(peso)
    media = (v * w).sum() / w.sum()
    estados = w.sum() / (0.01 * np.sqrt(np.pi)) / n ** 2
    # --- Otra vía: la resistencia de la capa, σ = (e²/ħ)·N·ħv·recorrido/2 ---
    por_area = estados / sc.area
    rec = 2 / 240 / 2.434e-4 / (por_area * media) / 10
    print(f"{metal}: 240 Ω por cuadro -> {rec:.1f} nm, Γ {1e3 * media / (20 * rec):.1f} meV")
    print(f"{metal}: ħv media {media:.2f} eV·Å, {estados:.1f} estados/eV por celda; "
          + ", ".join(f"{x} nm -> Γ {1e3 * media / (20 * float(x)):.1f} meV" for x in sys.argv[1:]))
