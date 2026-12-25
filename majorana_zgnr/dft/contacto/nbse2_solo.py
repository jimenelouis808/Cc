"""NbSe2 aislado: sus bandas en los momentos del K del grafeno, para saber qué estados del
contacto son del metal y cuáles un artificio de partir la base en dos.

    python nbse2_solo.py
"""

import numpy as np
from geometrias import A_GRAFENO, nbse2
from gpaw import GPAW, FermiDirac

# --- La misma red y el mismo método que en la celda del grafeno ---
metal, _ = nbse2((1, 0), (0, 1), 3.445 * 0.99)
metal.cell[2] = [0, 0, 18.84]
metal.positions[:, 2] += 7.7
metal.calc = GPAW(mode="lcao", basis="dzp", xc="PBE", h=0.2, occupations=FermiDirac(0.02),
                  kpts=(12, 12, 1), txt=None)
metal.get_potential_energy()
# --- Los 13 momentos del NbSe2 que se pliegan en el K de la supercelda del grafeno ---
M = np.array([[3, 1], [-1, 4]])
qs = []
for n in np.ndindex(13, 13):
    f = np.linalg.solve(M, np.array([2 / 3, 1 / 3]) + n) % 1
    if not any(np.allclose((f - g + 0.5) % 1, 0.5, atol=1e-6) for g in qs):
        qs.append(f)
bandas = metal.calc.fixed_density(kpts=np.c_[qs, np.zeros(len(qs))], symmetry="off", txt=None)
fermi = metal.calc.get_fermi_level()
rec = 2 * np.pi * np.linalg.inv(metal.cell[:2, :2]).T
K = 4 * np.pi / 3 / A_GRAFENO
print(len(qs), "momentos; |q+G| en unidades del K del grafeno")
for i, f in enumerate(qs):
    e = bandas.get_eigenvalues(kpt=i) - fermi
    q = (f + np.array(list(np.ndindex(9, 9))) - 4) @ rec
    r = np.sort(np.hypot(*q.T))[:3] / K
    print(np.round(f, 3), "|q|/K", np.round(r, 2), "E", np.round(e[(e > -1.4) & (e < 1.4)], 2))
