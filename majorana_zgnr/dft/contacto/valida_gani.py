"""Validación: gap inducido en grafeno/NbSe2 frente al giro, contra Gani et al. (Fig. 13).

    uv run python majorana_zgnr/dft/contacto/valida_gani.py gani|nuestro [T_meV ALCANCE VPI [METAL]]

Gani, Steinberg y Rossi, PRB 99, 235404 (2019), arXiv:1903.00475v2: Δ = 0.5 meV, t = 20 meV,
grafeno con el nivel de Fermi 0.40 eV bajo el punto de Dirac. Publican 0.05 meV a 0° y un pico
de 0.087 meV a 23°.

- ``gani``: su modelo continuo, con sus bolsillos K y Γ (ecs. 5 a 12) y un salto constante.
- ``nuestro``: el NbSe2 de tres orbitales y el salto que usa ``tbkit.majorana`` con las cintas.
Los dos van sin impurezas, como el artículo.
"""

import sys

import numpy as np

from tbkit.majorana.superconductor import Salto, Superconductor

quien = sys.argv[1]
T, ALCANCE, VPI = map(float, sys.argv[2:5]) if len(sys.argv) > 2 else (20.0, 0.45, 0.0)
DELTA, DOPADO = 0.5e-3, 0.40

# --- Grafeno: cono de Dirac con v = 1e6 m/s y el átomo B encima del A (enlace según y) ---
AG, HV = 2.46, 6.582
B = np.array([0, AG / np.sqrt(3)])
KG = 4 * np.pi / 3 / AG
ENLACES = [np.array([np.cos(a), np.sin(a)]) * AG / np.sqrt(3) for a in np.radians([90, 210, 330])]
T0 = HV * 2 / np.sqrt(3) / AG


def rota(v, grados):
    c, s = np.cos(np.radians(grados)), np.sin(np.radians(grados))
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


ESQUINAS = [rota(np.array([KG, 0.0]), g) for g in (0, 120, 240)]     # los tres K equivalentes

# --- NbSe2 de Gani: una banda por espín cerca de K (ec. 8) o de Γ (ec. 5) ---
AS = 3.48
U = AS / (2 * np.pi)


def metal_gani(p, i, giro, s):
    """Energía en el momento p (esquina i del grafeno). Usa el bolsillo más cercano."""
    ks = rota(np.array([4 * np.pi / 3 / AS, 0.0]), 120 * i + giro)
    gs = rota(np.array([4 * np.pi / np.sqrt(3) / AS, 0.0]), 120 * i + giro - 30)
    en_gamma = 12 < giro < 48
    k = rota(p - (gs if en_gamma else ks), -giro) * U
    k2 = (k ** 2).sum(-1)
    k3 = 2 * (k[..., 0] ** 3 - 3 * k[..., 0] * k[..., 1] ** 2)        # k+³ + k-³
    if en_gamma:
        return 0.5641 - 7.0640 * k2 + s * 0.5085 * k3
    return 0.4526 - 9.0940 * k2 + 3.07 * k3 + s * (0.0707 - 0.33 * k2)


METAL = sys.argv[5] if len(sys.argv) > 5 else "NbSe2"
sc = Superconductor.cargar(METAL, delta_meV=1e3 * DELTA)
salto = Salto(sc, T, ALCANCE, VPI)
AREAS = np.sqrt(AG ** 2 * np.sqrt(3) / 2 * sc.area)


def hamiltoniano(k, giro, s):
    """H normal de grafeno (2) + metal en los tres momentos. k se mide desde K."""
    m = 1 if quien == "gani" else 3
    h = np.zeros((len(k), 2 + 3 * m, 2 + 3 * m), complex)
    q0 = ESQUINAS[0]
    f = -T0 * sum(np.exp(1j * q0 @ d) * 1j * (k @ d) for d in ENLACES)     # lineal en k
    h[:, 0, 0] = h[:, 1, 1] = DOPADO
    h[:, 0, 1], h[:, 1, 0] = f, f.conj()
    for i, esquina in enumerate(ESQUINAS):
        p, r = k + esquina, slice(2 + i * m, 2 + (i + 1) * m)
        if quien == "gani":
            h[:, r, r] = metal_gani(p, i, giro, s)[:, None, None]
            t = np.full((len(k), 1), 1e-3 * T)
        else:
            c = rota(p, -giro)                                       # ejes del cristal girado
            h[:, r, r] = sc.h(c[:, 0], c[:, 1], s)
            t = salto.momento(c[:, 0], c[:, 1]) / AREAS
        fase = np.exp(-1j * (esquina - q0) @ B)
        h[:, r, 0], h[:, r, 1] = t, t * fase
        h[:, 0, r], h[:, 1, r] = t.conj(), (t * fase).conj()
    return h


def excitacion(k, giro, s):
    """La menor energía de BdG. Por inversión temporal, el bloque de huecos es -H."""
    h = hamiltoniano(k, giro, s)
    n = h.shape[1]
    g = np.zeros((len(k), 2 * n, 2 * n), complex)
    g[:, :n, :n], g[:, n:, n:] = h, -h
    metal = np.arange(2, n)
    g[:, metal, n + metal] = g[:, n + metal, metal] = DELTA
    return np.abs(np.linalg.eigvalsh(g)).min(1)


def gap(giro, angulos=180, radios=700, rmax=0.13):
    """Mínimo sobre la superficie de Fermi: se busca cada cruce y se afina a su alrededor."""
    mejor = np.inf
    r = np.linspace(0.005, rmax, radios)
    for s in (1, -1):
        f = np.radians(np.arange(angulos) * 120 / angulos)            # simetría de orden 3
        u = np.stack([np.cos(f), np.sin(f)], -1)
        k = (r[None, :, None] * u[:, None]).reshape(-1, 2)
        llenas = (np.linalg.eigvalsh(hamiltoniano(k, giro, s)) < 0).sum(1).reshape(angulos, -1)
        a, j = np.where(np.diff(llenas, axis=1) != 0)
        centro, ancho = (r[j] + r[j + 1]) / 2, r[1] - r[0]
        for _ in range(6):                                            # zoom por 5 cada vez
            x = centro[:, None] + ancho * np.linspace(-1, 1, 21)
            e = excitacion((x[..., None] * u[a][:, None]).reshape(-1, 2), giro, s)
            e = e.reshape(x.shape)
            centro, ancho = x[np.arange(len(x)), e.argmin(1)], ancho / 5
        mejor = min(mejor, e.min())
    return 1e3 * mejor


# --- La curva de la Fig. 13 ---
print(f"{quien} {METAL} t {T:g} forma {ALCANCE}/{VPI}: "
      + " ".join(f"{g}:{gap(g):.3f}" for g in (0, 2, 4, 6, 8, 10, 16, 18, 20, 21, 22, 23, 24, 26, 30)))
