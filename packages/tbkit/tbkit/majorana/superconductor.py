"""El superconductor: bandas de un TMD de tres orbitales y el salto carbono-metal.

Convenios: energías en eV, longitudes en Å, espín s = +1 (arriba) o -1 (abajo) a lo largo
de z. El eje x es la dirección metal-metal (la fila de átomos de Nb o Mo).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import jv

from ..params import PARAMETER_DIR

#: Celda del grafeno (Å). Fija el punto K donde se mide el acoplamiento.
A_GRAFENO = 2.46
ARCHIVO = PARAMETER_DIR / "majorana" / "superconductors.json"


def disponibles(archivo: str | Path = ARCHIVO) -> dict:
    """Los superconductores del archivo de parámetros (se puede dar uno propio)."""
    return json.loads(Path(archivo).read_text(encoding="utf-8"))["superconductors"]


@dataclass
class Superconductor:
    """Un TMD superconductor. ``delta`` en eV; ``soc`` es la λ del espín-órbita."""

    name: str
    a: float
    height: float
    soc: float
    mu: float
    delta: float
    band: int                       # la banda que cruza el nivel de Fermi
    hoppings: dict = field(repr=False, default_factory=dict)
    reference: str = ""
    notes: str = ""

    @classmethod
    def cargar(cls, clave: str = "NbSe2", delta_meV=None, mu=None, soc=None,
               archivo: str | Path = ARCHIVO) -> "Superconductor":
        """Lee ``clave`` del archivo; ``delta_meV``, ``mu`` y ``soc`` cambian su valor."""
        d = disponibles(archivo)[clave]
        sc = cls(d["name"], d["a"], d["height"], d["soc"] if soc is None else float(soc), 0.0,
                 1e-3 * float(d["delta"] if delta_meV is None else delta_meV), d["band"],
                 d["hoppings"], d["reference"], d["notes"])
        if sc.delta <= 0:
            raise ValueError("Δ debe ser mayor que cero.")
        # Un semiconductor se dopa: su nivel se mide desde el mínimo de la banda de conducción.
        if mu is not None:
            sc.mu = float(mu)
        elif d.get("mu") is not None:
            sc.mu = float(d["mu"])
        else:
            q = np.linspace(0, 2 * np.pi / sc.a * 1.2, 1200)
            sc.mu = float(np.linalg.eigvalsh(sc.h(q, 0 * q, 1))[:, sc.band].min()) \
                + d["mu_above_cbm"]
        return sc

    @property
    def area(self) -> float:
        """Área de la celda, Å²."""
        return self.a ** 2 * np.sqrt(3) / 2

    def h(self, kx, ky, s: int) -> np.ndarray:
        """H normal 3×3 (z², xy, x²-y²) para espín ``s`` en cada (kx, ky), relativo a ``mu``.

        Son las ecuaciones de Liu et al. (2013) con saltos hasta terceros vecinos.
        """
        kx, ky = np.broadcast_arrays(np.asarray(kx, float), np.asarray(ky, float))
        p, r3 = self.hoppings, np.sqrt(3)
        a, b = kx * self.a / 2, r3 * ky * self.a / 2
        ca, cb, c2a, c2b, c3a, c4a = (np.cos(x) for x in (a, b, 2 * a, 2 * b, 3 * a, 4 * a))
        sa, sb, s2a, s2b, s3a = (np.sin(x) for x in (a, b, 2 * a, 2 * b, 3 * a))
        m = np.zeros(kx.shape + (3, 3), complex)
        # Diagonal: energía de cada orbital más sus saltos a sí mismo.
        m[..., 0, 0] = (p["e1"] + 2 * p["t0"] * (2 * ca * cb + c2a)
                        + 2 * p["r0"] * (2 * c3a * cb + c2b) + 2 * p["u0"] * (2 * c2a * c2b + c4a))
        m[..., 1, 1] = (p["e2"] + p["t11"] * (ca * cb + 2 * c2a) + 3 * p["t22"] * ca * cb
                        + 4 * p["r11"] * c3a * cb + 2 * (p["r11"] + r3 * p["r12"]) * c2b
                        + (p["u11"] + 3 * p["u22"]) * c2a * c2b + 2 * p["u11"] * c4a)
        m[..., 2, 2] = (p["e2"] + 3 * p["t11"] * ca * cb + p["t22"] * (ca * cb + 2 * c2a)
                        + 2 * p["r11"] * (2 * c3a * cb + c2b)
                        + 2 / r3 * p["r12"] * (4 * c3a * cb - c2b)
                        + (3 * p["u11"] + p["u22"]) * c2a * c2b + 2 * p["u22"] * c4a)
        # Mezcla entre orbitales.
        m[..., 0, 1] = (2j * p["t1"] * (s2a + sa * cb) - 2 * r3 * p["t2"] * sa * sb
                        + 2 * (p["r1"] + p["r2"]) * s3a * sb - 2 * r3 * p["u2"] * s2a * s2b
                        + 2j * (p["r1"] - p["r2"]) * s3a * cb
                        + 2j * p["u1"] * s2a * (2 * c2a + c2b))
        m[..., 0, 2] = (2j * r3 * p["t1"] * ca * sb + 2 * p["t2"] * (c2a - ca * cb)
                        - 2 / r3 * (p["r1"] + p["r2"]) * (c3a * cb - c2b)
                        + 2 * p["u2"] * (c4a - c2a * c2b)
                        + 2j / r3 * (p["r1"] - p["r2"]) * sb * (c3a + 2 * cb)
                        + 2j * r3 * p["u1"] * c2a * s2b)
        m[..., 1, 2] = (r3 * (p["t22"] - p["t11"]) * sa * sb + 4j * p["t12"] * sa * (ca - cb)
                        + 4 * p["r12"] * s3a * sb + r3 * (p["u22"] - p["u11"]) * s2a * s2b
                        + 4j * p["u12"] * s2a * (c2a - c2b))
        # Espín-órbita Ising: mezcla xy y x²-y² con signo contrario en cada espín.
        m[..., 1, 2] += -0.5j * self.soc * s
        for i, j in ((0, 1), (0, 2), (1, 2)):
            m[..., j, i] = m[..., i, j].conj()
        m[..., range(3), range(3)] -= self.mu
        return m


class Salto:
    """Salto entre el orbital pz de un carbono y los tres orbitales d del metal.

    Forma de Slater-Koster, exp(-(r - altura)/alcance), con la razón ``vpi`` = Vπ/Vσ. El
    tamaño se fija para que |t| valga ``t_meV`` en el punto K del grafeno sobre la banda
    activa del superconductor: es la magnitud que da un cálculo DFT de grafeno sobre él.
    El alcance y la razón son SUPUESTOS: barrerlos dice cuánto dependen de ellos los
    resultados.
    """

    def __init__(self, sc: Superconductor, t_meV: float = 20.0, alcance: float = 0.45,
                 vpi: float = 0.0):
        if t_meV <= 0 or alcance <= 0:
            raise ValueError("El acoplamiento y el alcance deben ser mayores que cero.")
        self.sc, self.alcance, self.vpi, self.escala = sc, alcance, vpi, 1.0
        # Transformada de Fourier en 2D: J0 para z², J2 para los dos orbitales de tipo d.
        rho = np.linspace(0, 18 + 20 * alcance, 3001)
        z, g = self._radial(rho)
        self._p = np.linspace(0, 9, 451)
        paso = 2 * np.pi * (rho[1] - rho[0]) * rho
        self._f0 = np.array([(paso * jv(0, q * rho) * z).sum() for q in self._p])
        self._f2 = np.array([-(paso * jv(2, q * rho) * g).sum() for q in self._p])
        # Normalización en K del grafeno, proyectada en la banda activa.
        k = np.array([4 * np.pi / 3 / A_GRAFENO])
        _, v = np.linalg.eigh(sc.h(k, 0 * k, 1))
        t = self.momento(k, 0 * k)[0]
        parte = abs(np.vdot(v[0, :, sc.band], t))
        if parte < 0.05 * np.linalg.norm(t):
            raise ValueError("La banda activa apenas se acopla en K: no sirve para fijar |t|.")
        area_grafeno = A_GRAFENO ** 2 * np.sqrt(3) / 2
        self.escala = 1e-3 * t_meV / (parte / np.sqrt(area_grafeno * sc.area))
        #: El mayor salto en momentos: sirve para descartar lo despreciable.
        self.maximo = self.escala * float(max(np.abs(self._f0).max(), np.abs(self._f2).max()))

    def _radial(self, rho):
        r = np.hypot(rho, self.sc.height)
        n = self.sc.height / r
        v = np.exp(-(r - self.sc.height) / self.alcance)
        z = v * (n * (n * n - (1 - n * n) / 2) + np.sqrt(3) * n * (1 - n * n) * self.vpi)
        return z, v * n * (1 - n * n) * (np.sqrt(3) / 2 - self.vpi)

    def momento(self, px, py) -> np.ndarray:
        """t(p) en eV·Å² para los orbitales (z², xy, x²-y²)."""
        p, f = np.hypot(px, py), np.arctan2(py, px)
        a = self.escala * np.interp(p, self._p, self._f0, right=0.0)
        b = self.escala * np.interp(p, self._p, self._f2, right=0.0)
        return np.stack([a, b * np.sin(2 * f), b * np.cos(2 * f)], -1)
