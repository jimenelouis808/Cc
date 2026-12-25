"""Una cinta finita con dos tramos de distinto nivel de Fermi: ¿salen modos a energía cero?

La cinta se reduce a la banda que cruza el nivel de Fermi, con tres funciones de K que se
calculan antes: su energía E(K), el apareamiento inducido D(K) y la fracción Z(K) del
estado que queda en la cinta. Las tres pasan a espacio real y forman una cadena de N
celdas con extremos abiertos.

Vale para energías pequeñas frente a Δ (la autoenergía se toma lineal en ω). No incluye la
mezcla con otras bandas ni el espín-órbita de la propia cinta, y el desorden es una energía
al azar por celda, no por átomo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..progress import Progress
from .proximity import autoenergia
from .superconductor import Salto
from .wire import Cinta


@dataclass
class BandaEfectiva:
    """E(K), D(K) y Z(K) en 0 < K < π. Se calcula una vez y sirve para muchas paredes."""

    K: np.ndarray
    energia: np.ndarray          # eV, respecto al tope de valencia (negativa hacia abajo)
    D: np.ndarray                # eV; impar en K
    Z: np.ndarray
    largo: float                 # Å por celda
    delta: float                 # gap del superconductor, eV


def banda_efectiva(cinta: Cinta, salto: Salto, giro: float = 0.0, celdas: int = 400
                   ) -> BandaEfectiva:
    """Las tres funciones de K, con resolución suficiente para una cadena de ``celdas``."""
    tope, espin, b = cinta.valencia()
    K = (np.arange(celdas) + 0.5) * np.pi / celdas
    energia, estados = np.linalg.eigh(cinta.h(K, espin))
    D, Z = np.zeros(celdas), np.zeros(celdas)
    with Progress(celdas, "apareamiento en cada K") as barra:
        for i, q in enumerate(K):
            an, masa = autoenergia(cinta, q, estados[i][:, b], salto, giro, ny=1601)
            D[i], Z[i] = an[0], 1 / (1 + masa[0])
            barra.step()
    return BandaEfectiva(K, energia[:, b] - tope, D, Z, cinta.largo, salto.sc.delta)


@dataclass
class Pared:
    """Espectro de la cadena. Energías en unidades de Δ, posiciones en nm."""

    x: np.ndarray
    d: np.ndarray                # nivel de Fermi local bajo el tope, eV
    niveles: np.ndarray          # los más bajos, E/Δ
    densidad: np.ndarray = field(repr=False)     # [nivel, celda], suma 1 por nivel
    peso_pared: np.ndarray       # parte de cada nivel en el tercio central

    localizado: np.ndarray       # parte en la frontera o en los extremos

    def modos(self) -> int:
        """Cuántos niveles son candidatos a modo cero.

        Han de estar por debajo de 0.1 Δ, separados del siguiente por un factor 4 y
        localizados: un estado extendido que cae cerca de cero por casualidad no cuenta.
        """
        for n in range(len(self.niveles) - 1, 0, -1):
            bajos = self.niveles[:n]
            if bajos[-1] < 0.1 and self.niveles[n] > 4 * bajos[-1] \
                    and self.localizado[:n].min() > 0.8:
                return n
        return 0

    @property
    def en_pared(self) -> float:
        """Majoranas en la frontera (cada nivel son dos mitades)."""
        return float(2 * self.peso_pared[:self.modos()].sum())

    def lectura(self) -> str:
        """Qué se ve, sin afirmar más de lo que el cálculo dice."""
        n, centro = self.modos(), self.en_pared
        if n == 0:
            return ("No hay modos cero claros: ningún nivel está a la vez cerca de cero, "
                    f"separado del resto y localizado. El más bajo, a {self.niveles[0]:.3f} Δ.")
        texto = (f"{n} nivel(es) cerca de cero (hasta {self.niveles[n - 1]:.3f} Δ); el "
                 f"siguiente, a {self.niveles[n]:.2f} Δ. Majoranas en la frontera: "
                 f"{centro:.1f}; en los extremos: {2 * n - centro:.1f}. ")
        if centro > 1.5:
            texto += "Es lo que se espera de un par atrapado en la frontera."
        elif centro < 0.5:
            texto += "Solo están los de los extremos: la frontera no atrapa ninguno."
        else:
            texto += "Reparto intermedio: alarga la cinta antes de concluir."
        return texto + (" Un nivel a cero no demuestra por sí solo un Majorana: repite con más "
                        "celdas, con otro desorden y con el espín-órbita a cero.")


def pared(banda: BandaEfectiva, d1: float, d2: float, celdas: int = 300, rampa_nm: float = 5.0,
          desorden: float = 0.0, semilla: int = 0, niveles: int = 6) -> Pared:
    """Cadena con el nivel ``d1`` a la izquierda y ``d2`` a la derecha (eV bajo el tope).

    ``rampa_nm`` es la anchura del paso de uno a otro y ``desorden`` la amplitud (eV) de una
    energía al azar uniforme por celda.
    """
    if celdas > len(banda.K):
        raise ValueError(f"La banda se calculó para {len(banda.K)} celdas como mucho.")
    n, K = celdas, banda.K
    dist = np.arange(n)
    # Fourier: las funciones pares dan cosenos y la impar, senos.
    par = np.cos(np.outer(dist, K)) / len(K)
    impar = np.sin(np.outer(dist, K)) / len(K)
    i, j = np.indices((n, n))
    r = np.abs(i - j)
    h = (par @ banda.energia)[r]
    p = (impar @ banda.D)[r] * np.sign(j - i)
    raiz = (par @ np.sqrt(banda.Z))[r]
    # Nivel de Fermi local y desorden.
    x = (np.arange(n) - (n - 1) / 2) * banda.largo / 10
    paso = 0.5 * (1 + np.tanh(x / max(rampa_nm / 2, 1e-6)))
    d = d1 * (1 - paso) + d2 * paso
    azar = np.random.default_rng(semilla).uniform(-1, 1, n) * desorden
    h = h + np.diag(d + azar)
    # Renormalización: parte del estado vive en el superconductor.
    a = raiz @ (h + p) @ raiz
    # Con H y P reales el BdG se separa y sus energías son los valores singulares de h + P;
    # los vectores izquierdo y derecho son las dos mitades de Majorana de cada nivel.
    u, s, vt = np.linalg.svd(a)
    orden = np.argsort(s)[:niveles]
    densidad = (u[:, orden].T ** 2 + vt[orden] ** 2) / 2
    mitad = (x[-1] - x[0]) / 2
    centro, extremos = np.abs(x) < mitad / 3, np.abs(x) > 0.75 * mitad
    peso = densidad[:, centro].sum(1)
    return Pared(x, d, s[orden] / banda.delta, densidad, peso,
                 peso + densidad[:, extremos].sum(1))
