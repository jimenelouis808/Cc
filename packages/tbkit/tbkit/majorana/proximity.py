"""El apareamiento que el superconductor induce en la cinta (segundo orden en el salto).

El electrón de la cinta visita el superconductor y vuelve. Se conserva el momento a lo largo
del cable (salvo vectores de la red de la cinta) y se integra sobre el transversal, así que
las dos redes pueden ser inconmensurables y el cristal, estar girado.

Es la versión rápida: una sola banda y solo el apareamiento. Da la escala (D0, longitud), pero
no la fase: la parte normal que falta desplaza la cinta y puede cambiar el signo. La fase y el
gap salen de ``nambu``.

Con el espín de la cinta en el plano, los dos espines del superconductor aportan
apareamiento de signo contrario: sin espín-órbita se cancelan. Lo que queda, D0, es la
diferencia entre lo que la cinta "ve" de cada espín.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .superconductor import Salto
from .wire import Cinta


@dataclass
class Inducido:
    """Resultado en un punto de Fermi. Energías en eV, longitudes en nm."""

    D0: float                    # apareamiento a energía cero, con signo
    masa: float                  # |dΣ/dω|: cuánto tiempo pasa el electrón en el superconductor
    gap: float                   # gap inducido
    velocidad: float
    kx: float                    # momento más cercano al bolsillo K del superconductor, 1/Å

    @property
    def xi(self) -> float:
        """Longitud de los Majoranas, ħv/|D0|, en nm."""
        return abs(self.velocidad) / max(abs(self.D0), 1e-12) / 10

    @property
    def Z(self) -> float:
        """Fracción del estado que queda en la cinta (0 a 1)."""
        return 1 / (1 + self.masa)

    @property
    def enrollamiento(self) -> int:
        """+1 o -1: dos tramos con signo distinto llevan un par de Majoranas entre ellos."""
        return int(np.sign(self.D0 * self.velocidad))


def autoenergia(cinta: Cinta, K: float, vector, salto: Salto, giro: float = 0.0,
                omegas=(0.0,), ny: int = 2401, corte: float = 3.4, gamma: float = 0.0):
    """(anómala, masa) proyectadas en un estado de la cinta, para cada energía de ``omegas``.

    ``giro`` en grados entre el cable y la fila de átomos metálicos. ``corte`` (1/Å): más
    allá el salto es despreciable. Entre dos puntos de la malla transversal la banda del
    superconductor se toma lineal y la integral se hace exacta: por eso basta una malla
    gruesa aunque Δ sea de décimas de meV. ``gamma`` = ħ/2τ (eV): impurezas no magnéticas
    del superconductor (ver ``nambu.matrices``).
    """
    sc, delta = salto.sc, salto.sc.delta
    omegas = np.asarray(omegas, float)
    if np.any(np.abs(omegas) >= delta):
        raise ValueError("Las energías deben quedar dentro del gap del superconductor.")
    ky = np.linspace(-corte, corte, ny)
    c, s = np.cos(np.radians(giro)), np.sin(np.radians(giro))
    raiz = np.sqrt(delta ** 2 - omegas ** 2)
    ancho, sucio = raiz + gamma, 1 + gamma / raiz      # ω y Δ crecen por el factor «sucio»
    anomala, masa = np.zeros(len(omegas)), np.zeros(len(omegas))
    nmax = int(np.ceil((corte * cinta.largo + np.pi) / (2 * np.pi)))
    for n in range(-nmax, nmax + 1):
        kx = (K + 2 * np.pi * n) / cinta.largo
        if abs(kx) > corte:
            continue
        # Momento en los ejes del cristal girado.
        px, py = c * kx + s * ky, -s * kx + c * ky
        # Amplitud de la cinta en ese momento, por el salto a cada orbital.
        forma = np.exp(-1j * (kx * cinta.x[:, None] + ky * cinta.y[:, None])).T @ vector
        amplitud = salto.momento(px, py) * forma[:, None]
        # Solo el tramo de ky donde la amplitud cuenta (el peso va con su cuadrado).
        fuerte = np.where(np.abs(amplitud).max(1) > 1e-4 * salto.maximo)[0]
        if len(fuerte) < 2:
            continue
        tramo_ky = slice(fuerte[0], fuerte[-1] + 1)
        amplitud = amplitud[tramo_ky]
        for espin in (1, -1):
            e, v = np.linalg.eigh(sc.h(px[tramo_ky], py[tramo_ky], espin))
            peso = np.abs(np.einsum("nib,ni->nb", v.conj(), amplitud)) ** 2
            medio, de = (peso[1:] + peso[:-1]) / 2, np.diff(e, axis=0)
            de = np.where(np.abs(de) < 1e-9, 1e-9, de)
            for i, g in enumerate(ancho):
                # ∫ dk / (ε² + g²) en cada tramo, exacta para ε lineal.
                e0 = e[:-1]
                tramo = (np.arctan((e0 + de) / g) - np.arctan(e0 / g)) / (de * g)
                suma = (medio * tramo).sum()
                anomala[i] += 0.5 * espin * delta * sucio[i] * suma
                masa[i] += 0.5 * sucio[i] * suma
    factor = (ky[1] - ky[0]) / (2 * np.pi * cinta.largo * sc.area)
    return anomala * factor, masa * factor


def inducido(cinta: Cinta, punto, salto: Salto, giro: float = 0.0, gamma: float = 0.0) -> Inducido:
    """D0, gap y longitud en un punto de Fermi.

    El gap es la energía E que cumple E (1 + masa(E)) = |anómala(E)|.
    """
    delta = salto.sc.delta
    w = delta * np.array([0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, .97])
    an, masa = autoenergia(cinta, punto.K, punto.vector, salto, giro, w, gamma=gamma)
    y = w * (1 + masa) - np.abs(an)
    cruces = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(cruces):
        i = cruces[0]
        gap = w[i] + (w[i + 1] - w[i]) * -y[i] / (y[i + 1] - y[i])
    else:
        gap = 0.0 if abs(an[0]) < 1e-9 else w[-1]
    # El momento equivalente más próximo a K del superconductor sirve para leer los mapas.
    kx = np.abs((punto.K + 2 * np.pi * np.arange(-12, 13)) / cinta.largo)
    objetivo = 4 * np.pi / 3 / salto.sc.a
    return Inducido(float(an[0]), float(masa[0]), float(gap), punto.velocidad,
                    float(kx[np.argmin(np.abs(kx - objetivo))]))
