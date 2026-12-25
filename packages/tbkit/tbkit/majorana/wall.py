"""Una cinta finita con dos tramos de distinto nivel de Fermi: ¿salen modos a energía cero?

Usa la banda que cruza el nivel de Fermi con todas las demás integradas (``nambu.banda``), en
una cadena abierta. Vale para energías pequeñas frente a Δ. El desorden es una energía al azar
por celda; ``nambu.finita`` hace lo mismo átomo a átomo, más despacio, y sirve de control.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .nambu import BandaNambu, Completo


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


def perfil(d1: float, d2: float, celdas: int, largo: float, rampa_nm: float = 5.0):
    """Nivel de Fermi local: ``d1`` a la izquierda, ``d2`` a la derecha y un paso suave."""
    x = (np.arange(celdas) - (celdas - 1) / 2) * largo / 10
    paso = 0.5 * (1 + np.tanh(x / max(rampa_nm / 2, 1e-6)))
    return d1 * (1 - paso) + d2 * paso


def pared(modelo: Completo | BandaNambu, d1: float, d2: float, celdas: int = 400,
          rampa_nm: float = 5.0, desorden: float = 0.0, semilla: int = 0, niveles: int = 6,
          angulo: float = 0.0) -> Pared:
    """Cinta con el nivel ``d1`` a la izquierda y ``d2`` a la derecha (eV bajo el tope).

    ``rampa_nm`` es la anchura del paso, ``desorden`` la amplitud (eV) de una energía uniforme
    por celda y ``angulo`` los grados que el imán se sale del plano.
    """
    banda = modelo.banda((d1 + d2) / 2, angulo) if isinstance(modelo, Completo) else modelo
    d = perfil(d1, d2, celdas, banda.largo, rampa_nm)
    r = banda.cadena(d, desorden, semilla, niveles)
    mitad = r.x[-1]
    centro, extremos = np.abs(r.x) < mitad / 3, np.abs(r.x) > 0.75 * mitad
    peso = r.densidad[:, centro].sum(1)
    return Pared(r.x, d, r.niveles, r.densidad, peso, peso + r.densidad[:, extremos].sum(1))
