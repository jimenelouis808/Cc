"""La cinta: estructura, magnetismo (Hubbard de campo medio de tbkit) y punto de Fermi."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms

from ..hamiltonian import System
from ..hubbard import mean_field
from ..kpoints import mesh
from ..params import pi_model
from ..structure_io import read_structure
from .superconductor import A_GRAFENO

A_CC = A_GRAFENO / np.sqrt(3)


# --------------------------------------------------------------------------
# Estructuras incluidas y lectura de archivos
# --------------------------------------------------------------------------

def _pasiva(xy, simbolos, largo) -> Atoms:
    """Atoms plano con un H en cada átomo de borde (hacen falta para contar electrones π)."""
    xy, simbolos = np.asarray(xy, float), list(simbolos)
    hidrogenos = []
    for r in xy:
        # Con las imágenes de las celdas vecinas: en una celda corta, un mismo átomo es vecino
        # por los dos lados.
        d = np.vstack([xy - r + [n * largo, 0] for n in (-1, 0, 1)])
        v = d[(np.hypot(*d.T) > 0.1) & (np.hypot(*d.T) < 1.75)]
        if len(v) == 2:                                         # dos vecinos: falta uno
            fuera = -v.sum(0) / np.linalg.norm(v.sum(0))
            hidrogenos.append(r + 1.09 * fuera)
    todo = np.vstack([xy, hidrogenos]) if hidrogenos else xy
    ancho = np.ptp(todo[:, 1]) + 20
    pos = np.c_[todo[:, 0], todo[:, 1] - todo[:, 1].min() + 10, np.full(len(todo), 10.0)]
    return Atoms(simbolos + ["H"] * len(hidrogenos), pos, cell=[largo, ancho, 20],
                 pbc=[True, False, False])


def _panal(filas: int, celdas: int):
    """Posiciones de una cinta zigzag de ``filas`` cadenas y ``celdas`` celdas."""
    xy = []
    for q in range(celdas):
        for j in range(filas):
            xa = 0.0 if j % 2 == 0 else A_GRAFENO / 2
            xy += [(q * A_GRAFENO + xa, 1.5 * A_CC * j),
                   (q * A_GRAFENO + A_GRAFENO / 2 - xa, 1.5 * A_CC * j + A_CC / 2)]
    return xy


def zigzag(filas: int = 3, celdas: int = 1, dopado: str = "") -> Atoms:
    """Cinta zigzag (H en los bordes). ``dopado``: "" (ninguno), "N", "B" o "N/B".

    El N sustituye un carbono del borde inferior y el B uno del superior, uno por celda
    de ``celdas`` periodos: con más celdas, menos dopante.
    """
    xy, s = _panal(filas, celdas), ["C"] * (2 * filas * celdas)
    if dopado not in ("", "N", "B", "N/B"):
        raise ValueError("Dopado: ninguno, N, B o N/B.")
    if "N" in dopado:
        s[0] = "N"
    if "B" in dopado:
        s[2 * filas * (celdas // 2) + 2 * filas - 1] = "B"
    return _pasiva(xy, s, celdas * A_GRAFENO)


def janus(filas: int = 4) -> Atoms:
    """Cinta Janus (filas, 2): un borde zigzag y, en el otro, un anillo cada tres celdas.

    Solo un borde queda magnético (nanocintas Janus, arXiv:2406.05608).
    """
    xy = _panal(filas, 3)
    x0, y0 = xy[2 * filas - 1]
    y0 += A_CC                                   # el anillo prolonga el panal del borde
    xy += [(x0, y0), (x0 + A_GRAFENO, y0), (x0 + A_GRAFENO / 2, y0 + A_CC / 2)]
    return _pasiva(xy, ["C"] * len(xy), 3 * A_GRAFENO)


def de_archivo(ruta) -> Atoms:
    """Una cinta de cualquier archivo (extxyz de nanocarbon_lab o carbonforge, cif…)."""
    return read_structure(ruta)


# --------------------------------------------------------------------------
# La cinta resuelta
# --------------------------------------------------------------------------

@dataclass
class PuntoFermi:
    """Donde una banda cruza el nivel elegido, con 0 < K < π (K = k · largo de la celda)."""

    K: float
    velocidad: float             # dE/dk en eV·Å, con signo
    vector: np.ndarray           # estado de la banda en los sitios
    espin: int                   # +1 o -1 respecto a la magnetización
    banda: int


@dataclass
class Cinta:
    """Cinta con su magnetismo ya resuelto. x va a lo largo del cable, en Å."""

    nombre: str
    atoms: Atoms
    sitios: list[int]            # átomos con orbital π
    x: np.ndarray
    y: np.ndarray
    largo: float                 # periodo, Å
    saltos: dict = field(repr=False, default_factory=dict)   # {celda: matriz de saltos}
    potencial: np.ndarray = field(repr=False, default=None)  # [espín, sitio], respecto a E_F
    momentos: np.ndarray = field(repr=False, default=None)   # μB por sitio
    convergido: bool = True
    iteraciones: int = 0

    def h(self, K, espin: int) -> np.ndarray:
        """H(K) de un espín para uno o varios K."""
        K = np.atleast_1d(np.asarray(K, float))
        m = sum(np.exp(1j * K * n)[:, None, None] * b for n, b in self.saltos.items())
        i = np.arange(len(self.sitios))
        m[:, i, i] += self.potencial[0 if espin > 0 else 1]
        return m

    def bandas(self, K, espin: int) -> np.ndarray:
        return np.linalg.eigvalsh(self.h(K, espin))

    def valencia(self) -> tuple[float, int, int]:
        """(energía del tope, espín, índice) de la banda ocupada más alta.

        Se toma la banda que está llena en más de la mitad de la zona: en un semimetal
        (cinta Janus) el tope puede quedar algo por encima del nivel de Fermi neutro.
        """
        K = np.linspace(0, np.pi, 401)
        mejor = None
        for s in (1, -1):
            e = self.bandas(K, s)
            llenas = np.where(np.mean(e < 0, axis=0) > 0.5)[0]
            if len(llenas):
                b = int(llenas.max())
                tope = float(e[:, b].max())
                if mejor is None or tope > mejor[0] + 1e-9:
                    mejor = (tope, s, b)
        if mejor is None:
            raise ValueError("La cinta no tiene bandas ocupadas.")
        return mejor

    def fermi(self, d: float) -> list[PuntoFermi]:
        """Los cruces de las bandas de ambos espines con un nivel ``d`` eV bajo el tope de
        la banda de valencia. Uno solo es lo que hace falta para un cable topológico."""
        mu = self.valencia()[0] - d
        K = np.linspace(1e-4, np.pi - 1e-4, 1601)
        puntos = []
        for s in (1, -1):
            e = self.bandas(K, s) - mu
            for i, b in zip(*np.where(np.diff(np.sign(e), axis=0) != 0), strict=True):
                # Interpolación lineal del cruce, y su estado.
                k = K[i] + (K[i + 1] - K[i]) * e[i, b] / (e[i, b] - e[i + 1, b])
                v = (e[i + 1, b] - e[i, b]) / (K[1] - K[0]) * self.largo
                puntos.append(PuntoFermi(float(k), float(v),
                                         np.linalg.eigh(self.h(k, s))[1][0, :, b], s, int(b)))
        return puntos

    def resumen(self) -> str:
        tope, s, _ = self.valencia()
        otro = [e[e < 0].max() for e in (self.bandas(np.linspace(0, np.pi, 401), -s),)][0]
        aviso = "" if self.convergido else (
            "\nATENCIÓN: el magnetismo no convergió; no uses este resultado.")
        if np.abs(self.momentos).max() < 0.01:
            aviso += ("\nLa cinta NO es magnética: demasiado campo o dopado, o U pequeña. Así no hay "
                      "un canal de un solo espín.")
        return (f"{self.nombre}: {len(self.sitios)} sitios π, periodo {self.largo:.2f} Å.\n"
                f"Momento por celda {self.momentos.sum():+.2f} μB; el mayor de un átomo, "
                f"{np.abs(self.momentos).max():.2f} μB.\n"
                f"Tope de valencia a {tope:+.3f} eV del nivel neutro; el del otro espín, a "
                f"{otro:+.3f} eV.{aviso}")


def _orienta(atoms: Atoms, eje: int):
    """Coordenadas (x a lo largo del cable, y en el plano) y el periodo; exige cinta plana."""
    u = atoms.cell[eje] / np.linalg.norm(atoms.cell[eje])
    c = np.array([a.position for a in atoms if a.symbol != "H"])
    x = c @ u
    perp = c - np.outer(x, u)
    centro = perp - perp.mean(0)
    _, _, v = np.linalg.svd(centro, full_matrices=False)
    w = v[0] - (v[0] @ u) * u
    w /= np.linalg.norm(w)
    grosor = np.ptp(centro @ np.cross(u, w))
    if grosor > 0.5:
        raise ValueError(f"La estructura no es plana ({grosor:.2f} Å de grosor): el modelo "
                         "supone todos los carbonos a la misma altura del superconductor.")
    # Sentido fijo de y: el ajuste por SVD lo deja libre.
    if w[np.argmax(np.abs(w))] < 0:
        w = -w
    return x, centro @ w, float(np.linalg.norm(atoms.cell[eje]))


def resuelve(atoms: Atoms, nombre: str = "cinta", t: float = 2.88, U: float = 2.88,
             campo: float = 0.0, puntos_k: int = 48) -> Cinta:
    """Magnetismo de la cinta con el Hubbard de tbkit.

    ``t`` y ``U`` en eV; ``campo`` es el campo eléctrico transversal en eV/Å (rompe la
    igualdad entre los dos bordes de una cinta zigzag).
    """
    modelo = pi_model(t=-abs(t))
    sistema = System.build(atoms, modelo)
    ejes = [i for i, si in enumerate(sistema.k_axes) if si]
    if len(ejes) != 1:
        raise ValueError(f"Hace falta una estructura periódica en un solo eje; esta lo es en "
                         f"{len(ejes)}.")
    eje = ejes[0]
    sitios = list(sistema.basis.atoms)
    pesados = [i for i, a in enumerate(atoms) if a.symbol != "H"]
    if sitios != pesados:
        raise ValueError("Hay elementos sin parámetros π (el modelo describe C, N, B y O).")
    x, y, largo = _orienta(atoms, eje)
    # El campo eléctrico es una energía de sitio que crece a lo ancho.
    sistema.onsite = sistema.onsite + campo * y
    malla = [1, 1, 1]
    malla[eje] = puntos_k
    ks, pesos = mesh(sistema, malla)
    try:
        r = mean_field(sistema, U=U, kpts=ks, weights=pesos, guess="antiferro", tol=1e-7)
    except ValueError as error:
        if "bipartita" not in str(error):
            raise
        r = mean_field(sistema, U=U, kpts=ks, weights=pesos, guess="random", tol=1e-7)
    # Saltos agrupados por celda: H(K) = Σ_n B_n exp(iKn).
    n = sistema.basis.size
    saltos = {0: np.zeros((n, n))}
    for enlace, bloque in zip(sistema.bonds, sistema.h_blocks, strict=True):
        c = int(enlace.shift[eje])
        saltos.setdefault(c, np.zeros((n, n)))
        i, j = sistema.basis.first[enlace.i], sistema.basis.first[enlace.j]
        saltos[c][i, j] += bloque[0, 0]
    # Potencial que siente cada espín: la repulsión de los electrones del otro.
    n0 = np.array([modelo.electrons_of(atoms[a].symbol, sistema.coordination()[a])
                   for a in sitios])
    ef = r.solution.fermi
    v = np.array([sistema.onsite + r.U * (r.populations[1] - n0 / 2) - ef,
                  sistema.onsite + r.U * (r.populations[0] - n0 / 2) - ef])
    return Cinta(nombre, atoms, sitios, x, y, largo, saltos, v,
                 r.populations[0] - r.populations[1], r.converged, r.iterations)
