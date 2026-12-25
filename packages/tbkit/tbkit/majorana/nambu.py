"""La cinta con todos sus orbitales, los dos espines y toda la autoenergía del superconductor.

``proximity`` proyecta en una banda y se queda con el apareamiento. Aquí se conserva todo:

- A(K): parte normal. Desplaza niveles y presta a la cinta espín-órbita Ising.
- B(K): apareamiento, en todos los pares de sitios.
- M(K): renormalización, -dΣ/dω a energía cero (tiempo que se pasa en el metal).

Como el superconductor es de campo medio, integrarlo así es exacto, no una perturbación. Lo que
queda fuera es que la cinta cambie el metal (su Δ, su carga).

Base de Nambu en cada K: (c_K↑, c_K↓, c†_-K↓, c†_-K↑), espín a lo largo de z. Con el imán de
la cinta en el plano, H = X τz + Y τx, con X e Y hermíticas: H anticonmuta con τy (simetría
quiral). Entonces todo está en Q = X + iY, y el enrollamiento de det Q(K) es un invariante
exacto con todas las bandas: la diferencia entre dos tramos cuenta los Majoranas de su
frontera. Dos cosas añaden un término sin τ y rompen la simetría: el imán fuera del plano y el
espín-órbita Rashba de la interfaz (``rashba``, en eV por enlace C-C).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..progress import Progress
from .hilos import un_hilo
from .superconductor import Salto
from .wire import Cinta


def matrices(cinta: Cinta, K: float, salto: Salto, giro: float = 0.0, ny: int = 2401,
             corte: float = 3.4, gamma: float = 0.0):
    """(A, B) con forma [espín, sitio, sitio], en eV; M = B/Δ. Espín 0 = arriba.

    B va sin el signo del singlete: el apareamiento del espín s es s·B[s].

    ``gamma`` = ħ/2τ (eV) son las impurezas no magnéticas del superconductor, en Born
    autoconsistente. El gap del metal no cambia (teorema de Anderson): ω y Δ crecen por el
    mismo factor 1 + γ/Δ. Por eso basta poner Δ + γ en las integrales; M sigue siendo B/Δ.
    """
    sc, delta, n = salto.sc, salto.sc.delta + gamma, len(cinta.x)
    ky = np.linspace(-corte, corte, ny)
    c, s = np.cos(np.radians(giro)), np.sin(np.radians(giro))
    A, B = np.zeros((2, n, n), complex), np.zeros((2, n, n), complex)
    nmax = int(np.ceil((corte * cinta.largo + np.pi) / (2 * np.pi)))
    for m in range(-nmax, nmax + 1):
        kx = (K + 2 * np.pi * m) / cinta.largo
        if abs(kx) > corte:
            continue
        px, py = c * kx + s * ky, -s * kx + c * ky
        t = salto.momento(px, py)
        fuerte = np.where(np.abs(t).max(1) > 1e-3 * salto.maximo)[0]
        if len(fuerte) < 2:
            continue
        r = slice(fuerte[0], fuerte[-1] + 1)
        t, q = t[r], ky[r]
        fase = np.exp(-1j * (kx * cinta.x + np.outer((q[1:] + q[:-1]) / 2, cinta.y)))
        for i, espin in enumerate((1, -1)):
            e, v = np.linalg.eigh(sc.h(px[r], py[r], espin))
            peso = np.abs(np.einsum("nib,ni->nb", v.conj(), t)) ** 2
            peso = (peso[1:] + peso[:-1]) / 2
            e0, de = e[:-1], np.diff(e, axis=0)
            de = np.where(np.abs(de) < 1e-9, 1e-9, de)
            e1 = e0 + de
            # Integrales exactas por tramos (banda lineal): ∫ε/(ε²+Δ²) y ∫Δ/(ε²+Δ²).
            normal = 0.5 * np.log((e1 ** 2 + delta ** 2) / (e0 ** 2 + delta ** 2)) / de
            par = (np.arctan(e1 / delta) - np.arctan(e0 / delta)) / de
            A[i] -= (fase.conj().T * (peso * normal).sum(1)) @ fase
            B[i] += (fase.conj().T * (peso * par).sum(1)) @ fase
    factor = (ky[1] - ky[0]) / (2 * np.pi * cinta.largo * sc.area)
    return A * factor, B * factor


@dataclass
class BandaNambu:
    """H(K) y métrica P(K) de 2×2 (electrón, hueco) de la banda que cruza el nivel ``d``."""

    K: np.ndarray
    H: np.ndarray
    P: np.ndarray
    d: float
    largo: float
    delta: float

    def cadena(self, d, desorden: float = 0.0, semilla: int = 0, niveles: int = 6) -> "Finita":
        """Cinta finita con el nivel ``d`` (eV) en cada celda y desorden uniforme por celda."""
        from scipy.linalg import eigh, toeplitz

        d = np.asarray(d, float)
        N = len(d)
        if N > len(self.K) // 2:
            raise ValueError("La malla de K necesita al menos el doble de puntos que celdas.")
        r = np.arange(N)
        mas, menos = (np.exp(s * 1j * np.outer(r, self.K)) / len(self.K) for s in (1, -1))
        h, p = np.zeros((2, 2 * N, 2 * N), complex)
        for i in range(2):
            for j in range(2):
                for a, f in ((h, self.H[:, i, j]), (p, self.P[:, i, j])):
                    # Elemento (celda c, celda c') = Σ_K f(K) exp(iK(c - c')) / N_K
                    a[i * N:(i + 1) * N, j * N:(j + 1) * N] = toeplitz(mas @ f, menos @ f)
        local = d - self.d + np.random.default_rng(semilla).uniform(-1, 1, N) * desorden
        h[r, r] += local
        h[N + r, N + r] -= local
        e, v = eigh(h, p, subset_by_index=[N, N + niveles - 1])
        dens = np.abs(v[:N]) ** 2 + np.abs(v[N:]) ** 2
        x = (r - (N - 1) / 2) * self.largo / 10
        return Finita(x, e / self.delta, (dens / dens.sum(0)).T, 0.0)


@dataclass
class Completo:
    """A(K) y B(K) en una malla de K de toda la zona. Se calcula una vez por giro."""

    cinta: Cinta
    K: np.ndarray
    A: np.ndarray                # [K, espín, sitio, sitio]
    B: np.ndarray
    delta: float
    tope: float                  # tope de valencia de la cinta aislada, eV
    rashba: float = 0.0          # eV, por enlace C-C
    azimut: float = 0.0          # dirección del imán en el plano, grados desde el cable

    # -- hamiltoniano en cada K --------------------------------------------
    def bloques(self, d: float, angulo: float = 0.0):
        """(X, Y, P, W) en cada K para el nivel ``d`` (eV bajo el tope).

        P = 1 + M es la métrica (H v = E P v). W es la parte sin τ, que solo aparece si el
        imán sale ``angulo`` grados del plano o hay Rashba.
        """
        w, n = self.cinta, len(self.cinta.x)
        mas, menos = w.h(self.K, 1), w.h(self.K, -1)
        media, canje = (mas + menos) / 2, (mas - menos) / 2
        c, s = np.cos(np.radians(angulo)), np.sin(np.radians(angulo))
        nk = len(self.K)
        X, Y, P, W = (np.zeros((nk, 2 * n, 2 * n), complex) for _ in range(4))
        u, a = slice(0, n), slice(n, 2 * n)
        uno = np.eye(n)
        for i, (r, signo) in enumerate(((u, 1), (a, -1))):
            X[:, r, r] = media - (self.tope - d) * uno + self.A[:, i]
            Y[:, r, r] = signo * self.B[:, i]
            P[:, r, r] = uno + self.B[:, i] / self.delta
            W[:, r, r] = signo * s * canje
        giro = np.exp(1j * np.radians(self.azimut))
        X[:, u, a], X[:, a, u] = c * canje * giro.conj(), c * canje * giro
        if self.rashba:
            # i·λ (σ × d)_z en cada enlace, con d el vector unitario del átomo i al j.
            R = np.zeros((nk, n, n), complex)
            for celda, b in w.saltos.items():
                dx = w.x[None, :] + celda * w.largo - w.x[:, None]
                dy = w.y[None, :] - w.y[:, None]
                enlace = np.abs(b) > 1e-6
                largo = np.where(enlace, np.hypot(dx, dy), 1.0)
                # (σ × d)_z = σx dy - σy dx: el elemento arriba-abajo es dy + i dx.
                R += np.exp(1j * self.K * celda)[:, None, None] * np.where(
                    enlace, 1j * self.rashba * (dy + 1j * dx) / largo, 0)
            W[:, u, a] += R
            W[:, a, u] += R.conj().swapaxes(1, 2)
        return X, Y, P, W

    @un_hilo
    def enrollamiento(self, d: float) -> tuple[int, float]:
        """(invariante, salto de fase máximo). Fiable si el salto es bastante menor que π.

        Basta media zona: la otra mitad gira lo mismo.
        """
        X, Y, _, _ = self._media().bloques(d)
        signo, _ = np.linalg.slogdet(X + 1j * Y)
        paso = np.angle(signo[1:] / signo[:-1])
        return int(round(paso.sum() / np.pi)), float(np.abs(paso).max())

    def _media(self) -> Completo:
        n = len(self.K) // 2
        return replace(self, K=self.K[:n], A=self.A[:n], B=self.B[:n])

    @un_hilo
    def banda(self, d: float, angulo: float = 0.0) -> BandaNambu:
        """La banda de valencia con todas las demás integradas (complemento de Schur).

        Exacto a energía cero y para nivel uniforme. Depende algo de ``d`` porque las otras
        bandas están a una distancia finita: úsese el valor medio de los tramos.
        """
        X, Y, P, W = self.bloques(d, angulo)
        _, espin, b = self.cinta.valencia()
        n, nk = len(self.cinta.x), len(self.K)
        _, v = np.linalg.eigh(self.cinta.h(self.K, espin))
        v = v[:, :, b]
        H, M = np.zeros((nk, 2, 2), complex), np.zeros((nk, 2, 2), complex)
        # Espín del electrón a lo largo del imán; el del hueco, con el ángulo opuesto.
        t = np.radians(angulo) / 2
        giro = [np.array([np.cos(np.pi / 4 - g), np.sin(np.pi / 4 - g)]) for g in (t, -t)]
        if espin < 0:
            giro = [np.array([-g[1], g[0]]) for g in giro]
        giro = [g * np.exp([0, 1j * np.radians(self.azimut)]) for g in giro]
        for i in range(nk):
            h = np.block([[X[i] + W[i], Y[i]], [Y[i], -X[i] + W[i]]])
            m = np.zeros_like(h)
            m[:2 * n, :2 * n] = m[2 * n:, 2 * n:] = P[i]
            u = np.zeros((4 * n, 2), complex)
            # azimut: fase entre las componentes arriba y abajo.
            u[:2 * n, 0], u[2 * n:, 1] = np.kron(giro[0], v[i]), np.kron(giro[1], v[i])
            # Resto del espacio: complemento ortogonal de los dos estados.
            q, _ = np.linalg.qr(u, mode="complete")
            r = q[:, 2:]
            total = u - r @ np.linalg.solve(r.conj().T @ h @ r, r.conj().T @ h @ u)
            H[i], M[i] = total.conj().T @ h @ total, total.conj().T @ m @ total
        return BandaNambu(self.K, H, M, d, self.cinta.largo, self.delta)

    @un_hilo
    def gap(self, d: float, angulo: float = 0.0) -> float:
        """Mínimo de |E| en toda la zona, en Δ (autoenergía lineal en ω).

        Si el ángulo inclina las bandas hasta cruzar cero devuelve un valor casi nulo.
        """
        plano = angulo == 0 and self.rashba == 0
        yo = self._media() if plano else self
        X, Y, P, W = yo.bloques(d, angulo)
        L = np.linalg.inv(np.linalg.cholesky(P))
        Lh = L.conj().swapaxes(1, 2)
        if plano:
            q = L @ (X + 1j * Y) @ Lh
            return float(np.linalg.svd(q, compute_uv=False)[:, -1].min() / self.delta)
        x, y, z = L @ X @ Lh, L @ Y @ Lh, L @ W @ Lh
        e = np.linalg.eigvalsh(np.block([[x + z, y], [y, -x + z]]))
        # Cada K tiene su pareja en -K: basta ver si alguna banda cambia de signo.
        medio = e.shape[1] // 2
        abajo, arriba = e[:, medio - 1].max(), e[:, medio].min()
        return float(max(0.0, min(arriba, -abajo)) / self.delta)


def _uno(args):
    return matrices(*args)


@un_hilo
def completo(cinta: Cinta, salto: Salto, giro: float = 0.0, celdas: int = 400,
             procesos: int = 1, gamma: float = 0.0, ny: int = 1601) -> Completo:
    """Calcula A y B en ``celdas`` puntos (par). Media zona basta: la otra mitad sale por
    inversión temporal, Σ(-K, -s) = Σ(K, s)*."""
    if celdas % 2:
        raise ValueError("Hace falta un número par de puntos.")
    K = (np.arange(celdas) + 0.5) * 2 * np.pi / celdas
    mitad = celdas // 2
    n = len(cinta.x)
    A, B = (np.zeros((celdas, 2, n, n), complex) for _ in range(2))
    tareas = [(cinta, k, salto, giro, ny, 3.4, gamma) for k in K[:mitad]]
    with Progress(mitad, f"superconductor, giro {giro:g}°") as barra:
        if procesos > 1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(procesos) as pool:
                for i, r in enumerate(pool.imap(_uno, tareas, 4)):
                    A[i], B[i] = r
                    barra.step()
        else:
            for i, t in enumerate(tareas):
                A[i], B[i] = matrices(*t)
                barra.step()
    A[mitad:] = A[:mitad][::-1, ::-1].conj()
    B[mitad:] = B[:mitad][::-1, ::-1].conj()
    return Completo(cinta, K, A, B, salto.sc.delta, cinta.valencia()[0])


# --------------------------------------------------------------------------
# Cinta finita átomo a átomo
# --------------------------------------------------------------------------

@dataclass
class Finita:
    """Niveles más bajos de una cinta finita. Energías en Δ, posiciones en nm."""

    x: np.ndarray
    niveles: np.ndarray
    densidad: np.ndarray         # [nivel, celda]
    residuo: float               # error de los niveles, en Δ


def _espacio_real(f: Completo, alcance: int):
    """X, Y (sin nivel de Fermi) y P entre celdas a distancia n = -alcance..alcance.

    La autoenergía decae despacio (el metal es limpio); se corta con una ventana suave.
    """
    X, Y, P, _ = f.bloques(0.0)
    n = np.arange(-alcance, alcance + 1)
    ventana = np.cos(np.pi * n / (2 * (alcance + 1))) ** 2
    fase = np.exp(-1j * np.outer(n, f.K)) / len(f.K)
    # Los saltos de la propia cinta no se recortan: se separan antes de aplicar la ventana.
    w, m = f.cinta, X.shape[1] // 2
    propio = np.zeros((len(n), 2 * m, 2 * m), complex)
    for c, b in w.saltos.items():
        for r in (slice(0, m), slice(m, 2 * m)):
            propio[c + alcance, r, r] = b
    solo = np.einsum("nk,nij->kij", np.exp(1j * np.outer(n, f.K)), propio)
    v = ventana[:, None, None]
    return (n, np.tensordot(fase, X - solo, 1) * v + propio, np.tensordot(fase, Y, 1) * v,
            np.tensordot(fase, P, 1) * v)


def finita(f: Completo, d, alcance: int = 24, desorden: float = 0.0, semilla: int = 0,
           niveles: int = 5) -> Finita:
    """Cinta abierta con el nivel ``d`` (eV bajo el tope) en cada celda.

    ``desorden``: energía al azar uniforme en ±desorden (eV), distinta en cada ÁTOMO.
    Con el imán en el plano basta Q = X + iY; se buscan sus valores singulares más bajos con
    la métrica P por iteración inversa (matriz en bandas).
    """
    from scipy.linalg import eigh
    from scipy.linalg.lapack import zgbtrf, zgbtrs

    d = np.asarray(d, float)
    N, m = len(d), 2 * len(f.cinta.x)
    dist, X, Y, P = _espacio_real(f, alcance)
    ancho = (alcance + 1) * m - 1
    total = N * m
    ab = np.zeros((3 * ancho + 1, total), complex, order="F")
    azar = np.random.default_rng(semilla).uniform(-1, 1, (N, m // 2)) * desorden
    sitio = np.tile(azar, 2) + d[:, None]             # igual para los dos espines
    i, j = np.indices((m, m))
    for k, q in zip(dist, X + 1j * Y, strict=True):   # celda fila c, celda columna c + k
        c = np.arange(max(0, -k), min(N, N - k))
        fila, col = c[:, None, None] * m + i, (c + k)[:, None, None] * m + j
        ab[2 * ancho + fila - col, col] = q
    ab[2 * ancho, np.arange(total)] += sitio.ravel()
    lu, piv, info = zgbtrf(ab, ancho, ancho, overwrite_ab=1)
    if info:
        raise RuntimeError("La matriz de la cinta es singular.")

    def metrica(v):
        """P·v con v de forma [total, columnas]."""
        v = v.reshape(N, m, -1)
        r = np.zeros_like(v)
        for k, p in zip(dist, P, strict=True):
            c0, c1 = max(0, -k), min(N, N - k)
            r[c0:c1] += np.einsum("ij,cjn->cin", p, v[c0 + k:c1 + k], optimize=True)
        return r.reshape(total, -1)

    # E v: Q v = E P u, Q† u = E P v  ->  v = E² Q⁻¹ P Q⁻† P v.
    azar2 = np.random.default_rng(1)
    v = azar2.normal(size=(total, niveles + 4)) + 0j
    antes = None
    for _ in range(40):
        u = zgbtrs(lu, ancho, ancho, metrica(v), piv, trans=2)[0]     # E·u
        pu = metrica(u)
        z = zgbtrs(lu, ancho, ancho, pu, piv)[0]
        pv = metrica(v)
        # Rayleigh-Ritz: <v|P Q⁻¹ P Q⁻† P|v> = <u|P|u> da 1/E² en la métrica de v.
        val, c = eigh(u.conj().T @ pu, v.conj().T @ pv)
        c, val = c[:, ::-1], val[::-1]
        e = 1 / np.sqrt(np.maximum(val, 1e-300))
        izq, der = u @ c, v @ c
        v = z @ c
        v /= np.linalg.norm(v, axis=0)
        cambio = np.inf if antes is None else np.abs(e - antes)[:niveles].max() / f.delta
        antes = e
        if cambio < 1e-6:
            break
    dens = []
    for a in (izq, der):
        q = (np.abs(a[:, :niveles]) ** 2).reshape(N, m, -1).sum(1)
        dens.append(q / q.sum(0))
    x = (np.arange(N) - (N - 1) / 2) * f.cinta.largo / 10
    return Finita(x, antes[:niveles] / f.delta, ((dens[0] + dens[1]) / 2).T, float(cambio))
