"""tbkit.majorana: el motor contra controles exactos y valores independientes, y la ventana."""

from __future__ import annotations

import copy
import os
import time

import numpy as np
import pytest
from ase.io import write

from tbkit.majorana import ayuda, cli, tasks, wall, wire
from tbkit.majorana.proximity import autoenergia, inducido
from tbkit.majorana.superconductor import Salto, Superconductor, disponibles


@pytest.fixture(scope="module")
def janus():
    return tasks.cinta(tasks.completa())


@pytest.fixture(scope="module")
def nbse2():
    return Superconductor.cargar("NbSe2")


class TestSuperconductor:
    @pytest.mark.parametrize("clave", sorted(disponibles()))
    def test_simetrias(self, clave):
        """Periódico en la red recíproca, simétrico al girar 120° y con inversión temporal."""
        sc = Superconductor.cargar(clave)
        k = np.random.default_rng(0).uniform(-1, 1, (50, 2))
        e = np.linalg.eigvalsh(sc.h(*k.T, 1))
        for g in ((1, 1 / np.sqrt(3)), (0, 2 / np.sqrt(3))):
            q = k + 2 * np.pi / sc.a * np.array(g)
            assert np.allclose(np.linalg.eigvalsh(sc.h(*q.T, 1)), e, atol=1e-10)
        c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
        assert np.allclose(np.linalg.eigvalsh(sc.h(c * k[:, 0] - s * k[:, 1],
                                                   s * k[:, 0] + c * k[:, 1], 1)), e, atol=1e-10)
        assert np.allclose(sc.h(*-k.T, -1), sc.h(*k.T, 1).conj())

    def test_separacion_de_espin_en_K(self, nbse2):
        k = np.array([4 * np.pi / 3 / nbse2.a])
        e = [np.linalg.eigvalsh(nbse2.h(k, 0 * k, s))[0, 0] for s in (1, -1)]
        assert abs(e[0] - e[1]) == pytest.approx(nbse2.soc, abs=1e-3)

    def test_acoplamiento_normalizado(self, nbse2):
        a, b = Salto(nbse2, 20), Salto(nbse2, 40)
        assert np.allclose(2 * a.momento(1.0, 0.3), b.momento(1.0, 0.3))
        with pytest.raises(ValueError):
            Salto(nbse2, 0)


class TestCinta:
    def test_janus_un_electron_sin_pareja(self, janus):
        """Lieb: la subred con un átomo de más deja un momento de 1 μB por celda."""
        assert janus.convergido
        assert janus.momentos.sum() == pytest.approx(1.0, abs=1e-3)
        assert len(janus.fermi(0.1)) == 1

    def test_zigzag_sin_campo_tiene_dos_canales(self):
        w = wire.resuelve(wire.zigzag(3))
        assert abs(w.momentos.sum()) < 1e-6 and len(w.fermi(0.1)) == 2

    def test_archivo_girado_da_lo_mismo(self, tmp_path, nbse2):
        """Una cinta orientada de otra forma en el archivo es la misma cinta."""
        atoms = wire.zigzag(3)
        girada = atoms.copy()
        girada.rotate(35, "z", rotate_cell=True)
        write(tmp_path / "c.extxyz", girada)
        r = []
        for a in (atoms, wire.de_archivo(tmp_path / "c.extxyz")):
            w = wire.resuelve(a, campo=0.12)
            r.append(abs(inducido(w, w.fermi(0.1)[0], Salto(nbse2)).D0))
        assert r[0] == pytest.approx(r[1], rel=1e-3)

    def test_rechaza_lo_que_no_es_una_cinta(self):
        plana = wire.zigzag(3)
        plana.positions[0, 2] += 1.0
        with pytest.raises(ValueError, match="plana"):
            wire.resuelve(plana)
        molecula = wire.zigzag(3)
        molecula.pbc = False
        with pytest.raises(ValueError, match="un solo eje"):
            wire.resuelve(molecula)


class TestProximidad:
    def test_integral_exacta(self, janus, nbse2):
        """La integral por tramos contra una suma directa en una malla muy fina."""
        sc = copy.copy(nbse2)
        sc.delta = 0.02                               # ancho grande: la suma directa converge
        sa, p = Salto(sc), janus.fermi(0.1)[0]
        an, _ = autoenergia(janus, p.K, p.vector, sa)
        ky, total = np.linspace(-3.4, 3.4, 12001), 0.0
        for n in range(-5, 6):
            kx = (p.K + 2 * np.pi * n) / janus.largo
            if abs(kx) > 3.4:
                continue
            forma = np.exp(-1j * (kx * janus.x[:, None] + ky * janus.y[:, None])).T @ p.vector
            t = sa.momento(kx + 0 * ky, ky) * forma[:, None]
            for s in (1, -1):
                h = sc.h(kx + 0 * ky, ky, s)
                g = np.linalg.solve(h @ h + sc.delta ** 2 * np.eye(3), t[..., None])[..., 0]
                total += 0.5 * s * sc.delta * (t.conj() * g).sum().real
        total *= (ky[1] - ky[0]) / (2 * np.pi * janus.largo * sc.area)
        assert an[0] == pytest.approx(total, rel=1e-3)

    def test_controles(self, janus, nbse2):
        """Sin espín-órbita, nada; a 30°, nada; girar 60° cambia el signo."""
        p = janus.fermi(0.1)[0]
        base = inducido(janus, p, Salto(nbse2))
        sin = inducido(janus, p, Salto(Superconductor.cargar("NbSe2", soc=0)))
        assert abs(sin.D0) < 1e-10 and sin.gap == 0
        assert abs(inducido(janus, p, Salto(nbse2), 30).D0) < 1e-8
        assert inducido(janus, p, Salto(nbse2), 60).D0 == pytest.approx(-base.D0, rel=1e-6)

    @pytest.mark.parametrize("d, D0, gap", [(0.1, 6.45, 0.530), (0.2, 0.434, 0.071)])
    def test_valores_de_referencia(self, janus, nbse2, d, D0, gap):
        """Los del guion original (majorana_zgnr/ideas/nbse2.py), escrito aparte y contrastado
        con una tira real de NbSe2."""
        r = inducido(janus, janus.fermi(d)[0], Salto(nbse2))
        assert abs(r.D0) * 1e3 == pytest.approx(D0, rel=0.03)
        assert r.gap / nbse2.delta == pytest.approx(gap, abs=0.005)


def _banda(signo_cambia: bool, n: int = 400) -> wall.BandaEfectiva:
    """Cadena de un espín con solución conocida: D(K) cambia de signo en K = π/2, o no."""
    K = (np.arange(n) + 0.5) * np.pi / n
    D = 1e-1 * (np.sin(2 * K) if signo_cambia else np.sin(K))
    return wall.BandaEfectiva(K, 2 * np.cos(K) - 2, D, np.ones(n), 10.0, 0.1)


class TestPared:
    @pytest.mark.parametrize("desorden", [0.0, 0.1])
    def test_par_en_la_frontera_solo_si_cambia_el_signo(self, desorden):
        # ξ ≈ 20 celdas y 200 entre modos: el solape que queda es del orden de exp(-10).
        for cambia, en_pared, modos in ((True, 2, 2), (False, 0, 1)):
            q = wall.pared(_banda(cambia), 1.0, 3.0, 400, 5, desorden)
            assert q.modos() == modos and q.niveles[modos - 1] < 1e-3
            assert q.en_pared == pytest.approx(en_pared, abs=0.05)

    def test_sin_apareamiento_no_hay_modos(self):
        b = _banda(True)
        b.D[:] = 0
        q = wall.pared(b, 1.0, 3.0, 400)
        assert q.modos() == 0 and "No hay modos" in q.lectura()

    def test_janus_con_dos_tramos(self, janus):
        """El caso de la portada: par en la frontera con 40/100 meV, ninguno con 100/100."""
        caso = tasks.completa()
        b = tasks.banda_pared(janus, caso)
        assert tasks.pared(b, caso).en_pared == pytest.approx(2, abs=0.3)
        caso["pared"]["d1_meV"] = 100.0
        assert tasks.pared(b, caso).en_pared < 0.1


class TestCasos:
    def test_ida_y_vuelta_y_claves_malas(self, tmp_path):
        caso = tasks.completa({"cinta": {"filas": 5}})
        assert tasks.abre(tasks.guarda(tmp_path / "c.json", caso, {"x": np.nan})) == caso
        with pytest.raises(ValueError, match="cinta.fila"):
            tasks.completa({"cinta": {"fila": 5}})

    def test_mapa_parejas_y_csv(self, janus, tmp_path):
        caso = tasks.completa({"mapa": {"d_min": 40, "d_max": 100, "d_n": 2, "giro_n": 1}})
        m = tasks.mapa(janus, caso)
        par = tasks.parejas(m)[0]
        assert (par["d1_meV"], par["d2_meV"]) == (40, 100)
        assert len(tasks.mapa_csv(tmp_path / "m.csv", m).read_text().splitlines()) == 3

    def test_sin_ventana(self, tmp_path, capsys):
        caso = tasks.guarda(tmp_path / "c.json", tasks.completa())
        assert cli.main([str(caso), "--sin-ventana", "--sin-mapa", "-o",
                         str(tmp_path / "r.json")]) == 0
        assert (tmp_path / "r.json").exists() and "frontera" in capsys.readouterr().out
        assert cli.main([str(tmp_path / "no.json")]) == 2

    def test_ejemplos_validos(self):
        for _, cambios in ayuda.EJEMPLOS.values():
            tasks.completa(cambios)


# --------------------------------------------------------------------------
# La ventana (se salta si falta PySide6, salvo en CI)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ventana():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication

        from tbkit.majorana.app import Ventana
    except ImportError as error:
        if os.environ.get("TBKIT_GUI_REQUIRED"):
            raise
        pytest.skip(f"sin ventana: {error}")
    app = QApplication.instance() or QApplication([])
    v = Ventana()
    v.errores = []
    v.error = lambda texto, _traza="": v.errores.append(texto)

    def espera(segundos=100):
        fin = time.time() + segundos
        while (v.runner.running or v.runner.queue) and time.time() < fin:
            app.processEvents()
            time.sleep(0.01)
        assert not v.runner.running, "el cálculo no terminó"
    v.espera = espera
    yield v
    v.close()


class TestVentana:
    def test_todo_campo_y_boton_lleva_ayuda(self, ventana):
        from PySide6.QtWidgets import QLabel

        for pagina in ventana.paginas.values():
            assert "Qué se hace" in pagina.guia.text()
            for control in pagina.campos.values():
                if control is not getattr(pagina, "archivo", None):
                    assert control.toolTip(), (pagina.titulo, type(control), [
                        x.text() for x in pagina.findChildren(QLabel)])

    def test_los_campos_guardan_el_caso(self, ventana):
        caso = tasks.completa({"cinta": {"tipo": "zigzag", "filas": 6, "dopado": "N"},
                               "superconductor": {"soc": 0.0}, "pared": {"celdas": 250}})
        ventana.pone_caso(caso)
        ventana.lee_campos()
        assert ventana.caso == caso

    def test_recorrido(self, ventana):
        ventana.pone_caso({"mapa": {"d_min": 40, "d_max": 100, "d_n": 2, "giro_n": 1}})
        ventana.paginas["3 · Punto"].calcula()
        ventana.espera()
        ventana.paginas["4 · Mapa"].calcula()
        ventana.espera()
        ventana.paginas["4 · Mapa"].usa_pareja(0)
        assert ventana.caso["pared"]["d1_meV"] == 40
        ventana.paginas["5 · Pared"].calcula()
        ventana.espera()
        ventana.ve_a("6 · Informe")
        assert not ventana.errores
        assert ventana.resultados["pared"]["modos"] == 2
        assert "Majoranas en la frontera" in ventana.paginas["6 · Informe"].texto.toPlainText()

    def test_un_error_se_explica(self, ventana):
        ventana.pone_caso({"cinta": {"tipo": "archivo"}})
        ventana.paginas["1 · Cinta"].calcula()
        ventana.espera()
        assert "archivo" in ventana.errores.pop()
