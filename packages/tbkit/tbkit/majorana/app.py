"""La ventana ``tbkit-majorana``: seis páginas en orden, cada una con su guía.

Aquí solo hay ventana y gráficas. Los cálculos están en ``tasks`` y corren en otro proceso
(``tbkit.gui.worker``, el mismo de tbkit-gui), así que «Cancelar» los para de verdad. Los
textos están en ``ayuda``.
"""

from __future__ import annotations

import copy
import json
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..gui.worker import Runner
from . import ayuda, tasks

# Colores de las gráficas (seguros para daltonismo): azul/naranja para espín y para signo.
AZUL, NARANJA, AGUA, TINTA, GRIS, REJILLA = ("#257de0", "#f47230", "#00b894", "#191919", "#666666",
                                             "#e7e7e7")
SIGNO = LinearSegmentedColormap.from_list("signo", [AZUL, "#efefef", NARANJA])
MOMENTO = SIGNO.reversed()              # momento positivo = espín arriba = azul


# --------------------------------------------------------------------------
# Piezas comunes a todas las páginas
# --------------------------------------------------------------------------

class Grafica(QWidget):
    """Una figura de matplotlib con su barra (zoom, guardar imagen)."""

    def __init__(self):
        super().__init__()
        self.figura = Figure(figsize=(6, 4.5), dpi=96, layout="constrained", facecolor="white")
        self.lienzo = FigureCanvasQTAgg(self.figura)
        caja = QVBoxLayout(self)
        caja.setContentsMargins(0, 0, 0, 0)
        caja.addWidget(self.lienzo, 1)
        caja.addWidget(NavigationToolbar2QT(self.lienzo, self))

    def ejes(self, filas: int = 1, **kw):
        """Borra la figura y devuelve ejes con el estilo común."""
        self.figura.clear()
        ejes = self.figura.subplots(filas, 1, **kw)
        for e in np.atleast_1d(ejes):
            e.grid(color=REJILLA, lw=0.8)
            e.set_axisbelow(True)
            e.spines[["top", "right"]].set_visible(False)
            e.tick_params(colors=GRIS)
        return ejes

    def dibuja(self):
        self.lienzo.draw_idle()


def numero(minimo, maximo, decimales=2, paso=None):
    """Un campo numérico (entero si no lleva decimales)."""
    campo = QSpinBox() if decimales == 0 else QDoubleSpinBox()
    if decimales:
        campo.setDecimals(decimales)
    campo.setRange(minimo, maximo)
    campo.setSingleStep(paso or (1 if decimales == 0 else 10 ** -decimales * 5))
    campo.setKeyboardTracking(False)
    return campo


class Pagina(QWidget):
    """Guía arriba; a la izquierda los campos y botones, a la derecha gráfica y lectura.

    ``campos`` une cada control con su lugar en el caso: (bloque, clave) -> control.
    """

    titulo = ""

    def __init__(self, ventana):
        super().__init__()
        self.v = ventana
        self.campos = {}
        fuera = QVBoxLayout(self)
        self.guia = QLabel(self._texto_guia())
        self.guia.setWordWrap(True)
        self.guia.setTextFormat(Qt.RichText)
        self.guia.setStyleSheet("QLabel { background: palette(alternate-base); border: 1px solid "
                                "palette(mid); border-radius: 4px; padding: 8px; }")
        fuera.addWidget(self.guia)
        partes = QSplitter(Qt.Horizontal)
        fuera.addWidget(partes, 1)
        izquierda = QWidget()
        self.columna = QVBoxLayout(izquierda)
        self.formulario = QFormLayout()
        self.columna.addLayout(self.formulario)
        desliza = QScrollArea()
        desliza.setWidgetResizable(True)
        desliza.setFrameShape(QScrollArea.NoFrame)
        desliza.setWidget(izquierda)
        partes.addWidget(desliza)
        derecha = QWidget()
        self.derecha = QVBoxLayout(derecha)
        self.derecha.setContentsMargins(0, 0, 0, 0)
        partes.addWidget(derecha)
        partes.setSizes([340, 860])
        partes.setStretchFactor(1, 1)
        self.lectura = QLabel("Todavía no hay resultados en esta página.")
        self.lectura.setWordWrap(True)
        self.lectura.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lectura.setStyleSheet("QLabel { padding: 6px; }")
        self.construye()
        self.columna.addStretch(1)
        self.derecha.addWidget(self.lectura)
        if not hasattr(self, "grafica") and self.titulo == "3 · Punto":
            self.derecha.addStretch(1)              # sin gráfica: el texto, junto a la tabla

    def _texto_guia(self) -> str:
        que, leer, limites = ayuda.PAGINAS[self.titulo]
        partes = [f"<b>Qué se hace.</b> {que}"]
        if leer:
            partes.append(f"<b>Cómo leerlo.</b> {leer}")
        if limites:
            partes.append(f"<b>Límites.</b> {limites}")
        return "<br>".join(partes)

    def construye(self):
        raise NotImplementedError

    # -- campos -----------------------------------------------------------
    def campo(self, texto, bloque, clave, control):
        """Añade un campo con su ayuda y lo une al caso."""
        if isinstance(control, QComboBox):         # un nombre largo no ensancha la columna
            control.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            control.setMinimumContentsLength(12)
        etiqueta = QLabel(texto)
        for w in (etiqueta, control):
            w.setToolTip(ayuda.CAMPOS.get(texto, ""))
        self.formulario.addRow(etiqueta, control)
        self.campos[bloque, clave] = control
        return control

    def boton(self, texto, accion, principal=False):
        b = QPushButton(texto)
        b.setToolTip(ayuda.CAMPOS.get(texto, ""))
        b.clicked.connect(lambda _=False: accion())
        if principal:
            b.setStyleSheet("QPushButton { font-weight: bold; padding: 6px; }")
        self.columna.addWidget(b)
        return b

    def lee(self, caso):
        """Pasa lo que hay en los campos al caso."""
        for (bloque, clave), c in self.campos.items():
            if isinstance(c, QComboBox):
                caso[bloque][clave] = c.currentData()
            elif isinstance(c, QLineEdit):
                caso[bloque][clave] = c.text().strip()
            elif not isinstance(c, QCheckBox):
                caso[bloque][clave] = c.value()

    def escribe(self, caso):
        """Pone los valores del caso en los campos."""
        for (bloque, clave), c in self.campos.items():
            valor = caso[bloque][clave]
            if isinstance(c, QComboBox):
                c.setCurrentIndex(max(0, c.findData(valor)))
            elif isinstance(c, QLineEdit):
                c.setText(str(valor))
            elif isinstance(c, QSpinBox):
                c.setValue(int(valor))
            elif not isinstance(c, QCheckBox):
                c.setValue(float(valor))


# --------------------------------------------------------------------------
# Las seis páginas (y la portada)
# --------------------------------------------------------------------------

class Inicio(Pagina):
    titulo = "Inicio"

    def construye(self):
        self.columna.addWidget(QLabel("<b>Empieza por un ejemplo</b>"))
        for nombre, (texto, _) in ayuda.EJEMPLOS.items():
            b = self.boton(nombre, lambda n=nombre: self.v.carga_ejemplo(n))
            b.setToolTip(texto)
        self.columna.addWidget(QLabel("<b>O abre lo tuyo</b>"))
        self.boton("Abrir un caso guardado…", self.v.abrir)
        texto = QTextBrowser()
        pasos = "".join(f"<li><b>{t}</b>: {q[0]}</li>" for t, q in ayuda.PAGINAS.items()
                        if t != "Inicio")
        ejemplos = "".join(f"<li><b>{n}</b>: {t}</li>" for n, (t, _) in ayuda.EJEMPLOS.items())
        terminos = "".join(f"<p><b>{a}.</b> {b}</p>" for a, b in ayuda.GLOSARIO)
        texto.setHtml(f"<h3>El recorrido</h3><ul>{pasos}</ul><h3>Los ejemplos</h3>"
                      f"<ul>{ejemplos}</ul><h3>Palabras clave</h3>{terminos}")
        self.derecha.addWidget(texto, 1)
        self.lectura.setText("Deja el ratón sobre un campo o un botón para ver qué es.")


class PaginaCinta(Pagina):
    titulo = "1 · Cinta"

    def construye(self):
        tipo = QComboBox()
        for texto, dato in (("Janus (n,2)", "janus"), ("Zigzag", "zigzag"),
                            ("Desde un archivo", "archivo")):
            tipo.addItem(texto, dato)
        self.tipo = self.campo("Tipo", "cinta", "tipo", tipo)
        self.filas = self.campo("Filas", "cinta", "filas", numero(2, 20, 0))
        self.celdas = self.campo("Celdas", "cinta", "celdas", numero(1, 20, 0))
        dopado = QComboBox()
        for texto, dato in (("ninguno", ""), ("N y B", "N/B"), ("solo N", "N"), ("solo B", "B")):
            dopado.addItem(texto, dato)
        self.dopado = self.campo("Dopado", "cinta", "dopado", dopado)
        self.archivo = QLineEdit()
        self.archivo.setPlaceholderText("archivo de la estructura")
        self.campo("Archivo", "cinta", "archivo", self.archivo)
        self.elige = self.boton("Elegir archivo…", self.elegir)
        self.campo("Salto t (eV)", "cinta", "t", numero(0.5, 5))
        self.campo("Repulsión U (eV)", "cinta", "U", numero(0, 10))
        self.campo("Campo (eV/Å)", "cinta", "campo", numero(-1, 1, 3, 0.01))
        self.boton("Calcular la cinta", self.calcula, True)
        self.grafica = Grafica()
        self.derecha.addWidget(self.grafica, 1)
        tipo.currentIndexChanged.connect(self.activa)
        self.activa()

    def activa(self):
        """Solo se pueden tocar los campos que cuentan para el tipo elegido."""
        t = self.tipo.currentData()
        self.filas.setEnabled(t != "archivo")
        self.celdas.setEnabled(t == "zigzag")
        self.dopado.setEnabled(t == "zigzag")
        self.archivo.setEnabled(t == "archivo")
        self.elige.setEnabled(t == "archivo")

    def elegir(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Estructura de la cinta")
        if ruta:
            self.archivo.setText(ruta)

    def calcula(self):
        self.v.lee_campos()
        self.v.con_cinta(lambda w: None)

    def muestra(self, w):
        """Bandas a la izquierda y momento de cada átomo sobre la estructura."""
        b = tasks.bandas(w)
        self.lectura.setText(w.resumen())
        self.grafica.figura.clear()
        e, m = self.grafica.figura.subplots(1, 2, width_ratios=[1.5, 1])
        for nombre, color, estilo in (("arriba", AZUL, "-"), ("abajo", NARANJA, "--")):
            lineas = e.plot(b["K"] / np.pi, b[nombre], color=color, ls=estilo, lw=2)
            lineas[0].set_label(f"espín {nombre}")
        e.axhline(-1e-3 * self.v.caso["punto"]["d_meV"], color=GRIS, lw=1, ls=":",
                  label="nivel de la página 3")
        e.set(xlim=(0, 1), ylim=(-1.5, 1.5), xlabel="K / π (a lo largo de la cinta)",
              ylabel="Energía desde el tope de valencia (eV)", title="Bandas")
        e.grid(color=REJILLA, lw=0.8)
        e.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, fontsize=9)
        maximo = max(np.abs(w.momentos).max(), 1e-3)
        d = np.hypot(w.x[:, None] - w.x, w.y[:, None] - w.y)
        for i, j in zip(*np.where((d > 0.1) & (d < 1.75)), strict=True):
            m.plot(w.x[[i, j]], w.y[[i, j]], color="#c2c2c2", lw=1.5, zorder=1)
        puntos = m.scatter(w.x, w.y, c=w.momentos, cmap=MOMENTO, vmin=-maximo, vmax=maximo, s=90,
                           edgecolors=GRIS, linewidths=0.8, zorder=2)
        for i, a in enumerate(w.sitios):
            if w.atoms[a].symbol != "C":
                m.annotate(w.atoms[a].symbol, (w.x[i], w.y[i]), ha="center", va="center",
                           fontsize=8, color=TINTA)
        m.margins(0.12)
        m.set(aspect="equal", xlabel="x (Å), a lo largo", ylabel="y (Å)", title="Magnetismo")
        self.grafica.figura.colorbar(puntos, ax=m, label="momento (μB)", location="bottom")
        for eje in (e, m):
            eje.spines[["top", "right"]].set_visible(False)
        self.grafica.dibuja()


class PaginaSuper(Pagina):
    titulo = "2 · Superconductor"

    def construye(self):
        from .superconductor import disponibles

        material = QComboBox()
        for clave, d in disponibles().items():
            material.addItem(d["name"], clave)
        self.material = self.campo("Material", "superconductor", "clave", material)
        self.delta = self.campo("Δ (meV)", "superconductor", "delta_meV", numero(0.01, 20))
        self.soc = QCheckBox("incluirlo")
        self.soc.setChecked(True)
        self.campo("Espín-órbita", "superconductor", "soc", self.soc)
        self.campo("Impurezas Γ (meV)", "superconductor", "gamma_meV", numero(0, 200, 1, 1))
        self.campo("Acoplamiento (meV)", "salto", "t_meV", numero(0.5, 200, 1, 1))
        self.campo("Alcance (Å)", "salto", "alcance", numero(0.2, 2))
        self.campo("Vπ / Vσ", "salto", "vpi", numero(-2, 2))
        self.boton("Ver el superconductor", self.calcula, True)
        self.grafica = Grafica()
        self.derecha.addWidget(self.grafica, 1)
        # Al cambiar de material, su Δ de partida.
        material.activated.connect(lambda _: self.delta.setValue(
            disponibles()[material.currentData()]["delta"]))

    def lee(self, caso):
        super().lee(caso)
        caso["superconductor"]["soc"] = None if self.soc.isChecked() else 0.0

    def escribe(self, caso):
        super().escribe(caso)
        self.soc.setChecked(caso["superconductor"]["soc"] != 0.0)

    def calcula(self):
        self.v.lee_campos()
        self.v.corre("Superconductor", tasks.superficie_fermi, copy.deepcopy(self.v.caso),
                     al_final=self.muestra)

    def muestra(self, r):
        e = self.grafica.ejes()
        for nombre, color, estilo in (("arriba", AZUL, "-"), ("abajo", NARANJA, "--")):
            e.contour(r["q"], r["q"], r[nombre], levels=[0], colors=[color], linewidths=2,
                      linestyles=[estilo])
            e.plot([], [], color=color, ls=estilo, lw=2, label=f"espín {nombre}")
        # Dirección del cable y borde de la primera zona de Brillouin.
        g = np.radians(self.v.caso["punto"]["giro"])
        e.plot(1.7 * np.cos(g) * np.array([-1, 1]), -1.7 * np.sin(g) * np.array([-1, 1]),
               color=TINTA, ls=":", lw=1.5, label="dirección del cable")
        f = np.radians(np.arange(0, 361, 60))
        k = 4 * np.pi / 3 / r["a"]
        e.plot(k * np.cos(f), k * np.sin(f), color="#c2c2c2", lw=1.2, label="zona de Brillouin")
        e.set(aspect="equal", xlabel="kx (1/Å)", ylabel="ky (1/Å)",
              title=f"Estados que forman pares en {r['nombre']}")
        e.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        self.grafica.dibuja()
        self.lectura.setText(f"Espín-órbita λ = {1e3 * r['soc']:.0f} meV, Δ = {r['delta_meV']:.2f} "
                             f"meV, nivel de Fermi {r['mu']:.2f} eV.\nFuente: {r['referencia']}.\n"
                             f"{r['notas']}")


class PaginaPunto(Pagina):
    titulo = "3 · Punto"

    def construye(self):
        self.campo("Nivel de Fermi (meV)", "punto", "d_meV", numero(1, 2000, 1, 5))
        self.campo("Giro (°)", "punto", "giro", numero(-180, 180, 1, 1))
        self.campo("Imán fuera del plano (°)", "punto", "angulo", numero(0, 90, 1, 1))
        self.campo("Dirección en el plano (°)", "punto", "azimut", numero(0, 360, 1, 5))
        self.campo("Rashba (meV)", "punto", "rashba_meV", numero(0, 100, 2, 0.5))
        self.boton("Calcular el punto", self.calcula, True)
        self.boton("¿Depende de lo supuesto?", self.sensibilidad)
        self.tabla = QTableWidget(0, 6)
        self.tabla.setHorizontalHeaderLabels(["Qué se cambia", "Canales", "D0 (meV)", "Fase",
                                              "Gap / Δ", "Longitud (nm)"])
        self.tabla.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.horizontalHeader().setStretchLastSection(True)
        self.tabla.setMaximumHeight(230)
        self.derecha.addWidget(self.tabla)
        self.lectura.setStyleSheet("QLabel { padding: 6px; font-size: 14px; }")

    def calcula(self):
        self.v.lee_campos()
        self.v.con_cinta(lambda w: self.v.corre("Punto", tasks.punto, w,
                                                copy.deepcopy(self.v.caso), al_final=self.muestra))

    def sensibilidad(self):
        self.v.lee_campos()
        self.v.con_cinta(lambda w: self.v.corre("Sensibilidad", tasks.sensibilidad, w,
                                                copy.deepcopy(self.v.caso),
                                                al_final=self.muestra_varias))

    def muestra(self, r):
        self.v.resultados["punto"] = r
        self.rellena([{"forma": "la elegida", **r}])
        self.lectura.setText(r["lectura"])

    def muestra_varias(self, filas):
        self.v.resultados["sensibilidad"] = filas
        self.rellena(filas)
        validas = [r for r in filas if "gap" in r]
        if not validas:
            self.lectura.setText(filas[0]["lectura"])
            return
        gaps, signos = [r["gap"] for r in validas], {r["signo"] for r in validas}
        texto = f"Con {len(validas)} variantes, el gap va de {min(gaps):.2f} a {max(gaps):.2f} Δ. "
        self.lectura.setText(texto + ("La fase no cambia." if len(signos) == 1 else
                                      "La fase CAMBIA: aquí no se puede predecir."))

    def rellena(self, filas):
        self.tabla.setRowCount(len(filas))
        for i, r in enumerate(filas):
            hay = "gap" in r
            textos = [r["forma"], str(r["canales"])] + (
                [f"{r['D0_meV']:.2f}", f"{r['signo']:+d}", f"{r['gap']:.2f}", f"{r['xi_nm']:.0f}"]
                if hay else ["—"] * 4)
            for j, t in enumerate(textos):
                self.tabla.setItem(i, j, QTableWidgetItem(t))
        self.tabla.resizeColumnsToContents()


class PaginaMapa(Pagina):
    titulo = "4 · Mapa"

    def construye(self):
        for etiqueta, a, b, n, tope, dec in (("Niveles de", "d_min", "d_max", "d_n", 2000, 0),
                                             ("Giros de", "giro_min", "giro_max", "giro_n", 180, 1)):
            fila = QHBoxLayout()
            for clave, control in ((a, numero(0 if dec else 1, tope, dec, 5 if not dec else 1)),
                                   (b, numero(0 if dec else 1, tope, dec, 5 if not dec else 1)),
                                   (n, numero(1, 200, 0))):
                control.setToolTip(ayuda.CAMPOS[etiqueta])
                self.campos["mapa", clave] = control
                if clave == b:
                    fila.addWidget(QLabel("a"))
                if clave == n:
                    fila.addWidget(QLabel("en"))
                fila.addWidget(control)
            rotulo = QLabel(etiqueta)
            rotulo.setToolTip(ayuda.CAMPOS[etiqueta])
            self.formulario.addRow(rotulo, fila)
        self.boton("Calcular el mapa", self.calcula, True)
        self.columna.addWidget(QLabel("Mejores parejas de tramos (doble clic: a la pared)"))
        self.lista = QListWidget()
        self.lista.itemDoubleClicked.connect(lambda _: self.usa_pareja(self.lista.currentRow()))
        self.columna.addWidget(self.lista)
        self.grafica = Grafica()
        self.grafica.lienzo.mpl_connect("button_press_event", self.clic)
        self.derecha.addWidget(self.grafica, 1)
        self.parejas, self.datos = [], None

    def calcula(self):
        self.v.lee_campos()
        self.v.con_cinta(lambda w: self.v.corre("Mapa", tasks.mapa, w, copy.deepcopy(self.v.caso),
                                                al_final=self.muestra))

    def muestra(self, m):
        self.datos = m
        self.parejas = tasks.parejas(m)
        self.v.resultados.update(mapa=m, parejas=self.parejas)
        self.lista.clear()
        self.lista.addItems([f"giro {p['giro']:.1f}°: {p['d1_meV']:.0f} y {p['d2_meV']:.0f} meV "
                             f"(gaps {p['gap1']:.2f} y {p['gap2']:.2f} Δ)" for p in self.parejas])
        fig = self.grafica.figura
        fig.clear()
        arriba, abajo = fig.subplots(2, 1, sharex=True)

        def bordes(v):
            """Límites de las casillas a partir de sus centros."""
            if len(v) == 1:
                return np.array([v[0] - 0.5, v[0] + 0.5])
            medios = (v[1:] + v[:-1]) / 2
            return np.r_[2 * v[0] - medios[0], medios, 2 * v[-1] - medios[-1]]

        x, y = bordes(m["d_meV"]), bordes(m["giro"])
        finitos = np.abs(m["D0_meV"][np.isfinite(m["D0_meV"])])
        tope = max(float(np.quantile(finitos, 0.97)) if finitos.size else 1.0, 0.1)
        uno = arriba.pcolormesh(x, y, m["D0_meV"], cmap=SIGNO.with_extremes(bad="white"),
                                norm=SymLogNorm(0.1 * tope, vmin=-tope, vmax=tope))
        azul = LinearSegmentedColormap.from_list("gap", ["#efefef", "#84b9f3", "#0e3d7e"])
        dos = abajo.pcolormesh(x, y, m["gap"], cmap=azul, vmin=0, vmax=1)
        fig.colorbar(uno, ax=arriba, label="D0 (meV), signo = fase", ticks=[-tope, 0, tope],
                     format="%.1f")
        fig.colorbar(dos, ax=abajo, label="gap / Δ")
        arriba.set(ylabel="Giro (°)", title="Fase topológica y tamaño del apareamiento")
        abajo.set(ylabel="Giro (°)", xlabel="Nivel de Fermi bajo el tope (meV)",
                  title="Gap inducido")
        self.grafica.dibuja()
        if self.parejas:
            p = self.parejas[0]
            self.lectura.setText(f"Mejor pareja: tramos a {p['d1_meV']:.0f} y {p['d2_meV']:.0f} meV "
                                 f"con giro {p['giro']:.1f}°. Compruébala en la página 5.")
        else:
            self.lectura.setText("No hay dos niveles con fase opuesta y gap mayor que 0.15 Δ en este "
                                 "intervalo. Amplíalo o prueba otra cinta.")

    def clic(self, evento):
        """Un clic en el mapa lleva esa casilla a la página 3."""
        barra = self.grafica.lienzo.toolbar
        if evento.inaxes is None or self.datos is None or (barra is not None and barra.mode):
            return
        if evento.inaxes not in self.grafica.figura.axes[:2]:
            return                                  # la barra de color
        d = self.datos["d_meV"][np.argmin(np.abs(self.datos["d_meV"] - evento.xdata))]
        g = self.datos["giro"][np.argmin(np.abs(self.datos["giro"] - evento.ydata))]
        self.v.lee_campos()
        self.v.caso["punto"].update(d_meV=float(d), giro=float(g))
        self.v.escribe_campos()
        self.v.ve_a("3 · Punto")
        self.v.paginas["3 · Punto"].calcula()

    def usa_pareja(self, i):
        if 0 <= i < len(self.parejas):
            p = self.parejas[i]
            self.v.lee_campos()
            self.v.caso["punto"]["giro"] = p["giro"]
            self.v.caso["pared"].update(d1_meV=p["d1_meV"], d2_meV=p["d2_meV"])
            self.v.escribe_campos()
            self.v.ve_a("5 · Pared")


class PaginaPared(Pagina):
    titulo = "5 · Pared"

    def construye(self):
        self.campo("Tramo izquierdo (meV)", "pared", "d1_meV", numero(1, 2000, 1, 5))
        self.campo("Tramo derecho (meV)", "pared", "d2_meV", numero(1, 2000, 1, 5))
        self.campo("Longitud (celdas)", "pared", "celdas", numero(40, 1200, 0, 50))
        self.campo("Transición (nm)", "pared", "rampa_nm", numero(0, 200, 1, 1))
        self.campo("Desorden (meV)", "pared", "desorden_meV", numero(0, 1000, 1, 5))
        self.campo("Semilla", "pared", "semilla", numero(0, 9999, 0))
        self.boton("Simular la pared", self.calcula, True)
        nota = QLabel("El giro, el imán y el Rashba son los de la página 3.")
        nota.setWordWrap(True)
        self.columna.addWidget(nota)
        self.grafica = Grafica()
        self.derecha.addWidget(self.grafica, 1)

    def calcula(self):
        """La banda (lenta) se guarda y solo se repite si cambia algo de lo que depende."""
        self.v.lee_campos()
        caso = copy.deepcopy(self.v.caso)

        def con_banda(banda):
            self.v.corre("Pared", tasks.pared, banda, caso, al_final=self.muestra)

        def con_w(w):
            c = caso
            clave = json.dumps([c["cinta"], c["superconductor"], c["salto"], c["punto"]["giro"],
                                max(200, c["pared"]["celdas"])])
            if self.v.banda is not None and self.v.banda[0] == clave:
                con_banda(self.v.banda[1])
                return

            def listo(b):
                self.v.banda = (clave, b)
                con_banda(b)
            self.v.corre("Superconductor en toda la zona", tasks.banda_pared, w, caso,
                         al_final=listo)
        self.v.con_cinta(con_w)

    def muestra(self, q):
        self.v.resultados["pared"] = tasks.resultado_pared(q)
        self.lectura.setText(q.lectura())
        fig = self.grafica.figura
        fig.clear()
        niveles, donde = fig.subplots(2, 1, height_ratios=[1, 1.3])
        n = q.modos()
        orden = np.arange(1, len(q.niveles) + 1)
        for lado in (1, -1):                 # cada nivel tiene su pareja a energía negativa
            niveles.scatter(lado * orden, lado * q.niveles, s=60, zorder=3,
                            color=[AZUL if i < n else "#c2c2c2" for i in range(len(orden))])
        niveles.axhspan(-1, 1, color=REJILLA, alpha=0.35, lw=0)
        niveles.axhline(0, color=GRIS, lw=1)
        niveles.scatter([], [], color=AZUL, label="candidatos a modo cero")
        niveles.scatter([], [], color="#c2c2c2", label="resto")
        niveles.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
        niveles.set(xlabel="Nivel", ylabel="Energía / Δ", title="Niveles más bajos",
                    xticks=np.r_[-orden[::-1], orden])
        niveles.set_ylim(-1.1 * max(q.niveles), 1.1 * max(q.niveles))
        # Dónde vive cada candidato (o el nivel más bajo), promediado en 7 celdas: sin eso, la
        # oscilación rápida del momento de Fermi tapa la forma.
        ventana = np.ones(7) / 7
        dibuja = range(n) if n else range(1)
        for i, (color, estilo) in zip(dibuja, ((AZUL, "-"), (NARANJA, "--"), (AGUA, "-."),
                                               (GRIS, ":")), strict=False):
            donde.plot(q.x, np.convolve(q.densidad[i], ventana, "same"), color=color, ls=estilo, lw=2,
                       label=f"nivel {i + 1} ({q.niveles[i]:.3f} Δ)")
        donde.axvline(0, color=GRIS, lw=1, ls=":")
        donde.annotate("frontera", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                       textcoords="offset points", fontsize=8, color=GRIS)
        donde.set(xlabel="Posición (nm)", ylabel="Probabilidad por celda (media)", ylim=(0, None),
                  title="Dónde están")
        donde.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
        for e in (niveles, donde):
            e.spines[["top", "right"]].set_visible(False)
        self.grafica.dibuja()


class PaginaInforme(Pagina):
    titulo = "6 · Informe"

    def construye(self):
        self.boton("Guardar caso y resultados (JSON)…", self.v.guardar, True)
        self.boton("Guardar el mapa (CSV)…", self.v.guardar_mapa)
        self.texto = QPlainTextEdit()
        self.texto.setReadOnly(True)
        self.derecha.addWidget(self.texto, 1)
        self.lectura.setText("Las gráficas se guardan con el icono de disco de cada una.")

    def actualiza(self):
        """Junta las lecturas de la sesión y los datos de entrada."""
        r, partes = self.v.resultados, []
        for titulo, texto in (("CINTA", r.get("cinta")), ("PUNTO", r.get("punto", {}).get("lectura")),
                              ("PARED", r.get("pared", {}).get("lectura"))):
            partes.append(f"{titulo}\n{texto or 'sin calcular'}")
        if "parejas" in r:
            lineas = [f"  giro {p['giro']:.1f}°: {p['d1_meV']:.0f} y {p['d2_meV']:.0f} meV, gaps "
                      f"{p['gap1']:.2f} y {p['gap2']:.2f} Δ" for p in r["parejas"][:5]]
            partes.append("PAREJAS DE TRAMOS\n" + ("\n".join(lineas) or "  ninguna"))
        partes.append("DATOS DE ENTRADA\n" + json.dumps(self.v.caso, indent=1, ensure_ascii=False))
        self.texto.setPlainText("\n\n".join(partes))


# --------------------------------------------------------------------------
# La ventana
# --------------------------------------------------------------------------

class Ventana(QMainWindow):
    """Guarda el caso, los resultados y el proceso de cálculo; las páginas los comparten."""

    def __init__(self, caso: dict | None = None):
        super().__init__()
        self.setWindowTitle("tbkit · Majoranas en cintas de carbono")
        self.resize(1280, 860)
        self.caso = tasks.completa(caso)
        self.resultados = {}
        self.w = None                      # (clave, Cinta): la última cinta resuelta
        self.banda = None                  # (clave, BandaEfectiva)
        self.runner = Runner(self)
        self.pestanas = QTabWidget()
        self.paginas = {}
        for clase in (Inicio, PaginaCinta, PaginaSuper, PaginaPunto, PaginaMapa, PaginaPared,
                      PaginaInforme):
            p = clase(self)
            self.paginas[p.titulo] = p
            self.pestanas.addTab(p, p.titulo)
        self.pestanas.currentChanged.connect(self._cambia)
        self.setCentralWidget(self.pestanas)
        # Barra de estado: qué se calcula, cuánto lleva y cómo pararlo.
        self.progreso = QProgressBar()
        self.progreso.setMaximumWidth(260)
        self.progreso.hide()
        self.parar = QPushButton("Cancelar")
        self.parar.hide()
        self.parar.clicked.connect(self.runner.cancel)
        self.statusBar().addPermanentWidget(self.progreso)
        self.statusBar().addPermanentWidget(self.parar)
        self.runner.busy.connect(self._ocupado)
        self.runner.message.connect(self.statusBar().showMessage)
        self.runner.progress.connect(self._avance)
        self._menu()
        self.escribe_campos()

    def _menu(self):
        archivo = self.menuBar().addMenu("Archivo")
        archivo.addAction("Abrir caso…", self.abrir)
        archivo.addAction("Guardar caso y resultados…", self.guardar)
        archivo.addAction("Salir", self.close)
        ejemplos = self.menuBar().addMenu("Ejemplos")
        for nombre in ayuda.EJEMPLOS:
            ejemplos.addAction(nombre, lambda n=nombre: self.carga_ejemplo(n))
        menu = self.menuBar().addMenu("Ayuda")
        ver = menu.addAction("Mostrar la guía de cada página")
        ver.setCheckable(True)
        ver.setChecked(True)
        ver.toggled.connect(lambda si: [p.guia.setVisible(si) for p in self.paginas.values()])
        menu.addAction("Recorrido y palabras clave", lambda: self.ve_a("Inicio"))

    # -- caso y campos ----------------------------------------------------
    def lee_campos(self):
        for p in self.paginas.values():
            p.lee(self.caso)

    def escribe_campos(self):
        for p in self.paginas.values():
            p.escribe(self.caso)

    def pone_caso(self, caso):
        """Un caso nuevo borra los resultados del anterior: no se deben mezclar."""
        self.caso = tasks.completa(caso)
        self.resultados = {}
        self.escribe_campos()
        for p in self.paginas.values():
            if hasattr(p, "grafica"):
                p.grafica.figura.clear()
                p.grafica.dibuja()
            if p.titulo not in ("Inicio", "6 · Informe"):
                p.lectura.setText("Todavía no hay resultados en esta página.")
        self.paginas["3 · Punto"].tabla.setRowCount(0)
        self.paginas["4 · Mapa"].lista.clear()

    def carga_ejemplo(self, nombre):
        self.pone_caso(ayuda.EJEMPLOS[nombre][1])
        self.ve_a("1 · Cinta")
        self.paginas["1 · Cinta"].calcula()

    def ve_a(self, titulo):
        self.pestanas.setCurrentIndex(list(self.paginas).index(titulo))

    def _cambia(self, _):
        if self.pestanas.currentWidget() is self.paginas["6 · Informe"]:
            self.lee_campos()
            self.paginas["6 · Informe"].actualiza()

    # -- cálculos ---------------------------------------------------------
    def corre(self, nombre, funcion, *args, al_final):
        self.runner.start(nombre, funcion, *args, on_done=al_final, on_error=self.error)

    def con_cinta(self, sigue):
        """Llama a ``sigue(cinta)``; la resuelve antes si algún dato suyo ha cambiado."""
        clave = json.dumps(self.caso["cinta"], sort_keys=True)
        if self.w is not None and self.w[0] == clave and "cinta" in self.resultados:
            self.paginas["1 · Cinta"].muestra(self.w[1])
            sigue(self.w[1])
            return

        def lista(w):
            self.w = (clave, w)
            self.resultados = {"cinta": w.resumen()}
            self.paginas["1 · Cinta"].muestra(w)
            sigue(w)
        self.corre("Magnetismo de la cinta", tasks.cinta, copy.deepcopy(self.caso), al_final=lista)

    def _ocupado(self, si):
        self.progreso.setRange(0, 0)
        self.progreso.setVisible(si)
        self.parar.setVisible(si)

    def _avance(self, dato):
        if dato.get("total"):
            self.progreso.setRange(0, dato["total"])
            self.progreso.setValue(dato["done"])
        self.statusBar().showMessage(dato["line"])

    def error(self, texto, _traza=""):
        QMessageBox.warning(self, "No se pudo calcular", texto)

    # -- archivos ---------------------------------------------------------
    def abrir(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir caso", "", "Caso (*.json)")
        if ruta:
            try:
                self.pone_caso(tasks.abre(ruta))
                self.ve_a("1 · Cinta")
            except (OSError, ValueError, KeyError, AttributeError) as error:
                self.error(f"No es un caso válido: {error}")

    def guardar(self):
        self.lee_campos()
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar", "caso_majorana.json",
                                              "Caso (*.json)")
        if ruta:
            tasks.guarda(ruta, self.caso, self.resultados)
            self.statusBar().showMessage(f"Guardado en {ruta}")

    def guardar_mapa(self):
        if "mapa" not in self.resultados:
            self.error("Calcula antes el mapa en la página 4.")
            return
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar mapa", "mapa.csv", "CSV (*.csv)")
        if ruta:
            tasks.mapa_csv(ruta, self.resultados["mapa"])
            self.statusBar().showMessage(f"Guardado en {ruta}")

    def closeEvent(self, evento):
        self.runner.shutdown()
        super().closeEvent(evento)


def abre_ventana(caso: dict | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    ventana = Ventana(caso)
    ventana.show()
    return app.exec()
