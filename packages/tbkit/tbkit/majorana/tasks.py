"""Cada cálculo como una función normal: los usan la ventana, la línea de órdenes y tus guiones.

Un *caso* es un diccionario con todo lo que hace falta para repetir el cálculo; se guarda y
se lee como JSON. ``CASO`` trae los valores de partida y ``completa`` rellena lo que falte.
"""

from __future__ import annotations

import copy
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from ..progress import Progress
from ..record import git_commit
from . import wall, wire
from .proximity import inducido
from .superconductor import Salto, Superconductor

CASO = {
    "cinta": {"tipo": "janus", "filas": 4, "celdas": 1, "dopado": "", "archivo": "",
              "t": 2.88, "U": 2.88, "campo": 0.0},
    "superconductor": {"clave": "NbSe2", "delta_meV": 0.5, "mu": None, "soc": None},
    "salto": {"t_meV": 20.0, "alcance": 0.45, "vpi": 0.0},
    "punto": {"d_meV": 100.0, "giro": 0.0},
    "mapa": {"d_min": 20.0, "d_max": 260.0, "d_n": 25, "giro_min": 0.0, "giro_max": 10.0,
             "giro_n": 6},
    "pared": {"d1_meV": 40.0, "d2_meV": 100.0, "celdas": 400, "rampa_nm": 5.0,
              "desorden_meV": 0.0, "semilla": 0},
}


def completa(caso: dict | None = None) -> dict:
    """El caso con los valores que falten; avisa de las claves que no existen."""
    out = copy.deepcopy(CASO)
    for bloque, valores in (caso or {}).items():
        if bloque not in out:
            raise ValueError(f"Bloque desconocido en el caso: {bloque!r}. "
                             f"Válidos: {', '.join(out)}.")
        for clave, valor in valores.items():
            if clave not in out[bloque]:
                raise ValueError(f"Clave desconocida: {bloque}.{clave}. "
                                 f"Válidas: {', '.join(out[bloque])}.")
            out[bloque][clave] = valor
    return out


# --------------------------------------------------------------------------
# Piezas: cinta, superconductor y salto a partir del caso
# --------------------------------------------------------------------------

def cinta(caso: dict) -> wire.Cinta:
    """Construye (o lee) la cinta del caso y resuelve su magnetismo."""
    c = caso["cinta"]
    if c["tipo"] == "zigzag":
        atoms = wire.zigzag(int(c["filas"]), int(c["celdas"]), c["dopado"])
        nombre = f"zigzag de {c['filas']} filas" + (f", {c['dopado']} cada {c['celdas']} celdas"
                                                    if c["dopado"] else "")
    elif c["tipo"] == "janus":
        atoms, nombre = wire.janus(int(c["filas"])), f"Janus ({c['filas']},2)"
    elif c["tipo"] == "archivo":
        if not c["archivo"]:
            raise ValueError("Elige el archivo de la estructura.")
        atoms, nombre = wire.de_archivo(c["archivo"]), Path(c["archivo"]).name
    else:
        raise ValueError(f"Tipo de cinta desconocido: {c['tipo']!r}.")
    return wire.resuelve(atoms, nombre, c["t"], c["U"], c["campo"])


def salto(caso: dict, **cambios) -> Salto:
    """El superconductor y su salto; ``cambios`` sustituye parámetros del salto."""
    s = caso["superconductor"]
    sc = Superconductor.cargar(s["clave"], s["delta_meV"], s["mu"], s["soc"])
    return Salto(sc, **{**caso["salto"], **cambios})


# --------------------------------------------------------------------------
# Cálculos
# --------------------------------------------------------------------------

def bandas(w: wire.Cinta, n: int = 201) -> dict:
    """Bandas de los dos espines, respecto al tope de valencia (eV)."""
    K = np.linspace(0, np.pi, n)
    tope = w.valencia()[0]
    return {"K": K, "arriba": w.bandas(K, 1) - tope, "abajo": w.bandas(K, -1) - tope}


def superficie_fermi(caso: dict, n: int = 161) -> dict:
    """La banda activa del superconductor en una rejilla (kx, ky), para cada espín."""
    s = caso["superconductor"]
    sc = Superconductor.cargar(s["clave"], s["delta_meV"], s["mu"], s["soc"])
    q = np.linspace(-1.75, 1.75, n)
    kx, ky = np.meshgrid(q, q, indexing="xy")
    e = {s: np.linalg.eigvalsh(sc.h(kx, ky, s))[..., sc.band] for s in (1, -1)}
    return {"q": q, "arriba": e[1], "abajo": e[-1], "nombre": sc.name, "a": sc.a,
            "notas": sc.notes, "referencia": sc.reference, "mu": sc.mu, "soc": sc.soc,
            "delta_meV": 1e3 * sc.delta}


def punto(w: wire.Cinta, caso: dict, d_meV: float | None = None, giro: float | None = None,
          **cambios) -> dict:
    """Apareamiento inducido, gap y longitud en un nivel de Fermi y un giro."""
    d = caso["punto"]["d_meV"] if d_meV is None else d_meV
    g = caso["punto"]["giro"] if giro is None else giro
    sa = salto(caso, **cambios)
    canales = [inducido(w, p, sa, g) for p in w.fermi(1e-3 * d)]
    out = {"d_meV": d, "giro": g, "canales": len(canales), "delta_meV": 1e3 * sa.sc.delta}
    if len(canales) == 1:
        r = canales[0]
        out.update(D0_meV=1e3 * r.D0, gap=r.gap / sa.sc.delta, xi_nm=r.xi, Z=r.Z, kx=r.kx,
                   signo=r.enrollamiento, velocidad=r.velocidad)
    out["lectura"] = lectura_punto(out)
    return out


def lectura_punto(r: dict) -> str:
    """El resultado de :func:`punto` en palabras."""
    if r["canales"] == 0:
        return ("Ninguna banda cruza este nivel de Fermi: la cinta es aislante aquí. Cambia el "
                "nivel.")
    if r["canales"] != 1:
        return (f"Hay {r['canales']} canales en el nivel de Fermi y este modelo necesita uno solo, "
                "de un espín. Prueba otro nivel, un campo transversal, dopado solo con N o una "
                "cinta Janus.")
    if r["gap"] < 1e-3:
        return ("Sin apareamiento apreciable: los dos espines del superconductor se cancelan (giro "
                "de 30°, espín-órbita nulo o un cambio de signo).")
    calidad = ("bueno" if r["gap"] > 0.3 else "modesto" if r["gap"] > 0.1 else "débil")
    return (f"Un canal de un solo espín. Apareamiento inducido {r['D0_meV']:+.2f} meV (signo "
            f"{r['signo']:+d}). Gap {calidad}: {r['gap']:.2f} Δ = {r['gap'] * r['delta_meV']:.2f} "
            f"meV. Longitud de los Majoranas: {r['xi_nm']:.0f} nm. Para separarlos hace falta un "
            f"tramo de varias veces esa longitud.")


def sensibilidad(w: wire.Cinta, caso: dict) -> list[dict]:
    """El mismo punto con otras formas del salto, que es lo que el modelo supone."""
    a, v = caso["salto"]["alcance"], caso["salto"]["vpi"]
    formas = [("la elegida", a, v), ("Vπ/Vσ = -0.5", a, -0.5), ("alcance × 2", 2 * a, v),
              ("alcance × 2 y Vπ/Vσ = -0.5", 2 * a, -0.5)]
    return [{"forma": nombre, **punto(w, caso, alcance=al, vpi=vp)} for nombre, al, vp in formas]


def mapa(w: wire.Cinta, caso: dict) -> dict:
    """D0 (con signo de enrollamiento), gap y longitud frente a nivel de Fermi y giro."""
    m, sa = caso["mapa"], salto(caso)
    ds = np.linspace(m["d_min"], m["d_max"], int(m["d_n"]))
    giros = np.linspace(m["giro_min"], m["giro_max"], int(m["giro_n"]))
    D0, gap, xi = (np.full((len(giros), len(ds)), np.nan) for _ in range(3))
    with Progress(D0.size, "mapa") as barra:
        for j, d in enumerate(ds):
            f = w.fermi(1e-3 * d)
            for i, g in enumerate(giros):
                if len(f) == 1:                    # los huecos del mapa: no hay un solo canal
                    r = inducido(w, f[0], sa, g)
                    D0[i, j] = 1e3 * abs(r.D0) * r.enrollamiento
                    gap[i, j], xi[i, j] = r.gap / sa.sc.delta, r.xi
                barra.step()
    return {"d_meV": ds, "giro": giros, "D0_meV": D0, "gap": gap, "xi_nm": xi}


def parejas(m: dict, gap_minimo: float = 0.15) -> list[dict]:
    """Dos niveles de Fermi con signo opuesto y buen gap a un mismo giro: los tramos de una
    pared. Ordenadas por el peor de sus dos gaps."""
    out = []
    for i, g in enumerate(m["giro"]):
        fila, gap = m["D0_meV"][i], m["gap"][i]
        mejores = {}
        for signo in (1, -1):
            sirve = np.where((np.sign(fila) == signo) & (gap > gap_minimo))[0]
            if len(sirve):
                mejores[signo] = sirve[np.argmax(gap[sirve])]
        if len(mejores) == 2:
            a, b = sorted(mejores.values())
            out.append({"giro": float(g), "d1_meV": float(m["d_meV"][a]),
                        "d2_meV": float(m["d_meV"][b]), "gap1": float(gap[a]),
                        "gap2": float(gap[b])})
    return sorted(out, key=lambda r: -min(r["gap1"], r["gap2"]))


def banda_pared(w: wire.Cinta, caso: dict) -> wall.BandaEfectiva:
    """La parte lenta de la pared: solo depende de la cinta, el metal, el salto y el giro."""
    return wall.banda_efectiva(w, salto(caso), caso["punto"]["giro"],
                               max(400, int(caso["pared"]["celdas"])))


def pared(banda: wall.BandaEfectiva, caso: dict) -> wall.Pared:
    """La cinta finita con sus dos tramos."""
    p = caso["pared"]
    return wall.pared(banda, 1e-3 * p["d1_meV"], 1e-3 * p["d2_meV"], int(p["celdas"]),
                      p["rampa_nm"], 1e-3 * p["desorden_meV"], int(p["semilla"]))


# --------------------------------------------------------------------------
# Guardar, leer y ejecutar un caso entero
# --------------------------------------------------------------------------

def _simple(x):
    """Convierte arreglos de numpy a listas para el JSON (NaN pasa a null)."""
    if isinstance(x, dict):
        return {k: _simple(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_simple(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x.item() if isinstance(x, np.generic) else x


def guarda(ruta, caso: dict, resultados: dict | None = None) -> Path:
    """Caso y resultados, con versión y fecha, en un JSON que se puede volver a abrir."""
    ruta = Path(ruta)
    datos = {"formato": "tbkit-majorana/1", "version": __version__, "commit": git_commit(),
             "fecha": datetime.now().isoformat(timespec="seconds"), "caso": caso,
             "resultados": _simple(resultados or {})}
    ruta.write_text(json.dumps(datos, indent=1, ensure_ascii=False), encoding="utf-8")
    return ruta


def abre(ruta) -> dict:
    """El caso de un JSON: un registro guardado o un caso escrito a mano."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return completa(datos["caso"] if "caso" in datos else datos)


def mapa_csv(ruta, m: dict) -> Path:
    """El mapa como tabla: una fila por (giro, nivel de Fermi)."""
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escribe = csv.writer(f)
        escribe.writerow(["giro_grados", "d_meV", "D0_meV_con_signo", "gap_sobre_Delta", "xi_nm"])
        for i, g in enumerate(m["giro"]):
            for j, d in enumerate(m["d_meV"]):
                escribe.writerow([f"{v:.6g}" for v in (g, d, m["D0_meV"][i, j], m["gap"][i, j],
                                                       m["xi_nm"][i, j])])
    return Path(ruta)


def resultado_pared(q: wall.Pared) -> dict:
    return {"niveles_sobre_Delta": q.niveles, "peso_en_la_frontera": q.peso_pared,
            "modos": q.modos(), "majoranas_en_la_frontera": q.en_pared, "lectura": q.lectura()}


def ejecuta(caso: dict, con_mapa: bool = True, con_pared: bool = True) -> dict:
    """Todos los pasos de un caso, sin ventana. Devuelve los resultados."""
    w = cinta(caso)
    print(w.resumen())
    out = {"cinta": w.resumen(), "punto": punto(w, caso)}
    print(out["punto"]["lectura"])
    if con_mapa:
        out["mapa"] = mapa(w, caso)
        out["parejas"] = parejas(out["mapa"])
    if con_pared:
        out["pared"] = resultado_pared(pared(banda_pared(w, caso), caso))
        print(out["pared"]["lectura"])
    return out
