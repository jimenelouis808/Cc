"""Calibración del XPS de tbkit (xu_chn, método del hueco) contra GPAW ΔSCF, SOLO COMO REFERENCIA.

No sustituye nada: los resultados sin calibrar (xps/, figuras/xps_tbkit*, xps_gpaw*) quedan como
están. Esto escribe en xps_calibrado/ y en figuras/xps_calibrado*.

Qué se ajusta. tbkit separa cada desplazamiento en una parte de estado inicial (Δ inicial) y una
de relajación (Δ relajación). La calibración es
    Δ_cal = a · Δ inicial + b · Δ relajación
con a y b por elemento (C y N), por mínimos cuadrados frente a GPAW ΔSCF.

Con qué datos. Solo moléculas C/H/N de validation/xps_tb_vs_gpaw.json (las de O se excluyen:
xu_chn no tiene O). Esas moléculas no tienen valores de xu_chn para N 1s, así que se calculan
aquí con la misma receta (tbkit.recipes.xps_validation: geometrías y kT).

Cómo se prueba. Con la hélice de 480, que NO entra en el ajuste: los 4 N 1s y 4 C 1s de L4
(GPAW ΔSCF), con sus referencias (g024 N24; pristine C2). Se compara r y RMS sin calibrar y
calibrado. La regla de tbkit para adoptar una calibración (r ≥ 0.95 y mejora fuera del ajuste)
se informa, pero aquí no se adopta nada: queda como referencia.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/xps_calibracion.py
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import numpy as np

# --- Entradas y salida -------------------------------------------------------------------
H = Path("validation/helix480")
MOLEC = Path("validation/xps_tb_vs_gpaw.json")
L4 = Path("validation/legion/helix480_xps/compare.json")
XPS_TB = H / "xps/xps.json"                       # tbkit, geometrías de tbkit
XPS_PIR = H / "fragmento_piridinico/xps_pbe.json"  # tbkit, piridínico corregido
SALIDA = H / "xps_calibrado"
CHN = {"CH4", "C2H6", "C2H4", "C2H2", "C6H6", "HCN", "CH3CN", "NH3", "C5H5N", "C4H4NH",
       "coronene", "coronene_N_graphitic", "coronene_N_pyridinic"}
REF_MOL = {"C": ("CH4", 0), "N": ("NH3", 0)}


# --- Moléculas: Δ inicial, Δ relajación (tbkit) y Δ GPAW de cada sitio, por elemento --------
def moleculas():
    rows = [r for r in json.loads(MOLEC.read_text())["rows"]
            if r["system"] in CHN and r["element"] in "CN"]
    cache = SALIDA / "moleculas_xu_chn.json"
    calc = json.loads(cache.read_text()) if cache.exists() else {}
    # N 1s de xu_chn: no están en el archivo de validación; se calculan (y se guardan).
    falta = [r for r in rows if "xu_chn/hole" not in r and f"{r['system']}/{r['site']}" not in calc]
    if falta:
        from tbkit.params import load_parameters
        from tbkit.recipes import xps_validation as xv
        model = load_parameters("xu_chn")
        for r in falta:
            calc[f"{r['system']}/{r['site']}"] = xv._tb_values(xv.geometry(r["system"]), model,
                                                               r["site"], "hole")
            cache.write_text(json.dumps(calc, indent=1))
            print("calculado", r["system"], r["site"], flush=True)
    out = {"C": [], "N": []}
    for r in rows:
        tb = r.get("xu_chn/hole") or calc[f"{r['system']}/{r['site']}"]
        out[r["element"]].append((r["system"], r["site"], tb["initial"], tb["relaxation"],
                                  r["gpaw"]))
    # Referencias: todo relativo a CH4 (C) y NH3 (N), también lo calculado aquí.
    for el, filas in out.items():
        ref = next(f for f in filas if (f[0], f[1]) == REF_MOL[el])
        out[el] = [(s, i, a - ref[2], b - ref[3], g - ref[4]) for s, i, a, b, g in filas]
    return out


# --- Hélice: los sitios de L4 con sus partes de tbkit, relativos a la referencia de L4 ------
def helice():
    tb = json.loads(XPS_TB.read_text())["structures"]
    pir = json.loads(XPS_PIR.read_text())["sitios"]
    partes = {}
    for nombre, sitios in tb.items():
        for s in sitios:
            partes[(nombre, s["index"])] = (s["initial_eV"], s["relaxation_eV"])
    for idx, s in pir.items():                     # piridínico: geometría corregida
        partes[("p037_038", int(idx))] = (s["initial_eV"], s["relaxation_eV"])
    sitios = [x for x in json.loads(L4.read_text())["sites"] if "gpaw_shift_eV" in x]
    ref = {"N": ("g024", 24), "C": ("pristine", 2)}
    out = {"C": [], "N": []}
    for x in sitios:
        r0 = partes[ref[x["element"]]]
        p = partes[(x["structure"], x["index"])]
        out[x["element"]].append((x["structure"], x["index"], p[0] - r0[0], p[1] - r0[1],
                                  x["gpaw_shift_eV"]))
    return out, partes


# --- Métricas: r y RMS de una predicción frente a GPAW (sin contar la referencia) ----------
def metricas(pred, gpaw):
    pred, gpaw = np.asarray(pred), np.asarray(gpaw)
    return {"r": float(np.corrcoef(pred, gpaw)[0, 1]),
            "rms_eV": float(np.sqrt(np.mean((pred - gpaw) ** 2)))}


# --- Programa: ajuste en moléculas, prueba en la hélice, predicción de todos los sitios -----
if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    mol = moleculas()
    hel, partes = helice()
    res = {"que": "calibración de referencia del XPS de tbkit (xu_chn, hueco): Δ = a·Δinicial + "
                  "b·Δrelajación, ajustada en moléculas C/H/N y probada en la hélice (L4). "
                  "No sustituye los valores sin calibrar.", "elementos": {}}
    for el in ("C", "N"):
        m = [f for f in mol[el] if (f[0], f[1]) != REF_MOL[el]]
        A = np.array([[f[2], f[3]] for f in m])
        y = np.array([f[4] for f in m])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        h = [f for f in hel[el] if abs(f[2]) + abs(f[3]) > 1e-12]       # sin la referencia
        crudo = [f[2] + f[3] for f in h]
        cal = [a * f[2] + b * f[3] for f in h]
        g = [f[4] for f in h]
        res["elementos"][el] = {
            "a_inicial": float(a), "b_relajacion": float(b),
            "moleculas": {"n": len(m), "sin_calibrar": metricas(A.sum(axis=1), y),
                          "calibrado": metricas(A @ [a, b], y)},
            "helice_fuera_del_ajuste": {"n": len(h), "sin_calibrar": metricas(crudo, g),
                                        "calibrado": metricas(cal, g)},
            "sitios_helice": [{"estructura": f[0], "indice": f[1], "gpaw": f[4],
                               "tbkit": f[2] + f[3], "tbkit_calibrado": a * f[2] + b * f[3]}
                              for f in h]}
    # Todos los sitios de tbkit con la calibración (los que GPAW no calculó también).
    ref = {"N": ("g024", 24), "C": ("pristine", 2)}
    tb = json.loads(XPS_TB.read_text())["structures"]
    todos = []
    for nombre, sitios in tb.items():
        for s in sitios:
            el = s["element"]
            c = res["elementos"][el]
            p = partes[(nombre, s["index"])]
            r0 = partes[ref[el]]
            todos.append({"estructura": nombre, "indice": s["index"], "elemento": el,
                          "multiplicidad": s.get("multiplicity", 1),
                          "tbkit": (p[0] - r0[0]) + (p[1] - r0[1]),
                          "tbkit_calibrado": c["a_inicial"] * (p[0] - r0[0])
                          + c["b_relajacion"] * (p[1] - r0[1])})
    res["todos_los_sitios"] = todos
    (SALIDA / "calibracion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for el, c in res["elementos"].items():
        print(el, "a", round(c["a_inicial"], 3), "b", round(c["b_relajacion"], 3),
              "moléculas", c["moleculas"], "hélice", c["helice_fuera_del_ajuste"])
