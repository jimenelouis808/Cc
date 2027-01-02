"""Reúne los datos de la guía interactiva de Raman y XPS (guia_raman_xps/index.html).

Lee solo archivos que ya están en git (validación de la hélice de 480 y referencias GPAW de
moléculas) y los pega dentro de index.html (bloque <script id="datos">), para que la página
funcione sola, sin servidor. No calcula nada nuevo. Necesita numpy y ase.

    cd packages/tbkit && python docs/guia_raman_xps/extraer_datos.py
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import numpy as np

# --- Rutas de entrada y salida -----------------------------------------------------------
TB = Path(__file__).resolve().parents[2]
VAL = TB / "validation"
REF = TB / "tbkit" / "parameters" / "references"
PAGE = Path(__file__).with_name("index.html")
TAG = '<script id="datos" type="application/json">'


# --- Lector mínimo de extxyz (una sola imagen, columnas species y pos) --------------------
def read_extxyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    head = lines[1]
    lat = head.split('Lattice="')[1].split('"')[0].split()
    cell = np.array(lat, float).reshape(3, 3)
    sym, pos = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        sym.append(p[0])
        pos.append([float(x) for x in p[1:4]])
    return sym, np.array(pos), cell


# --- Enlaces con imagen mínima a lo largo de z (la hélice es periódica solo en z) --------
def bonds_of(pos, c, cut=1.75):
    out = []
    for i in range(len(pos)):
        d = pos[i + 1:] - pos[i]
        d[:, 2] -= c * np.round(d[:, 2] / c)
        r = np.linalg.norm(d, axis=1)
        for j in np.nonzero(r < cut)[0]:
            out.append((i, i + 1 + int(j), bool(abs(pos[i + 1 + j, 2] - pos[i, 2]) > c / 2)))
    return out


# --- Anillos de 5, 6 y 7 miembros por búsqueda de ciclos simples cortos -------------------
def rings_of(n, bonds, pos, c, sizes=(5, 6, 7)):
    nb = {i: [] for i in range(n)}
    for i, j, _ in bonds:
        nb[i].append(j)
        nb[j].append(i)
    found = set()

    def dfs(path):
        if len(path) > max(sizes):
            return
        for k in nb[path[-1]]:
            if k == path[0] and len(path) in sizes:
                # El ciclo debe cerrarse en el espacio (suma de saltos nula), no por la periodicidad.
                hop = 0.0
                for a, b in zip(path, path[1:] + path[:1]):
                    dz = pos[b, 2] - pos[a, 2]
                    hop += dz - c * np.round(dz / c)
                if abs(hop) < 1e-6 or abs(hop) < c / 2:
                    found.add(tuple(sorted(path)))
            elif k not in path and k > path[0]:
                dfs(path + [k])

    for s in range(n):
        dfs([s])
    # Quita ciclos que son la suma de dos más pequeños: se queda con los que no contienen
    # una cuerda (un enlace entre dos de sus átomos no consecutivos).
    bset = {(min(i, j), max(i, j)) for i, j, _ in bonds}
    keep = []
    for r in found:
        chords = sum(1 for a in r for b in r if a < b and (a, b) in bset)
        if chords == len(r):
            keep.append(r)
    return keep


# --- Hélice pristine: posiciones, enlaces, anillos y C 1s de tbkit por órbita ------------
def helix():
    sym, pos, cell = read_extxyz(VAL / "helix480/estructuras/pristine_relaxed.extxyz")
    c = cell[2, 2]
    bonds = bonds_of(pos, c)
    rings = rings_of(len(pos), bonds, pos, c)
    kind = [6] * len(pos)
    for r in rings:
        if len(r) != 6:
            for a in r:
                kind[a] = len(r)
    # Órbitas del tornillo C10: se aplica el giro de 36° más la traslación c/10 y se busca a
    # qué átomo cae cada uno; se prueban los dos sentidos y se queda el que cierra.
    ctr = pos[:, :2].mean(axis=0)
    best = None
    for hand in (1, -1):
        t = hand * 2 * np.pi / 10
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        img = pos.copy()
        img[:, :2] = (pos[:, :2] - ctr) @ rot.T + ctr
        img[:, 2] = np.mod(pos[:, 2] + c / 10, c)
        d = img[:, None, :] - pos[None, :, :]
        d[..., 2] -= c * np.round(d[..., 2] / c)
        dist = np.linalg.norm(d, axis=2)
        perm, err = dist.argmin(axis=1), dist.min(axis=1).max()
        if best is None or err < best[1]:
            best = (perm, err)
    perm = best[0]
    orbit = [-1] * len(pos)
    for s0 in range(len(pos)):
        if orbit[s0] < 0:
            k = s0
            while orbit[k] < 0:
                orbit[k] = s0
                k = int(perm[k])
    xps = json.loads((VAL / "helix480/xps/xps.json").read_text())["structures"]["pristine"]
    by_orbit = {orbit[s["index"]]: s["shift_eV"] for s in xps}
    shift = [round(by_orbit[o], 3) for o in orbit]
    return {
        "c": c,
        "center": [round(v, 3) for v in ctr],
        "pos": [[round(v, 2) for v in p] for p in pos],
        "bonds": [[i, j] for i, j, wrap in bonds if not wrap],
        "wrap": [[i, j] for i, j, wrap in bonds if wrap],
        "kind": kind,
        "c1s": shift,
        "orbits": len(set(orbit)), "screw_error_A": float(best[1]),
        "rings": {k: sum(1 for r in rings if len(r) == k) for k in (5, 6, 7)},
    }


# --- Raman resonante de la pristine (335 modos, tres láseres) -----------------------------
def raman():
    d = json.loads((VAL / "helix480/pristine/raman_full.json").read_text())
    a = np.array(d["activities"])
    a = a / a.max(axis=1, keepdims=True)
    keep = np.nonzero(a.max(axis=0) > 2e-3)[0]
    return {"lasers": d["lasers_eV"],
            "freq": [round(d["frequencies_cm1"][k], 1) for k in keep],
            "act": [[round(float(a[j, k]), 4) for k in keep] for j in range(3)]}


# --- XPS de moléculas: GPAW ΔSCF frente a tbkit (hueco), con la geometría de la receta ----
def molecules():
    # La receta xps_validation define la geometría y el orden de átomos de cada sistema.
    import sys
    sys.path.insert(0, str(TB))
    from tbkit.recipes.xps_validation import geometry

    rows = json.loads((VAL / "xps_tb_vs_gpaw.json").read_text())["rows"]
    mols = {}
    for r in rows:
        name = r["system"]
        if name.startswith("se:"):
            continue
        hole = r.get("xu_chno/hole") or r.get("xu_chn/hole")
        if name not in mols:
            atoms = geometry(name)
            p = atoms.positions - atoms.positions.mean(axis=0)
            # Proyección en el plano de mayor extensión (componentes principales).
            _, _, vt = np.linalg.svd(p, full_matrices=False)
            q = p @ vt.T
            mols[name] = {"sym": atoms.get_chemical_symbols(),
                          "xyz": [[round(float(v), 2) for v in a] for a in q], "sites": []}
        mols[name]["sites"].append({
            "i": r["site"], "el": r["element"], "gpaw": round(r["gpaw"], 3),
            "tb": round(hole["total"], 3), "ini": round(hole["initial"], 3),
            "rel": round(hole["relaxation"], 3)})
    return mols


# --- Modos de la hélice dopada que GPAW recalcula por campo finito (L5) -------------------
def l5_modes():
    out = {}
    for d in sorted((VAL / "legion/helix480_raman").iterdir()):
        f = d / "modes.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        out[d.name] = [{"mode": e["mode"], "freq": round(e["frequency_cm1"], 1),
                        "kind": e["kind"], "step": round(e["step_Q"], 4),
                        "act": [round(v, 3) for v in e["tb_activity_relative"]],
                        "static": {k: round(v, 3) for k, v in e["tb_static_dalpha_dQ"].items()}}
                       for e in m["modes"]]
    return out


# --- L5: ∂α/∂Q estático de GPAW frente a cada versión de tbkit, modo a modo ----------------
# Versiones de tbkit en el orden en que se probaron (helix480/l5_campo, l5_hilo, l5_hilo/kt):
# partículas independientes y SCC en caja 3D, bordes abiertos (kT 0.05) y bordes abiertos
# con kT 0.01, el ajuste congelado de CRITERIOS_F3.md. GPAW sale de compare.json.
def l5_results():
    h = VAL / "helix480"
    rows = json.loads((VAL / "legion/helix480_raman/compare.json").read_text())["rows"]
    gpaw = {(r["dopant"], r["mode"]): r["gpaw_dalpha_dQ"] for r in rows}

    def comp(f, key):
        if not f.exists():
            return None
        d = json.loads(f.read_text()).get(key)
        return {k: round(v, 3) for k, v in d.items()} if d else None

    # Modos cuya A de GPAW no está bien definida: se muestran, pero no entran en los criterios.
    # Vacío desde el 1-ene: el 1378 estuvo aquí por la «no linealidad» de F3-1, que la comprobación de
    # Maxwell atribuyó a un error del guion en +2s (CRITERIOS_F3.md); su veredicto vuelve a ser el de ±s.
    no_concluyente = set()
    p4 = VAL / "legion/helix480_raman/prediccion_ronda4.json"
    r4 = json.loads(p4.read_text())["modos"] if p4.exists() else {}
    out = []
    for dop, modes in l5_modes().items():
        for m in modes:
            # El piridínico salió de L5 (geometría colapsada). La Ronda 4 lo iba a recuperar, pero se
            # retiró el 28-dic sin calcular (CRITERIOS_F3.md): entra solo si GPAW llega a darlo.
            if dop.startswith("piridinico") and (f"{dop}/mode_{m['mode']:04d}" not in r4
                                                 or (dop, m["mode"]) not in gpaw):
                continue
            stem = f"{dop}_{m['mode']:04d}"
            g = gpaw.get((dop, m["mode"]))
            # Prueba: predicción fijada antes de GPAW (1378 y los controles de la Ronda 3).
            test = m["mode"] == 1378 or "control" in m["kind"] or dop.startswith("piridinico")
            ronda = 4 if dop.startswith("piridinico") else 3 if "control" in m["kind"] else 2 if test else 0
            # Avance de GPAW en un modo sin resultado: cuántos de sus seis SCF ya convergieron.
            mf = VAL / "legion/helix480_raman" / dop / f"mode_{m['mode']:04d}.json"
            scf = len(json.loads(mf.read_text())) if mf.exists() else 0
            out.append({"dop": dop, "mode": m["mode"], "freq": m["freq"], "kind": m["kind"], "scf": scf,
                        "set": "prueba" if test else "desarrollo", "ronda": ronda,
                        "nc": (dop, m["mode"]) in no_concluyente,
                        "gpaw": {k: round(v, 3) for k, v in g.items()} if g else None,
                        "tb": {"ip": comp(h / "l5_campo" / f"{stem}.json", "dalpha_dQ_ip"),
                               "caja": comp(h / "l5_campo" / f"{stem}.json", "dalpha_dQ_scc"),
                               "abiertos": comp(h / "l5_hilo" / f"{stem}.json", "dalpha_dQ_completo"),
                               "kt01": comp(h / "l5_hilo/kt" / f"{stem}_kt0.01.json", "dalpha_dQ")}})
            # La amina 1388 con kT 0.01 se calculó aparte, en la prueba que encontró el fallo.
            if out[-1]["tb"]["kt01"] is None and stem == "amina_a031_h037_1388":
                out[-1]["tb"]["kt01"] = comp(h / "l5_hilo/pruebas_amina_1388/amina_kt01.json",
                                             "amina_kt01_dalpha_dQ")
    return out


# --- F3-1: barra de error de GPAW (variantes de paso y de campo) y cuántos SCF lleva cada una ---
def f3_progress():
    base = VAL / "legion/helix480_raman"
    res = json.loads((base / "f3_compare.json").read_text()) if (base / "f3_compare.json").exists() else {}
    out = []
    for f in sorted(base.glob("*/mode_*_*.json")):
        d = json.loads(f.read_text())
        if "variante" in d:
            v = d["variante"]
            tipo = v.get("tipo") if isinstance(v, dict) else v
            r = res.get(f"{f.parent.name}/{f.stem}", {})
            # La variante de campo se calcula solo en +s (3 SCF); la de paso, en ±2s (6 SCF).
            out.append({"name": f"{f.parent.name}/{f.stem}", "variante": tipo,
                        "scf": sum(1 for k in d if k[:2] in ("p_", "m_")),
                        "total": 3 if tipo == "campo" else 6,
                        "dadq": {k: round(x, 2) for k, x in r["dalpha_dQ"].items()} if "dalpha_dQ" in r else None,
                        "base": {k: round(x, 2) for k, x in r["dalpha_dQ_base"].items()} if "dalpha_dQ_base" in r else None,
                        # Variante de campo: α en +s con los dos campos (aún sin escalar a ∂α/∂Q).
                        "dalpha_p": {k: round(r["alpha_p"][k] - r["alpha_p_base"][k], 3) for k in r["alpha_p"]}
                        if "alpha_p" in r and "alpha_p_base" in r else None,
                        "alpha_base": {k: round(x, 1) for k, x in r["alpha_p_base"].items()} if "alpha_p_base" in r else None})
    return out

# --- 1378 con espín (CRITERIOS_ESPIN.md): momento, energía frente a la extrapolada sin espín, ---
# --- nivel 958 de cada espín respecto de E_F y cuántos SCF lleva ------------------------------
def spin_1378():
    d = VAL / "legion/helix480_raman/pentagono_q029_034_030"
    f, e = d / "mode_1378_espin.json", d / "energia_1378_spinpaired.json"
    if not f.exists() or not e.exists():
        return None
    s, ref = json.loads(f.read_text()), json.loads(e.read_text())
    out = {"scf": sum(1 for k in s if k[:2] in ("p_", "m_")), "total": 6, "geom": {}}
    for g in ("p_0", "m_0"):
        if g not in s or g not in ref:
            continue
        x = s[g]
        somo = {sp: round(next(eps for n, eps, _ in x[sp] if n == 958) - x["E_F"], 3) for sp in ("arriba", "abajo")}
        out["geom"][g] = {"M": round(x["momento_total"], 3),
                          "dE_meV": round((x["energia_eV"] - ref[g]["extrapolated"]) * 1000, 1),
                          "dF_meV": round((x["energia_libre_eV"] - ref[g]["free"]) * 1000, 1),
                          "somo": somo}
    # Con los seis SCF de ±s, dα/dQ con espín con la misma fórmula que compare.py (campo 0.005 V/Å).
    # Es un cálculo de la guía: el repositorio aún no lo ha publicado ni ha hecho la prueba de ±s/2.
    geoms = [f"{g}_{t}" for g in ("p", "m") for t in ("0", "x", "y")]
    if all(k in s for k in geoms):
        K, F = 14.3996, 0.005
        modes = json.loads((d / "modes.json").read_text())["modes"]
        step = next(m["step_Q"] for m in modes if m["mode"] == 1378)

        def alfa(g):
            mx = [(s[f"{g}_x"]["dipolo"][i] - s[f"{g}_0"]["dipolo"][i]) / F * K for i in (0, 1)]
            my = [(s[f"{g}_y"]["dipolo"][i] - s[f"{g}_0"]["dipolo"][i]) / F * K for i in (0, 1)]
            return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}

        ap, am = alfa("p"), alfa("m")
        out["alpha_p"] = {c: round(v, 2) for c, v in ap.items()}
        out["dadq"] = {c: round((ap[c] - am[c]) / (2 * step), 3) for c in ap}
    return out

# --- Polarizabilidades GPAW (campo finito, FD) de algunas moléculas -----------------------
def alphas():
    out = {}
    for f in ("gpaw_chn_alpha.json", "gpaw_chno_alpha.json"):
        p = REF / f
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["polarizabilities"]:
            if e["label"].endswith("/eq"):
                out[e["label"][:-3]] = [[round(v, 3) for v in row] for row in e["alpha"]]
    return out


# --- Modos de moléculas (GPAW) con Raman e IR de tbkit: de modos_moleculas.py -----------
def vibrations():
    d = json.loads(Path(__file__).with_name("modos_moleculas.json").read_text())
    out = {}
    for name, m in d["molecules"].items():
        # Los modos imaginarios de GPAW (geometría fuera del mínimo) no se muestran.
        keep = [e for e in m["modes"] if e["f"] > 0]
        out[name] = {"sym": m["sym"], "pos": m["pos"], "inversion": m["inversion"],
                     "modes": keep, "imaginary": len(m["modes"]) - len(keep)}
    return {"model": d["model"], "molecules": out}


# --- Energías totales de GPAW (L4): estado base y cada hueco, tal como llegaron -----------
def dscf_energies():
    base = VAL / "legion/helix480_xps"
    out = []
    for d in sorted(p for p in base.iterdir() if (p / "ground.json").exists()):
        e0 = json.loads((d / "ground.json").read_text())["energy_eV"]
        for f in sorted(d.glob("site_*.json")):
            s = json.loads(f.read_text())
            out.append({"structure": d.name, "index": s["index"], "element": s["element"],
                        "ground": round(e0, 4), "hole": round(s["energy_eV"], 4)})
    return out


# --- Escritura -------------------------------------------------------------------------
if __name__ == "__main__":
    data = {"helix": helix(), "raman": raman(), "mol": molecules(), "alpha": alphas(), "l5": l5_modes(), "vib": vibrations(),
            "dscf": dscf_energies(), "l5r": l5_results(), "f3": f3_progress(), "espin": spin_1378(),
            "helix_xps": json.loads((VAL / "legion/helix480_xps/compare.json").read_text())}
    # Pega los datos dentro de la página, sustituyendo los anteriores.
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = PAGE.read_text()
    a = html.index(TAG) + len(TAG)
    b = html.index("</script>", a)
    PAGE.write_text(html[:a] + text + html[b:])
    h = data["helix"]
    print(PAGE, len(text), "bytes de datos; órbitas", h["orbits"], "anillos", h["rings"],
          "enlaces", len(h["bonds"]) + len(h["wrap"]), "líneas Raman", len(data["raman"]["freq"]),
          "moléculas", len(data["mol"]), "α", len(data["alpha"]))
