# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""Raman resonante e IR de cada dopante de la hélice 480, a partir de su hessiana local.

Modos: los de la hessiana incrustada (dopados/hessiana/NOMBRE/hessiana.npy).

IR: cargas de Born por campo (helix_study.born, mismo método que la pristine) sobre la
hélice dopada entera: 4 soluciones SCC, sin incrustar nada.

Raman: el de la pristine cuesta ~6 min por modo y núcleo; los 670 modos de más de 900 cm⁻¹
de cada dopante serían ~70 h. Se calculan solo:
  - los modos locales: más de LOCAL de su peso en la región del dopante, y
  - los que se parecen (solapamiento² > SOLAPE en los átomos del anfitrión) a los modos de
    la pristine que suman FRACCION de su actividad Raman en algún láser (bandas D y G).
El resto, deslocalizado y débil en la pristine, se deja fuera; la comparación se hace con la
pristine restringida a esos mismos modos fuertes, para que las dos cubran lo mismo.

Uso, desde packages/tbkit:
    python out/helix480/dopados/espectros.py modos   NOMBRE        # selección (segundos)
    python out/helix480/dopados/espectros.py born    NOMBRE        # cargas de Born (minutos)
    python out/helix480/dopados/espectros.py raman   NOMBRE [r/n]  # tensores (reanudable)
    python out/helix480/dopados/espectros.py informe NOMBRE        # espectros, json y figura
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.modes import Vibrations, participation
from tbkit.recipes import helix_study as hs

# --- Ajustes ---------------------------------------------------------------------------------
H = Path("out/helix480")
DOP = H / "dopados"
LOCAL = 0.2          # fracción del peso del modo en la región del dopante para llamarlo local
FRACCION = 0.7       # fracción de la actividad Raman de la pristine que se quiere cubrir
SOLAPE = 0.2         # solapamiento² mínimo con uno de esos modos fuertes de la pristine
IR_MIN_CM1 = 50.0
sys.path.insert(0, str(DOP))
from hessiana_local import STRUCTURES  # noqa: E402  (geometrías y átomos quitados)


def carpeta(name):
    path = DOP / "espectros" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- Modos del dopado: hessiana incrustada, diagonalizada --------------------------------------
def vibraciones(name):
    atoms = read(STRUCTURES[name][0])
    hess = np.load(DOP / "hessiana" / name / "hessiana.npy")
    return Vibrations.from_hessian(atoms, hess, source=f"{hs.MODEL} {name} (incrustada)")


# --- Modos fuertes de la pristine: los que suman FRACCION de la actividad en algún láser ------
def fuertes_pristine():
    pv = hs.vibrations("pristine")
    r = json.loads((H / "pristine/raman_full.json").read_text())
    act, fr = np.array(r["activities"]), np.array(r["frequencies_cm1"])
    idx = np.array([int(np.argmin(abs(pv.frequencies - x))) for x in fr])
    keep = set()
    for a in act:
        order = np.argsort(-a)
        n = int(np.searchsorted(np.cumsum(a[order]) / a.sum(), FRACCION)) + 1
        keep |= set(order[:n].tolist())
    keep = sorted(keep)
    return pv, idx[keep], act[:, keep], fr[keep]


# --- Selección: modos locales ∪ modos parecidos a los fuertes de la pristine ------------------
def seleccion(name):
    out = carpeta(name) / "seleccion.json"
    if out.exists():
        return json.loads(out.read_text())
    vib = vibraciones(name)
    removed = STRUCTURES[name][1]
    reg = json.loads((DOP / "hessiana" / name / "resumen.json").read_text())["region"]
    f = vib.frequencies
    alto = f > hs.MIN_CM1
    share = participation(vib, {"r": reg})["r"]
    locales = np.flatnonzero(alto & (share > LOCAL))
    # Solapamiento en los átomos del anfitrión (la pristine sin los quitados, mismo orden).
    pv, pidx, _, _ = fuertes_pristine()
    host = [i for i in range(len(pv.atoms)) if i not in removed]
    n_host = len(host)
    E = vib.eigenvectors[:, :n_host, :].reshape(len(f), -1)
    P = pv.eigenvectors[pidx][:, host, :].reshape(len(pidx), -1)
    ov = (E @ P.T) ** 2
    parecidos = np.flatnonzero(alto & (ov > SOLAPE).any(axis=1))
    chosen = sorted(set(locales.tolist()) | set(parecidos.tolist()))
    data = {"modos": [int(k) for k in chosen], "locales": [int(k) for k in locales],
            "n_mas_de_900": int(alto.sum()), "region": reg,
            "cobertura_media_pristine": float(ov.max(axis=0).mean()),
            "ajustes": {"LOCAL": LOCAL, "FRACCION": FRACCION, "SOLAPE": SOLAPE}}
    out.write_text(json.dumps(data, indent=1))
    return data


# --- Cargas de Born por campo sobre la hélice dopada entera ----------------------------------
def born(name):
    from tbkit.infrared import born_by_field
    from tbkit.params import load_parameters

    from tbkit.infrared import born_field_prefix

    atoms = read(STRUCTURES[name][0])
    # Bordes abiertos (por omisión en tbkit desde dic-2026): born_hilo.npy; born.npy es el de la
    # caja periódica, que ya no se usa.
    wire = born_field_prefix(atoms, load_parameters(hs.MODEL)) == "force_wire"
    path = carpeta(name) / ("born_hilo.npy" if wire else "born.npy")
    if path.exists():
        return np.load(path)
    z = born_by_field(atoms, load_parameters(hs.MODEL), kmesh=hs.KZ, kT=hs.KT, field=hs.FIELD,
                      folder=carpeta(name) / "born_field")
    np.save(path, z)
    return z


# --- Raman resonante de los modos elegidos (cada tensor se guarda: reanudable) ----------------
def raman(name, part=(0, 1)):
    from tbkit.params import load_parameters
    from tbkit.progress import Progress
    from tbkit.resonance import resonant_raman

    vib = vibraciones(name)
    chosen = [k for k in seleccion(name)["modos"] if k % part[1] == part[0]]
    with Progress(len(chosen), f"Raman {name}, parte {part[0] + 1}/{part[1]}",
                  status=carpeta(name) / f"progreso_raman_{part[0]}.json") as bar:
        return resonant_raman(vib.atoms, load_parameters(hs.MODEL), hs.LASERS_EV, eta=hs.ETA,
                              kmesh=hs.KZ, kT=hs.KT, phonons=(vib.frequencies, vib.modes),
                              select=chosen, cache_dir=carpeta(name) / "tensors",
                              delta=hs.RAMAN_DELTA, progress=bar.callback())


# --- Picos: líneas ensanchadas y máximos locales por encima de un umbral ---------------------
def picos(freqs, weights, fwhm, umbral=0.05):
    grid = np.linspace(min(freqs.min(), 100) - 50, freqs.max() + 50, 8000)
    half = fwhm / 2
    y = ((half / np.pi) / ((grid[:, None] - freqs[None, :]) ** 2 + half ** 2)) @ weights
    k = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > umbral * y.max())) + 1
    return grid, y, [(round(float(grid[i]), 1), round(float(y[i] / y.max()), 3)) for i in k]


# --- Informe: IR y Raman del dopado contra la pristine ---------------------------------------
def informe(name):
    import matplotlib
    matplotlib.use("Agg")                      # sin pantalla: figura directa a archivo
    import matplotlib.pyplot as plt
    from tbkit.infrared import mode_intensities

    vib = vibraciones(name)
    sel = seleccion(name)
    f = vib.frequencies
    # IR del dopado (todos los modos > IR_MIN_CM1) y de la pristine (su born.npy).
    keep = np.flatnonzero(f > IR_MIN_CM1)
    ir, info = mode_intensities(born(name), vib.modes[keep])
    pv = hs.vibrations("pristine")
    pk = np.flatnonzero(pv.frequencies > IR_MIN_CM1)
    ir_p, _ = mode_intensities(hs.born("pristine"), pv.modes[pk])
    # Raman del dopado (modos elegidos) y de la pristine restringida a sus modos fuertes.
    res = raman(name)
    _, _, act_p, fr_p = fuertes_pristine()
    out = {"nombre": name, "n_modos_raman": len(sel["modos"]), "n_locales": len(sel["locales"]),
           "lasers_eV": list(hs.LASERS_EV), "ir_residuo_regla_suma_e": info["sum_rule_residual_e"]}
    _, _, out["ir_picos"] = picos(f[keep], ir, 10)
    _, _, out["ir_picos_pristine"] = picos(pv.frequencies[pk], ir_p, 10)
    out["ir_total_km_mol"] = float(ir.sum())
    out["ir_total_pristine_km_mol"] = float(ir_p.sum())
    # Modos locales: frecuencia, peso en la región, IR y Raman (2.33 eV) de cada uno.
    reg = sel["region"]
    share = participation(vib, {"r": reg})["r"]
    rpos = {k: j for j, k in enumerate(sel["modos"])}
    out["modos_locales"] = [
        {"modo": k, "cm1": round(float(f[k]), 1), "peso_region": round(float(share[k]), 2),
         "ir_km_mol": round(float(ir[np.searchsorted(keep, k)]), 2),
         "raman_2.33": round(float(res.activities[1, rpos[k]]), 3)} for k in sel["locales"]]
    fig, axs = plt.subplots(2, 1, figsize=(9, 7))
    for i, L in enumerate(hs.LASERS_EV):
        g, y, pk_d = picos(res.frequencies, res.activities[i], 12)
        gp, yp, pk_p = picos(fr_p, act_p[i], 12)
        out[f"raman_{L}"] = {"picos": pk_d, "picos_pristine": pk_p,
                             "total": float(res.activities[i].sum()),
                             "total_pristine": float(act_p[i].sum())}
        axs[0].plot(gp, yp / yp.max() + 1.2 * i, color=f"C{i}", ls="--", lw=0.8)
        axs[0].plot(g, y / yp.max() + 1.2 * i, color=f"C{i}", label=f"{L:.2f} eV")
    axs[0].set_xlim(900, 1900); axs[0].legend(); axs[0].set_xlabel("Raman shift (cm⁻¹)")
    axs[0].set_title(f"{name}: Raman (solid) vs pristine (dashed), same scale per laser")
    g, y, _ = picos(f[keep], ir, 10)
    gp, yp, _ = picos(pv.frequencies[pk], ir_p, 10)
    axs[1].plot(gp, yp, "k--", lw=0.8, label="pristine"); axs[1].plot(g, y, "C3", label=name)
    axs[1].set_xlim(100, max(1900, f.max() + 100)); axs[1].legend()
    axs[1].set_xlabel("wavenumber (cm⁻¹)"); axs[1].set_ylabel("IR (km/mol per cm⁻¹)")
    fig.tight_layout(); fig.savefig(carpeta(name) / "espectros.png", dpi=150)
    (carpeta(name) / "espectros.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "modos_locales"}, indent=1)[:3000])
    print("locales:", out["modos_locales"])


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    step, name = sys.argv[1], sys.argv[2]
    part = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
    if step == "modos":
        s = seleccion(name)
        print(name, len(s["modos"]), "modos Raman de", s["n_mas_de_900"], "; locales",
              len(s["locales"]), "; cobertura", round(s["cobertura_media_pristine"], 2))
    elif step == "born":
        print(name, "Born", born(name).shape)
    elif step == "raman":
        raman(name, part)
        print(name, "Raman parte", part, "hecha")
    elif step == "informe":
        informe(name)
