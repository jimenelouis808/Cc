"""F3-2: tbkit frente a GPAW (dzp, fd, fd15; tzp si existe) en los fragmentos, y dzp frente a fd.

    python compare.py        # dentro de validation/legion/fragmentos_alpha
Escribe compare.json: por fragmento y modo, dα/dQ (tensor completo, Å²/amu^½) de cada base y de
tbkit (predicción guardada antes), y α en +s. fd frente a fd15 dice si la rejilla está convergida; si lo
está, el cociente dzp/fd mide el error de la base de la referencia que usa la hélice. Quantum
ESPRESSO (coroneno/qe) se compara aparte: coroneno/qe/qe_coroneno.py junta.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

COULOMB = 14.3996
AQUI = Path(__file__).resolve().parent
COMP = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


def alpha(d, mode, g):
    # α_ij = 14.4 · (μ_j(E_i) − μ_j(0)) / E, simetrizado.
    if not all(f"{mode}_{g}_{t}" in d for t in "0xyz"):
        return None
    m0 = d[f"{mode}_{g}_0"]
    col = {i: [(d[f"{mode}_{g}_{t}"][j] - m0[j]) / d["campo"] * COULOMB for j in range(3)]
           for i, t in enumerate("xyz")}
    return {c: 0.5 * (col[i][j] + col[j][i]) for c, (i, j) in COMP.items()}


if __name__ == "__main__":
    out = {}
    for carpeta in sorted(p for p in AQUI.iterdir() if (p / "modes.json").exists()):
        pred = json.loads((carpeta / "prediccion_tbkit.json").read_text())
        res = {"alpha_equilibrio_tbkit": pred["alpha_equilibrio"], "modos": {}}
        for m in json.loads((carpeta / "modes.json").read_text())["modes"]:
            mode, s = f"mode_{m['mode']:04d}", m["step_Q"]
            fila = {"etiqueta": m["etiqueta"], "cm1": m["cm1"],
                    "tbkit": pred["modos"][mode]["dalpha_dQ"]}
            for f in sorted(carpeta.glob("gpaw_*.json")):
                d = json.loads(f.read_text())
                ap, am = alpha(d, mode, "p"), alpha(d, mode, "m")
                if ap and am:
                    fila[d["base"]] = {c: (ap[c] - am[c]) / (2 * s) for c in ap}
                    fila[f"alpha_p_{d['base']}"] = ap
            res["modos"][mode] = fila
        out[carpeta.name] = res
    (AQUI / "compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:4000])
