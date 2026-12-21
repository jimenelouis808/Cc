"""Barras de error de GPAW en L5 (fase 3): cada variante frente al cálculo base del mismo modo.

Lee DOPANTE/mode_KKKK_<variante><valor>.json (gpaw_alpha_f3.py) y DOPANTE/mode_KKKK.json (base)
y escribe f3_compare.json con α(+s) en el plano y dα/dQ (Å²/amu^½) de los dos, y su diferencia.

    python compare_f3.py           # desde validation/legion/helix480_raman
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

# --- Ajustes ----------------------------------------------------------------------------
COULOMB = 14.3996          # e²/(4πε0) en eV·Å: α (Å³) = 14.4 · Δμ (e·Å) / E (V/Å)
AQUI = Path(__file__).resolve().parent


def alpha(d, g, campo):
    # α en el plano a partir de los dipolos con E = 0, E x y E y en la geometría g.
    mx = [(d[f"{g}_x"][i] - d[f"{g}_0"][i]) / campo * COULOMB for i in (0, 1)]
    my = [(d[f"{g}_y"][i] - d[f"{g}_0"][i]) / campo * COULOMB for i in (0, 1)]
    return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}


def completo(d, g):
    return all(f"{g}_{t}" in d for t in ("0", "x", "y"))


# --- Programa: cada variante encontrada, con su base ------------------------------------------
if __name__ == "__main__":
    out = {}
    for f in sorted(AQUI.glob("*/mode_*_*.json")):
        stem = f.stem
        mode = "_".join(stem.split("_")[:2])
        base_f = f.parent / f"{mode}.json"
        d = json.loads(f.read_text())
        if "variante" not in d or not base_f.exists():
            continue
        v, valor = d["variante"]["tipo"], d["variante"]["valor"]
        base = json.loads(base_f.read_text())
        modos = {f"mode_{m['mode']:04d}": m for m in
                 json.loads((f.parent / "modes.json").read_text())["modes"]}
        s = modos[mode]["step_Q"]
        campo = valor if v == "campo" else d["variante"]["campo_base"]
        r = {"variante": v, "valor": valor}
        if completo(d, "p") and completo(base, "p"):
            r["alpha_p"] = alpha(d, "p", campo)
            r["alpha_p_base"] = alpha(base, "p", d["variante"]["campo_base"])
        if completo(d, "m") and completo(d, "p") and all(completo(base, g) for g in "pm"):
            k = valor if v == "escala" else 1.0
            ap, am = alpha(d, "p", campo), alpha(d, "m", campo)
            bp, bm = (alpha(base, g, d["variante"]["campo_base"]) for g in "pm")
            r["dalpha_dQ"] = {c: (ap[c] - am[c]) / (2 * k * s) for c in ap}
            r["dalpha_dQ_base"] = {c: (bp[c] - bm[c]) / (2 * s) for c in bp}
        out[f"{f.parent.name}/{stem}"] = r
    (AQUI / "f3_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
