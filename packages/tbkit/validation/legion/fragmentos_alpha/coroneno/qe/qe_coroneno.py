"""Fase 3, F3-2b: α y dα/dQ del coroneno con Quantum ESPRESSO, segundo código frente a GPAW.

Mismo protocolo que gpaw_fragmento.py: las geometrías x0 ± s·L de los modos de
../modes.json (fijadas con hash en ../prediccion_tbkit.json antes de cualquier DFT), PBE y un
campo de 0.005 V/Å en cada dirección. α_ij = 14.40 · (μ_j(E_i) − μ_j(0)) / E, simetrizado.

Campo en una celda periódica: sierra de pw.x (tefield) con corrección de dipolo (dipfield) en
la misma dirección. La zona donde la sierra baja (emaxpos 0.9, eopreg 0.1 de la celda) cae en
el vacío: ≥ 5.5 Å del H más externo en el plano y 6.4 Å del plano molecular en z (la molécula
se centra en la celda). Como la corrección de dipolo va solo a lo largo de edir, el campo cero
se calcula también por dirección (μ(0) con el mismo edir y dipfield que μ(E)): 6 SCF por
geometría. El dipolo sale de la densidad de pp.x (cubo), con los iones a su carga de valencia;
la densidad se normaliza al número de electrones de valencia (la razón queda registrada).

Variantes (convergencia pedida por la Legión):
  e60       ecutwfc 60 Ry, ecutrho 480 (dual 8, lo del H en SSSP efficiency); celda de GPAW
            (25.3 × 25.3 × 16 Å, 8 Å de vacío); modos 79 (G) y 25 (respiración): la de producción;
  e80       ecutwfc 80 / 640 Ry, modo 79: convergencia en el corte;
  caja+8    e60 con 8 Å más en cada eje (33 × 33 × 24 Å), modo 79: control de la caja
            (imágenes periódicas: lo que GPAW, con borde cero, no tiene).
  caja+16   e60 con 16 Å más (41 × 41 × 32 Å), modo 79: tercer tamaño, para extrapolar α y
            dα/dQ en 1/L (añadido el 24-dic, tras ver que +8 Å movía dα/dQ un 6-10 %).

    python qe_coroneno.py preparar   # escribe las carpetas de cada SCF y runs.txt
    python qe_coroneno.py dipolo DIR # tras pw.x y pp.x en DIR: DIR/dipolo.json, borra el cubo
    python qe_coroneno.py junta      # compare_qe.json: QE, GPAW (si está) y tbkit lado a lado
Lo lanza run.sh (reanudable: un SCF con dipolo.json no se repite).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

# --- Ajustes ---------------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent
FRAG = AQUI.parent                                   # fragmentos_alpha/coroneno
FIELD = 0.005                                        # V/Å, el de GPAW
HARTREE_V_A = 51.4220674763                          # 1 Ha/(e·bohr) en V/Å (eamp de pw.x)
BOHR = 0.529177210903
COULOMB = 14.3996
PSEUDO_DIR = Path(os.environ.get(
    "PSEUDO_DIR", "~/pseudo/SSSP_1.3_PBE_efficiency")).expanduser()
MASAS = {"C": 12.011, "H": 1.008, "N": 14.007}
VARIANTES = {
    "e60": dict(ecutwfc=60, ecutrho=480, extra=0.0, modos=None),
    "e80": dict(ecutwfc=80, ecutrho=640, extra=0.0, modos=[79]),
    "caja+8": dict(ecutwfc=60, ecutrho=480, extra=8.0, modos=[79]),
    "caja+16": dict(ecutwfc=60, ecutrho=480, extra=16.0, modos=[79]),
}
EDIR = {"x": 1, "y": 2, "z": 3}
COMP = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


# --- Pseudopotenciales: el primero del directorio que empieza por el símbolo --------------
def pseudo(elemento):
    patron = re.compile(rf"^{elemento}[._-]", re.IGNORECASE)
    candidatos = sorted(p for p in PSEUDO_DIR.iterdir()
                        if patron.match(p.name) and p.suffix.lower() == ".upf")
    if not candidatos:
        sys.exit(f"sin pseudopotencial de {elemento} en {PSEUDO_DIR}")
    return candidatos[0]


def valencia(upf):
    texto = upf.read_text(errors="ignore")
    m = re.search(r'z_valence\s*=\s*"\s*([0-9.eE+-]+)', texto)          # UPF v2
    if m is None:
        m = re.search(r"([0-9.eE+-]+)\s+Z valence", texto)              # UPF v1
    return float(m.group(1))


# --- Geometrías: las de GPAW, centradas en la celda (misma traslación para ± y todo campo) ---
def geometrias():
    from ase.io import read
    ref = read(FRAG / "relajado.extxyz")
    modos = json.loads((FRAG / "modes.json").read_text())["modes"]
    return ref, modos, read


def entrada_pw(atoms, celda, var, edir, eamp, pseudos):
    especies = sorted(set(atoms.get_chemical_symbols()))
    lineas = [
        "&control",
        "  calculation = 'scf', prefix = 'cor', outdir = './tmp',",
        f"  pseudo_dir = '{PSEUDO_DIR}',",
        "  tefield = .true., dipfield = .true.,",
        "/",
        "&system",
        f"  ibrav = 0, nat = {len(atoms)}, ntyp = {len(especies)},",
        f"  ecutwfc = {var['ecutwfc']}, ecutrho = {var['ecutrho']},",
        "  occupations = 'fixed', nosym = .true.,",
        f"  edir = {edir}, eamp = {eamp:.10e}, emaxpos = 0.9, eopreg = 0.1,",
        "/",
        "&electrons",
        "  conv_thr = 1.0d-12, mixing_beta = 0.4,",
        "/",
        "ATOMIC_SPECIES",
        *[f"  {e} {MASAS[e]} {pseudos[e].name}" for e in especies],
        "CELL_PARAMETERS angstrom",
        *[f"  {celda[i, 0]:.10f} {celda[i, 1]:.10f} {celda[i, 2]:.10f}" for i in range(3)],
        "ATOMIC_POSITIONS angstrom",
        *[f"  {s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}"
          for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)],
        "K_POINTS gamma",
    ]
    return "\n".join(lineas) + "\n"


ENTRADA_PP = """&inputpp
  prefix = 'cor', outdir = './tmp', filplot = 'rho.dat', plot_num = 0,
/
&plot
  iflag = 3, output_format = 6, fileout = 'rho.cube',
/
"""


def preparar():
    ref, modos, read = geometrias()
    pseudos = {e: pseudo(e) for e in sorted(set(ref.get_chemical_symbols()))}
    zv = {e: valencia(p) for e, p in pseudos.items()}
    centro = 0.5 * (ref.positions.min(0) + ref.positions.max(0))
    runs = []
    for nombre, var in VARIANTES.items():
        celda = np.diag(ref.cell.lengths() + var["extra"])
        desplaza = 0.5 * np.diag(celda) - centro
        for m in modos:
            if var["modos"] and m["mode"] not in var["modos"]:
                continue
            mode = f"mode_{m['mode']:04d}"
            for g in ("p", "m"):
                atoms = read(FRAG / f"{mode}_{g}.extxyz")
                atoms.positions += desplaza
                for d, edir in EDIR.items():
                    for tag, eamp in (("0", 0.0), ("E", FIELD / HARTREE_V_A)):
                        run = AQUI / nombre / f"{mode}_{g}_{d}{tag}"
                        run.mkdir(parents=True, exist_ok=True)
                        (run / "pw.in").write_text(entrada_pw(atoms, celda, var, edir, eamp,
                                                              pseudos))
                        (run / "pp.in").write_text(ENTRADA_PP)
                        runs.append(str(run.relative_to(AQUI)))
    (AQUI / "runs.txt").write_text("\n".join(runs) + "\n")
    (AQUI / "ajustes.json").write_text(json.dumps({
        "pseudos": {e: p.name for e, p in pseudos.items()}, "z_valencia": zv,
        "campo_V_A": FIELD, "eamp_Ha_au": FIELD / HARTREE_V_A, "variantes": VARIANTES,
        "traslacion": "centro de relajado.extxyz al centro de la celda"}, indent=1))
    print(f"{len(runs)} SCF en runs.txt; pseudos {[p.name for p in pseudos.values()]}")


# --- Dipolo desde el cubo de pp.x: Σ Z_v R − ∫ρ r, ρ normalizada a los electrones -----------
def dipolo(carpeta):
    carpeta = Path(carpeta)
    zv = json.loads((AQUI / "ajustes.json").read_text())["z_valencia"]
    numero = {"H": 1, "C": 6, "N": 7}
    zv_de = {numero[e]: z for e, z in zv.items()}
    with open(carpeta / "rho.cube") as f:
        f.readline(), f.readline()
        cab = f.readline().split()
        nat, origen = int(cab[0]), np.array(cab[1:4], float)
        n, vec = [], []
        for _ in range(3):
            c = f.readline().split()
            n.append(int(c[0]))
            vec.append(np.array(c[1:4], float))
        iones = [f.readline().split() for _ in range(abs(nat))]
        rho = np.array(f.read().split(), float).reshape(n)
    vec = np.array(vec)
    dv = abs(np.linalg.det(vec))
    carga = np.array([zv_de[int(a[0])] for a in iones])
    pos = np.array([[float(x) for x in a[2:5]] for a in iones])
    n_el = rho.sum() * dv
    escala = carga.sum() / n_el
    rho *= escala
    # ∫ρ r = origen·N + Σ_ejes v_a · Σ_i i·(ρ sumada sobre los otros dos ejes)
    total = rho.sum() * dv
    primer = origen * total
    for a in range(3):
        marg = rho.sum(axis=tuple(b for b in range(3) if b != a)) * dv
        primer = primer + vec[a] * (np.arange(n[a]) * marg).sum()
    mu = (carga[:, None] * pos).sum(0) - primer                  # e·bohr
    datos = {"mu_eA": [float(x) for x in mu * BOHR], "electrones_cubo": float(n_el),
             "escala": float(escala),
             "rejilla": n}
    (carpeta / "dipolo.json").write_text(json.dumps(datos))
    (carpeta / "rho.cube").unlink()
    print(carpeta, datos["mu_eA"], f"escala {escala:.6f}", flush=True)


# --- α por variante, dα/dQ, y comparación con GPAW (si está) y tbkit -----------------------
def junta():
    sys.path.insert(0, str(FRAG.parent))
    from compare import alpha as alpha_gpaw
    modos = json.loads((FRAG / "modes.json").read_text())["modes"]
    pred = json.loads((FRAG / "prediccion_tbkit.json").read_text())
    out = {"ajustes": json.loads((AQUI / "ajustes.json").read_text()), "variantes": {}}

    def mu(var, mode, g, d, tag):
        f = AQUI / var / f"{mode}_{g}_{d}{tag}" / "dipolo.json"
        return np.array(json.loads(f.read_text())["mu_eA"]) if f.exists() else None

    def alfa(var, mode, g):
        col = []
        for d in EDIR:
            m0, me = mu(var, mode, g, d, "0"), mu(var, mode, g, d, "E")
            if m0 is None or me is None:
                return None
            col.append((me - m0) / FIELD * COULOMB)
        a = np.array(col)                                       # a[i, j] = ∂μ_j/∂E_i
        return {c: 0.5 * (a[i, j] + a[j, i]) for c, (i, j) in COMP.items()}

    signo = None                       # el sentido del campo de la sierra frente al de GPAW
    for var in VARIANTES:
        res = {}
        for m in modos:
            mode, s = f"mode_{m['mode']:04d}", m["step_Q"]
            ap, am = alfa(var, mode, "p"), alfa(var, mode, "m")
            if not (ap and am):
                continue
            if signo is None:
                signo = 1.0 if ap["xx"] + ap["yy"] + ap["zz"] > 0 else -1.0
            ap = {c: signo * v for c, v in ap.items()}
            am = {c: signo * v for c, v in am.items()}
            res[mode] = {"etiqueta": m["etiqueta"], "alpha_p": {c: float(v) for c, v in ap.items()},
                         "dalpha_dQ": {c: float((ap[c] - am[c]) / (2 * s)) for c in ap}}
        out["variantes"][var] = res
    out["signo_campo"] = signo
    out["nota_signo"] = ("−1: la sierra de pw.x empuja al revés que el campo de GPAW; "
                         "se corrige con la traza de α > 0")
    gpaw = {}
    for f in sorted(FRAG.glob("gpaw_*.json")):
        d = json.loads(f.read_text())
        for m in modos:
            mode, s = f"mode_{m['mode']:04d}", m["step_Q"]
            ap, am = alpha_gpaw(d, mode, "p"), alpha_gpaw(d, mode, "m")
            if ap and am:
                gpaw.setdefault(mode, {})[d["base"]] = {
                    "alpha_p": ap, "dalpha_dQ": {c: (ap[c] - am[c]) / (2 * s) for c in ap}}
    out["gpaw"] = gpaw
    out["tbkit"] = {"alpha_equilibrio": pred["alpha_equilibrio"],
                    "dalpha_dQ": {k: v["dalpha_dQ"] for k, v in pred["modos"].items()}}
    (AQUI / "compare_qe.json").write_text(json.dumps(out, indent=1))
    for var, res in out["variantes"].items():
        for mode, r in res.items():
            print(var, mode, "α+ xx/yy/zz", [round(float(r["alpha_p"][c]), 2) for c in ("xx", "yy", "zz")],
                  "dα/dQ xx/yy/xy", [round(float(r["dalpha_dQ"][c]), 2) for c in ("xx", "yy", "xy")])


if __name__ == "__main__":
    paso = sys.argv[1]
    if paso == "preparar":
        preparar()
    elif paso == "dipolo":
        dipolo(sys.argv[2])
    elif paso == "junta":
        junta()
    else:
        sys.exit(__doc__)
