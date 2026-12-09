"""carbonforge's ``tabla`` charges on tbkit's DFT fragments, for the DFT check.

    python cargas_tabla.py   -> cargas_tabla_fragmentos.json

Each fragment of ``tbkit/estudios/pared_co2/fragmentos`` records in ``origen`` which atom of
its relaxed wall each of its framework atoms is; the caps (H) come after them. The wall is
typed with ``wall_parameters`` (the same call as ``gcmc_pared.py``, net charge spread over
the sp2 carbons) and the charges are copied to the fragment, caps at zero. tbkit's
``ajuste_local.py --extra`` reads the file and compares the potential with DFT.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.io import read

from carbonforge.adsorption.co2 import wall_parameters

HERE = Path(__file__).resolve().parent
TB = HERE.parents[2] / "tbkit" / "estudios" / "pared_co2"


def main() -> None:
    out = {}
    # Cada fragmento de tbkit: cargas de la pared completa con el esquema «tabla» de
    # carbonforge, copiadas a los átomos del fragmento (los H de cierre con carga 0).
    for path in sorted((TB / "fragmentos").glob("*.extxyz")):
        frag = read(path)
        wall = read(TB / "relajadas" / "cargas" / path.name)
        wall.pbc = True
        params = wall_parameters(wall)
        q = np.asarray(params["charge"])
        origin = list(frag.info["origen"])
        symbols = frag.get_chemical_symbols()
        if any(symbols[k] != wall[j].symbol for k, j in enumerate(origin)):
            raise ValueError(f"{path.stem}: fragment and wall do not match")
        out[path.stem] = {"tabla": [float(q[j]) for j in origin]
                          + [0.0] * (len(frag) - len(origin))}
        print(f"{path.stem:30s} neto de la pared {params['net_charge']:+.2f} e")
    (HERE / "cargas_tabla_fragmentos.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
