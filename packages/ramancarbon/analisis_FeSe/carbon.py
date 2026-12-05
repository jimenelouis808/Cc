"""Is S1's carbon graphite, or a turbostratic carbon?"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, library_map
from ramancarbon.xrd.rietveld import auto_refine, PhaseModel

lib = library_map()
p = load("S1_900")
base = ["FeSe_tetragonal", "FeSe_hexagonal", "Fe3C_cementita", "Fe_alfa"]
# Refina la muestra S1 con las fases de hierro y, por turno, cada modelo de carbono (grafito
# o turbostrático con distintos d002); compara el ajuste (Rwp, GOF) y cuánto se mueve c.
for carbon in ("grafito_2H", "C_turbostratico_3.36", "C_turbostratico_3.44",
               "C_turbostratico_3.50"):
    models = [PhaseModel(crystal=lib[n]) for n in base + [carbon]]
    t = time.perf_counter()
    res = auto_refine(p, models)
    ph = res.phases[-1]
    c0 = ph.crystal.lattice.c
    print("%-22s Rwp=%.4f%% GOF=%.4f  c: %.3f -> %.3f (%+.2f%%)  d002=%.4f  "
          "W=%.3f U=%.3f  %.0f s"
          % (carbon, 100*res.r_wp, res.gof, c0, c0*ph.lattice_factors[2],
             100*(ph.lattice_factors[2]-1), c0*ph.lattice_factors[2]/2,
             ph.profile.w, ph.profile.u, time.perf_counter()-t))
