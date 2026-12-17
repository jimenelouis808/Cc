# E_ins = E_def + E_int en las geometrías DFT (Na, K)

Generado por `descomponer.py`. Todas las energías en eV, puntos simples sobre la última geometría GPAW de cada carpeta (sin relajación TB). E_def = E(armazón sin metal) − E(anfitrión relajado); E_int = E(armazón + M) − E(armazón) − μ_M (metal en volumen). Los conjuntos de carbono de tbkit no tienen metal: solo dan E_def. DFT «–»: el punto simple del armazón aún no ha terminado.

| carpeta | E_ins DFT | E_def DFT | E_int DFT | E_def 3ob | E_int 3ob | E_def sp3 carbono (Xu, Wang, Chan, Ho 1992) | E_def Xu con acoplamiento y dispersión entre capas (xu_capas) | E_def Carbono dependiente del entorno (forma de Tang et al. 1996, ajustado a GPAW) |
|---|---|---|---|---|---|---|---|---|
| grafeno_4x4_Na | +0.65 | -0.00 | +0.65 | +0.01 | +0.72 | +0.01 | +0.01 | +0.01 |
| grafeno_4x4_K | +0.16 | -0.00 | +0.16 | +0.01 | +0.19 | +0.01 | +0.01 | +0.01 |
| P_GC10_Na_s1 | -1.14 | +0.07 | -1.22 | -0.05 | -0.77 | +0.28 | +0.29 | -0.02 |
| P_GC10_K_s1_dist | -1.00 | +0.05 | -1.06 | +0.03 | -1.18 | +0.12 | +0.13 | -0.08 |

Armazón simétrico P_GC10 frente a P_GC10_dist, sin metal (E(sim) − E(dist), cada método en las dos geometrías DFT):

| DFT | 3ob (DFTB2 en tbkit) | sp3 carbono (Xu, Wang, Chan, Ho 1992) | Xu con acoplamiento y dispersión entre capas (xu_capas) | Carbono dependiente del entorno (forma de Tang et al. 1996, ajustado a GPAW) |
|---|---|---|---|---|
| +2.57 | +3.98 | -0.28 | -0.29 | +0.71 |
