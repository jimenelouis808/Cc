# tbkit + 3ob (DFTB2) frente a GPAW (PBE-D3(BJ), LCAO dzp)

E_ins frente al metal en volumen (por átomo), E_b frente al átomo libre. Error = TB − DFT.
Criterio de la fase 1: |error de E_ins| < 0.2-0.3 eV y el mismo orden.

| carpeta | M | E_ins DFT | E_ins TB | error | E_b DFT | E_b TB | M–C DFT (Å) | M–C TB (Å) |
|---|---|---|---|---|---|---|---|---|
| P_GC10_Ca_s1 | Ca | -2.05 | -2.06 | -0.02 | -4.28 | -2.13 | 2.96 | 2.93 |
| P_GC10_K_s1 | K | -1.00 | -1.37 | -0.37 | -2.02 | -2.48 | 3.05 | 2.98 |
| P_GC10_Na_s1 | Na | -1.14 | -0.95 | +0.19 | -2.42 | -2.56 | 3.02 | 2.97 |
| grafeno_4x4_Ca | Ca | +1.41 | -0.03 | -1.44 | -0.82 | -0.10 | 2.73 | 4.02 |
| grafeno_4x4_K | K | +0.16 | +0.13 | -0.03 | -0.86 | -0.98 | 3.10 | 2.93 |
| grafeno_4x4_Na | Na | +0.65 | +0.73 | +0.08 | -0.63 | -0.88 | 2.70 | 2.72 |

Cohesión del metal (eV/átomo; E_b no se juzga: el átomo libre de TB va sin espín):

| M | DFT | TB |
|---|---|---|
| Na | 1.28 | 1.61 |
| K | 1.02 | 1.11 |
| Ca | 2.23 | 0.07 |

Anfitrión de referencia (el de menor energía): P_GC10 DFT → P_GC10_dist, P_GC10 TB → P_GC10_dist, grafeno_4x4 DFT → grafeno_4x4, grafeno_4x4 TB → grafeno_4x4

Sin terminar en algún método: D_GC10_Ca_s1, D_GC10_Ca_s2, D_GC10_K_s1, D_GC10_K_s2, D_GC10_Na_s1, D_GC10_Na_s2, P_GC10_K_s1_dist_marco, P_GC10_Na_s1_marco, P_GC11_Ca_s1, P_GC11_K_s1, P_GC11_Na_s1, P_GC20_Ca_s1, P_GC20_Ca_s2, P_GC20_K_s1, P_GC20_K_s2, P_GC20_Na_s1, P_GC20_Na_s2, grafeno_4x4_K_marco, grafeno_4x4_Na_marco
