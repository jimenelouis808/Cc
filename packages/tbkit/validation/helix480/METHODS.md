# Methods — nitrogen-doped 480-atom armchair helix

Methods section for the study of the carbon helix with isolated pentagons and heptagons, pristine and
with four nitrogen motifs, computed with self-consistent-charge tight binding (tbkit, parameter set
`xu_chn`) and checked against DFT (GPAW, PBE). Every number in this text comes from the files in this
folder; `LEEME.md` indexes them and `METODOS.md` is the Spanish version.

---

## 1. Structural model

The helix is a one-dimensional periodic wire with 480 carbon atoms per cell
(`estructuras/pristine_relaxed.extxyz`; starting geometry in
`tbkit/recipes/data/helix480_p8.219.extxyz`).

**Topology.**
- The network consists of (5,5) armchair arms joined by ten "knees" per turn.
- Each knee holds one five-membered and one seven-membered ring.
- The cell contains 200 hexagons, 20 pentagons and 20 heptagons.
- No pentagon or heptagon shares an edge with another non-hexagonal ring: all are surrounded by
  hexagons.
- The cross-section spans about 29.7 × 28.5 Å.
- Relaxed C–C bonds range from 1.356 to 1.535 Å (mean 1.437 Å).

**Axial period.**
- The period along the axis is c = 8.219 Å. With it, consecutive turns are 3.405 Å apart, the
  contact distance of graphite.
- The tight-binding model contains no van der Waals dispersion. c is therefore a structural choice,
  not an energy minimum, and the cell is held fixed in every calculation.

**Boundary conditions.**
- The cell is periodic only along the axis (z).
- More than 14 Å of vacuum separates periodic images in the transverse directions (44.5 × 43.4 Å
  cell).
- k-points are sampled only along z.

**Symmetry.**
- The helix maps onto itself under a C₁₀ screw: a 36° rotation combined with a c/10 translation.
- The starting geometry satisfied this screw to within 0.16 Å. It was symmetrised (`tbkit.screw`;
  atoms moved by at most 0.09 Å) and relaxed with the screw imposed as an exact constraint
  (`FixScrew`): only the 48 independent positions move, and the other 432 follow them.
- The residual deviation after relaxation is 6 × 10⁻¹⁴ Å.
- The 480 atoms fall into 48 orbits of 10 equivalent atoms, and the 720 bonds into 72 orbits.

---

## 2. Tight-binding model

**Hamiltonian.** The `xu_chn` set of tbkit was used:
- The C–C interactions (hoppings, zero overlaps, pair repulsion and its smooth cutoff) are those of
  Xu, Wang, Chan and Ho [1], unmodified.
- The H and N parameters were fitted to GPAW PBE references (LCAO, dzp basis) on closed-shell C/H/N
  molecules: amines, imines, nitriles, and pyridinic and pyrrolic N.
- The basis is a minimal sp³ set (one s and three p orbitals per heavy atom; s for H).
- Matrix elements follow two-centre Slater–Koster rules.

**Self-consistent charges (SCC).**
- SCC was used in every calculation, as the set requires (it was fitted with SCC).
- It follows the second-order DFTB scheme [2], with γ_AB from the Klopman–Ohno interpolation.
- The Hubbard U of each element were computed from the free GPAW atom (dε/dn); they were not fitted.
- In the periodic cell, γ is summed over images by Ewald summation: one sum for the 1/r term and one
  for the r⁻³ asymptotic tail of Klopman–Ohno.
- Charges are mixed with Anderson's method to 10⁻¹⁰ e in the calculator (forces) and to 10⁻⁸ e in the
  electronic analyses.

**Occupations and k-points.**
- Fermi–Dirac occupations with kT = 0.05 eV.
- Two k-points along the axis (1 × 1 × 2 mesh). With four k-points, energies and forces change by
  less than 1 meV and 1 meV/Å, respectively.
- The minimised quantity is the Mermin free energy (band − TS + repulsion + SCC). Forces are its
  analytic derivatives (Hellmann–Feynman plus the SCC and repulsive terms).

**Intra-atomic dipoles and extra polarisability.**
- The model's position operator includes the intra-atomic s–p dipoles ⟨s|r|p⟩, computed from the
  free GPAW atom (not fitted).
- It also includes one additional atomic polarisability per element, the only fitted optical quantity
  (fitted to GPAW finite-field tensors).
- The same operator is used for the polarisability (Raman) and for the Born charges (IR).

**Stated validity of the set.**
- Distances sampled in the fit: C–H 0.97–1.26 Å, C–N 1.11–1.57 Å, H–N 0.91–1.17 Å and N–N
  1.07–1.52 Å.
- The carbon lattice is 0.5–1 % shorter than with GPAW-dzp.
- Relative energies are comparable only between structures of the same composition and with the same
  bond types.

These limitations are discussed in Section 12.

---

## 3. Relaxation of the pristine helix

- The symmetrised helix was relaxed with the screw held, using preconditioned L-BFGS (ASE
  `PreconLBFGS`, exponential preconditioner with A = 3 and Armijo line search) to f_max < 0.02 eV/Å.
- It converged in 6 steps, with f_max = 0.015 eV/Å and E = −3828.324 eV.
- The relaxation was repeated with SCC even though the helix is pure carbon: at the Xu geometry, the
  SCC charges (pentagon/heptagon charge transfer) change forces by up to 0.12 eV/Å. The pristine
  reference is thus treated exactly like the doped structures.

---

## 4. Nitrogen motifs and site screening

### 4.1 Candidate construction

Candidates were built on the relaxed helix with `nanocarbon_lab`, one per screw orbit, so that no
equivalent site is computed twice (scripts in `scripts/constructores/`).

| Motif | Construction | Formula | Candidates |
|---|---|---|---|
| Graphitic N | one C replaced by N, one per atom orbit | C₄₇₉N | 48 |
| Pyridinic N₄V₂ | both C atoms of a bond removed, their four neighbours become N; one per bond orbit | C₄₇₄N₄ | 72 |
| Pyrrolic N–H | monovacancy: the neighbour that closes the pentagon becomes N–H, the other two are capped by C–H tilted 75° | C₄₇₉H₃N | 10 |
| Amine | –NH₂ grafted on the outer face plus one H on a neighbouring C | C₄₈₀H₃N | 44 |
| N in pentagon | reconstructed 5–9 monovacancy without H, with N in the new pentagon | C₄₇₈N | 240 |

**Amine.**
- The H on the neighbouring C is oriented within a ≤ 35° cone around its POAV vector, and every
  candidate direction makes at least 90° with its three C–C bonds.
- The NH₂ group is rotated about the C–N axis to maximise the minimum distance to any other atom.
- Combinations with less than 1.9 Å clearance were discarded (`cribado/refused.json`).

**N in pentagon.**
- For each vacancy V and each pair of its neighbours that shared a hexagon with V, a bond is closed
  between that pair, forming a pentagon (the third neighbour remains two-coordinated in the large
  ring).
- N is placed on either end of the new bond.
- As a starting point, the pair is pulled to 1.60 Å.

### 4.2 Prefilter and relaxation

**Prefilter.**
- One non-SCC `xu_chn` single point (k = 2, kT = 0.05 eV) was computed for each candidate
  (`cribado/<motif>/prefilter.json`).
- The four lowest candidates of each motif went on to relaxation (`cribado/picks.json`).

**Relaxation.**
- With SCC, of the atoms within 6 Å of the heteroatom, the added H or the anchor site. The rest stay
  fixed at the relaxed pristine helix.
- `PreconLBFGS` optimiser with f_max < 0.03 eV/Å and at most 300 steps.

Relative energies within each motif (same composition; `cribado/<motif>/*.json`):

| Motif | Best site | Next (ΔE, eV) |
|---|---|---|
| Graphitic N | g024 | g027 +0.060, g017 +0.077, g013 +0.401 |
| Amine | a031_h037 | a037_h031 +0.017, a037_h038 +0.165, a031_h065 +0.174 |
| Pyridinic | p037_038 | p027_028 +0.304, p026_113 +2.61, p013_106 +2.60 |
| N in pentagon | q029_034_030 | q028_027_023 +0.990, q021_017_020 +1.055 |

**The pyrrolic N–H motif was dropped.** In all four relaxations the vacancy closed: N became
four-coordinated and the SCC cycle did not converge. In its place we studied N in a pentagon of a
reconstructed vacancy, without H. Like graphitic N, this motif has an odd number of electrons.

The rest of the study uses the best site of each motif:
- **g024:** graphitic N.
- **a031_h037:** NH₂ on C31 and H on C37; C31 becomes sp³.
- **p037_038:** four pyridinic N (N31, N33, N40 and N72) around the divacancy of atoms 37 and 38.
- **q029_034_030:** N33 in the pentagon; C29 becomes four-coordinated.

The order within each motif is the model's. Its check against DFT is described in Section 11.1.

---

## 5. Vibrational analysis

### 5.1 Pristine Hessian

**Calculation.**
- The Hessian was computed by central finite differences of the analytic forces, with δ = 0.005 Å.
- Because of the screw, displacing one representative atom of each of the 48 orbits is enough:
  48 × 3 × 2 = 288 force calls instead of 2880.
- The remaining rows are obtained by rotating those rows with the symmetry operation
  (`screw.expand_rows`).
- The full matrix (1440 × 1440) is symmetrised and diagonalised with the atomic masses.

**Resulting modes.**
- There are no imaginary frequencies. The four near-zero modes are the acoustic modes of a 1D wire:
  three translations and the rotation about the axis (|ω| < 0.3 cm⁻¹).
- The highest mode is at 1853.7 cm⁻¹ (model frequency, unscaled).
- 668 modes lie above 900 cm⁻¹.

**Screw quantum number.**
- Each mode was assigned its screw quantum number m (the phase change under the screw, |m| ≤ 5).
- The purity is ≥ 1 − 10⁻¹⁴ for every mode (`pristine/modes_m.json`).
- Because the polarisability tensor is rank 2, only modes with |m| ≤ 2 can be Raman active.
- For the dipole moment (rank 1), only m = 0 (polarised along z) and |m| = 1 (along x and y) are IR
  active.
- The pristine Raman was computed for the 335 modes with ω > 900 cm⁻¹ and |m| ≤ 2.

### 5.2 Embedded Hessian of the doped structures

**Approximation.** A dopant breaks the screw, and a full Hessian without symmetry would cost 2880
force calls per structure. We used an embedded Hessian instead (`tbkit.modes.embedded_hessian`):
- Only the rows of atoms within 6 Å of any heteroatom were computed by finite differences
  (δ = 0.005 Å).
- All other force constants are taken from the pristine Hessian.
- Region–region blocks are averaged with their transpose, and the final matrix is symmetrised.

| Structure | Atoms in the region |
|---|---|
| g024 | 53 |
| a031_h037 | 38 (including the 3 H) |
| p037_038 | 64 |
| q029_034_030 | 52 |

Details in `dopados/hessiana/*_region.json`.

**Structures with a vacancy (pyridinic and N in pentagon).**
- The reference is the pristine Hessian without the rows and columns of the removed atoms.
- Before embedding, we check that every atom outside the region keeps its element and lies within
  0.5 Å of its pristine partner. This guarantees that force constants are assigned to the correct
  atoms.

**Assumption.** Force constants between atoms far from the change are those of the host.

---

## 6. Resonant Raman

### 6.1 Tensors

**Theory.** Raman intensities were computed in the frozen-phonon approximation for resonant Raman
[3]:
- The tensor of mode k is R_k(ω_L) = Σ_ai ∂α(ω_L + iη)/∂x_ai · L_k[a,i], where α(ω) is the complex,
  frequency-dependent polarisability and L_k is the mass-weighted cartesian displacement.
- The derivative is taken by central differences along each mode (±δ L_k, with δ = 0.005 Å). This
  gives the same tensor as the sum of atomic derivatives, at 2 evaluations of α per mode.

**Periodic polarisability.**
- For a periodic system, α is the independent-particle interband response per cell.
- It is evaluated on the states of the SCC ground state (k = 2, kT = 0.05 eV), including the
  intra-atomic dipoles and the extra polarisability.
- The SCC charges of each displaced geometry start from those of the previous one.

**Parameters.**
- Three laser energies: 1.96, 2.33 and 2.54 eV (633, 532 and 488 nm).
- Broadening η = 0.1 eV.

**Activity and depolarisation.**
- The activity uses the complex invariants: S = 45|a′|² + 7γ′², in Å⁴/amu.
- The depolarisation ratio is ρ = 3γ′²/(45|a′|² + 4γ′²).
- Every tensor is stored together with the lasers, η, k-mesh, kT and model, and the cache is refused
  if any of them changes.

**Scope.** Vibronic structure (Franck–Condon terms, overtones) is not included. Excited states enter
only through their energies and transition densities at the ground-state geometry and its small
displacements.

**Resonance energies.** They are the model's. The tbkit gap of the pristine helix is 0.55 eV and the
PBE gap 0.37 eV (Section 11.1). All three laser energies lie far above both, so the resonance is with
interband π–π* transitions. Differences between lasers reflect the model's band structure and must
not be read as experimental optical energies.

### 6.2 Mode selection in the doped structures

Computing the ~670 modes above 900 cm⁻¹ of each doped structure would take about 70 CPU hours per
structure. Only the following modes were computed (`dopados/espectros/*/seleccion.json`):

1. **Local modes:** more than 20 % of their weight |e|² in the dopant region.
2. **Modes that resemble the strong pristine modes:** the strong modes are those that accumulate 70 %
   of the pristine activity in at least one laser (D and G bands). We keep the doped modes with
   squared overlap > 0.2 with any of them, measured on the host atoms.

| Structure | Modes computed | Of which local |
|---|---|---|
| g024 | 160 | 86 |
| a031_h037 | 127 | 50 |
| p037_038 | 193 | 125 |
| q029_034_030 | 152 | 80 |

So that both sides cover the same modes, the pristine reference is restricted to its strong modes.
Delocalised modes that are weak in the pristine helix are omitted on both sides.

---

## 7. Infrared

**Born charges.**
- They were computed by finite field (`tbkit.infrared.born_by_field`):
  Z*_{a,ij} = ∂F_{a,i}/∂E_j, with ±E along each non-periodic axis.
- Field of 0.002 V/Å, coupled to the same position operator as α (charges and intra-atomic dipoles).
- The SCC ground state is the only screening, and the explicit term Q_A E is added.
- By the Maxwell relation, this equals ∂μ_j/∂x_{a,i}, at 4 SCC solutions per structure instead of 6
  per atom.
- These charges give only light polarised perpendicular to the axis (|m| = 1 modes in the pristine
  helix). The component along the axis was computed afterwards from the Berry phase (paragraph
  "Axial component" below).

**Intensities.**
- They are obtained in km/mol after imposing the sum rule Σ_a Z*_a = 0. The residual of the pristine
  helix is 2.7 × 10⁻¹¹ e.
- For the doped structures, Born charges are computed on the whole doped helix, without embedding,
  and projected onto the modes of the embedded Hessian.

**Open boundaries (`scripts/ir_hilo.py`, `ir_hilo/`).**
- The periodic SCC of the Born charges has the same supercell as α (§11.5): in a transverse field
  each helix feels the induced dipoles of its images. They were repeated with
  `born_by_field(wire=True)`, which uses the γ with images along the axis only
  (`dipoles.wire_gamma`), same field, k and kT. In a pyridine stack Z* changes by 11 % between 3 and
  12 Å of vacuum with the Ewald γ and not at all with the wire γ (tbkit test, forces checked against
  finite differences of the energy).
- Helix: absolute intensities drop to 0.52–0.57 times in all five structures; the shape does not
  change (r ≥ 0.995 mode by mode, same peaks; degenerate pairs, which the 44.5 × 43.4 Å box split,
  come out equal). Total IR doped/pristine, box → open boundaries: graphitic 1.72 → 1.68, amine
  1.76 → 1.80, pentagon 2.42 → 2.29, pyridinic 1.42 → 1.47.
- The km/mol intensities in the report are the box ones; open-boundary absolute values are ~0.55
  times those. Ratios and shapes do not change.

**Axial component (`scripts/ir_axial.py`, `ir_axial_modos.py`, `ir_axial_resumen.py`, `ir_axial/`).**
- μ_z of a periodic chain is not a sum of charges times positions: it follows from the Berry phase of
  the occupied bands along the axis (`tbkit.infrared.axial_dipole`, nk = 4, kT 0.01 eV, open
  boundaries), and ΔΦ between two geometries from `axial_dipole_difference` (no 2π jumps).
- Z*_{a,iz} = ∂μ_z/∂x_{a,i} from ±0.005 Å displacements. Pristine: one atom per orbit of the C10
  screw, rotated onto the rest; sum-rule residual 0.003 e.
- Doped helices: own rows for atoms within 6 Å of any N; outside, the pristine rows. The x and y
  columns are taken from the field Born charges of the whole doped helix (exact); only the z column
  is embedded, with residuals of 0.13–0.29 e.
- Check of the embedding error: for the 10 largest z peaks of each doped helix, dμ/dQ was recomputed
  by displacing the whole helix along the mode (±0.005 Å on the atom that moves most). Peaks within
  ±10 %: pyridinic 10/10, amine 9/10 (922.8 cm⁻¹ −20 %), graphitic 8/10 (1206.5 cm⁻¹ −36 %,
  1252 cm⁻¹ −12 %), pentagon 4/10 (1206.6 cm⁻¹ −71 %, 1381.8 cm⁻¹ +47 %). In x and y the same
  displacement agrees with the field charges to three digits.
- The axial spectra use the exact z for those 10 peaks and the embedded z elsewhere
  (`*_lineas_corregidas.csv`). In the pentagon (odd electron count, nearly degenerate frontier
  pair) z peaks outside the checked ones are uncertain; only the exact ones are reported.
- Total IR (km/mol, open boundaries), xy / z: pristine 1141 / 641, graphitic 1658 / 704, amine
  1854 / 865, pyridinic 1631 / 920, pentagon 2456 / 942 (`ir_axial/RESUMEN.md`).

---

## 8. Origin of each Raman mode

Each computed mode was classified by where its weight w_i = |e_i|² (normalised eigenvector) lies:

- **"dopant":** local mode (criterion 1 of Section 6.2).
- **"pentagons"** or **"heptagons":** the weight on the atoms of that ring type is ≥ 1.3 times their
  atomic fraction, and larger (relative to its fraction) than on the other ring type. Rings are found
  with `tbkit.sites.ring_atoms`, which requires the cycle to close in space and not across the
  periodic boundary.
- **"delocalised":** everything else.

**Threshold-free test** (`scripts/robustez_5_7.py`). Because the classification depends on the
threshold, we also computed the weight of the activity on the atoms of each ring type,
P_r = Σ_k S_k w_k(r) / Σ_k S_k, and its ratio to the atomic fraction of r. This was done for the
helix and for the 204-atom coil, at the three lasers, and for thresholds of 1.15, 1.3 and 1.5
(`dopados/robustez_5_7.json`).

The mode-origin figure shows:
- activity bars per mode, coloured by class;
- the broadened spectrum at two widths (FWHM 10 and 60 cm⁻¹), each normalised to the pristine
  maximum at that same width.

`dopados/origen_modos.json` stores the fraction of the total activity carried by each class, per
structure and laser.

---

## 9. Electronic structure

- **Bands:** from Γ to Z (21 points) with the SCC ground-state charges frozen.
- **Gap:** the separation between the highest occupied and lowest empty band anywhere along the path.
- **States near the Fermi level:** for those within 1 eV of E_F, we computed their Mulliken weight on
  the N atoms, to identify defect levels (`dopados/electronica_resumen.json`).
- **Odd electron counts:** structures with an odd number of electrons (graphitic N and N in pentagon)
  are treated without spin polarisation. Their "gap" separates fractionally occupied levels and is
  not comparable to that of the closed-shell structures.

---

## 10. Core-level shifts (XPS)

**Hole method (`tbkit.xps`, uncalibrated).**
- A +1 charge is placed on the core of the chosen atom, adding a potential V_B = −γ^h_AB on the other
  atoms to the SCC Hamiltonian.
- The core–valence constant J = ∂ε_valence/∂n_core is computed from the free GPAW atom (not fitted).
- The valence is allowed to relax self-consistently.
- The ionisation energy is I = E[hole] − E[ground]. It is split into an initial-state part
  (Σ_B V_B Δq_B with the ground-state charges) and a relaxation part (the rest).

**Settings.**
- Same model, k-mesh and kT as the relaxation.
- The hole SCC starts from the ground-state charges with mixing 0.1. With 0.3, the small-gap wire
  sloshed ~1 e for hundreds of iterations.

**References for the shifts.**
- Because the hole is repeated in every cell and the Ewald sum drops the G = 0 term, the absolute
  energy carries a constant that depends only on the cell size. Only shifts between cells of the
  same size are reported:
  - C 1s relative to the multiplicity-weighted mean of the pristine carbons (one site per orbit);
  - N 1s relative to graphitic N (g024 N24).
- **No N 1s calibration.** `xu_chn` has no N 1s calibration against ΔSCF. For other tbkit sets, the
  raw method gives r = 0.993 and RMS 1.16 eV for N 1s, and r = 0.95 and RMS 1.07 eV for C 1s. We
  therefore interpret the order and the separation between sites, not absolute values.
- **Binding-energy axis.** The XPS figure carries a top axis that adds one literature constant to
  the shifts: graphitic N = 401.1 eV and mean sp² C = 284.5 eV [8]. Nothing is fitted and no
  spectrum of our own is used. Values on that axis inherit the model's error (RMS ~1 eV,
  uncalibrated) and assume that graphitic N in the helix has the binding energy of N-doped
  graphene.

---

## 11. Validation against DFT

### 11.1 PBE single points on the tbkit geometries (L1 and L3)

**GPAW settings** [4]:
- LCAO with dzp basis, PBE [5], grid h = 0.2 Å.
- k = (1, 1, 4) and Fermi–Dirac occupations with 0.05 eV.
- Density convergence 10⁻⁵.
- Same cell as tbkit.
- One SCF with forces per structure, without relaxation.

Results (`../legion/helix480/compare.json` and `../legion/helix480_dopants/compare.json`):

| Structure | tbkit gap (eV) | PBE gap (eV) | PBE f_max near N (eV/Å) | PBE f_rms near / far (eV/Å) |
|---|---|---|---|---|
| pristine | 0.549 | 0.371 (0.338 on the Γ–Z path) | 1.55 (whole helix) | 0.78 (whole helix) |
| g024 | 0.337* | 0.018* | 1.56 | 0.79 / 0.77 |
| a031_h037 | 0.398 | 0.297 | 1.99 | 0.94 / 0.76 |
| p037_038 | 0.514 | 0.358 | **7.92** | 1.57 / 0.77 |
| q029_034_030 | 0.406* | 0.231* | 1.44 | 0.75 / 0.79 |
| g027 | — | 0.065* | 1.63 | 0.90 / 0.76 |
| a037_h031 | — | 0.296 | 1.75 | 0.93 / 0.76 |
| p026_113 | — | 0.314 | 4.67 | 1.62 / 0.76 |
| g017 | — | 0.010* | 1.72 | 0.90 / 0.76 |
| q028_027_023 | — | 0.060* | 1.52 | 0.73 / 0.78 |

\* Odd number of electrons (see Section 9).

For q029_034_030, the whole-helix f_max (3.23 eV/Å) lies far from the dopant; near N it is 1.44 eV/Å. tbkit gaps of the secondary sites were not computed (—).

**Interpretation.**
- **Force background:** for the pristine helix, PBE gives a uniform rms force of 0.78 eV/Å. This is
  the signature of the Xu lattice, 0.8 % shorter than PBE's (in graphene, a = 2.4556 Å vs 2.4745 Å;
  Section 11.4). Only forces that stand out above that background are interpreted.
- **g024 and q029_034_030:** forces near the dopant do not stand out above the background.
- **Amine:** slightly above it (Section 11.2).
- **Pyridinic:** above it by a factor of 5 (Section 11.3).
- **Order within a motif** (ΔE relative to the best tbkit site, tbkit / PBE):

  | Motif | Site | ΔE tbkit (eV) | ΔE PBE (eV) |
  |---|---|---|---|
  | graphitic N | g027 vs g024 | +0.060 | +0.038 |
  | amine | a037_h031 vs a031_h037 | +0.017 | +0.085 |
  | pyridinic | p026_113 vs p037_038 | +2.61 | +1.01 |
  | graphitic N | g017 vs g024 | +0.077 | −0.014 |
  | N in pentagon | q028_027_023 vs q029_034_030 | +0.99 | +0.97 |

  The order holds in all four motifs; the only inversion (g017 vs g024) is 14 meV, within the precision. N in pentagon has a strong site preference, reproduced quantitatively (0.99 vs 0.97 eV). For graphitic N and the amine, the differences are
  tens of meV with both methods. For the pyridinic motif the magnitude is not comparable: both sites
  were computed with the collapsed `xu_chn` divacancy, and the second also exceeds the force
  background (4.67 eV/Å).

### 11.2 Amine fragment

**Fragment construction.**
- The wall was cut around C31 along the bond graph: breadth-first search to 6 bonds, unwrapping the
  axial periodicity and with no contacts to other turns.
- Cut bonds were capped with H at 1.09 Å.
- With both methods, only atoms within 3 bonds of C31 or C37 were relaxed; the rest stayed fixed.

**Settings.**
- GPAW: as in 11.1, but non-periodic, with 6 Å of vacuum and density convergence 10⁻⁶.
- tbkit: `xu_chn` + SCC with kT = 0.05 eV.
- f_max of 0.03 eV/Å (GPAW) and 0.01 eV/Å (tbkit).
- Modes of the core by finite differences with δ = 0.01 Å.

**Geometry** (`fragmento_amina/comparacion.json`):

| | tbkit helix | tbkit fragment | PBE fragment |
|---|---|---|---|
| C31–N (Å) | 1.428 | 1.429 | 1.478 |
| C31–C37 (Å) | 1.610 | 1.620 | 1.707 |
| N–H (Å) | 1.037 | 1.037 | 1.040 |
| H–N–H (°) | 109.8 | 110.2 | 104.5 |
| C31–N–H (°) | 105.1 | 104.6 | 107.5 |
| N pyramidalisation (°) | 40.6 | 40.4 | 40.4 |

**Reading the geometry.**
- The fragment reproduces the tbkit helix geometry (differences ≤ 0.01 Å), so the cut introduces no
  artefacts.
- Against PBE, `xu_chn` makes the single C–N bond 0.05 Å short. This is the same systematic error
  measured in the 204-atom coil (0.054 Å) and for substitutional N in diamond.
- The strained sp³ C–C bond next to the group (C31–C37) comes out 0.09 Å shorter than in PBE.

**Local NH₂ modes:**

| Mode | tbkit (cm⁻¹) | PBE (cm⁻¹) | Difference |
|---|---|---|---|
| symmetric N–H stretch | 3302 | 3335 | −1.0 % |
| antisymmetric N–H stretch | 3374 | 3414 | −1.2 % |
| H–N–H scissor | 1448 | 1612 | −10.2 % |

The scissor error is the known weakness of the `xu_ch*` sets in bends. It was shown to come from the
minimal basis and not to be correctable by refitting (`../vib_refit_xu_chno.json`).

### 11.3 Pyridinic fragment and corrected geometry

**Fragment construction.**
- Breadth-first search from all four N at once, to 6 bonds.
- Outside atoms bonded to two or more fragment atoms were also added, to avoid H caps that clash with
  each other.
- Resulting fragment: C₈₂H₁₆N₄, with 31 free atoms (within 3 bonds of some N).
- Same settings as in 11.2.

**PBE forces on the tbkit geometry.** They are large: 8.0 eV/Å on N40, 4.9 eV/Å on C37 and
2.9 eV/Å on N33. They match L3. The tbkit forces at the same geometry are ≤ 0.34 eV/Å.

**Distances after relaxation** (Å):

| | tbkit helix | tbkit fragment | PBE fragment |
|---|---|---|---|
| N33···N40 | 1.97 | 1.94 | 2.64 |
| N31···N72 | 2.55 | 2.62 | 3.01 |
| N40–C37 | 1.90 | 1.84 | 2.21 |
| N40···N72 | 2.27 | 2.26 | 2.28 |

**Reading.** `xu_chn` collapses the N₄V₂ divacancy: it brings two pyridinic N to 1.97 Å and forms a
1.90 Å N–C contact. PBE reopens it, and the relaxation lowers the fragment energy by 2.55 eV. The
cause lies in the domain of the fit: the set never saw N···N pairs between 1.5 and 2.6 Å (the
sampled N–N range is 1.07–1.52 Å), precisely the distance of two facing pyridinic N.

**Corrected geometry.**
- The PBE displacements of the 31 free atoms (position in the PBE fragment minus position in the
  original fragment) were added to the helix positions: `estructuras/p037_038_pbe.extxyz`.
- Result: N33–N40 2.639 Å, N31–N72 3.015 Å, N40–C37 2.214 Å; minimum interatomic distance 1.336 Å.
- It is not a PBE minimum of the full helix, but it removes the collapse.
- The tbkit XPS was recomputed on this geometry (`fragmento_piridinico/xps_pbe.json`). The N 1s
  shifts change from −2.31/−1.83 eV to −2.24/−2.11 eV (N31/N40), and the pyridinic N remains the
  lowest N 1s binding energy of the four motifs.
- The pyridinic vibrational spectra were computed on the collapsed geometry. They are therefore shown
  marked (†) as a limitation of the model, not as a prediction.

### 11.4 Frequency calibration with the graphene G band

**Calculation.**
- Graphene in its two-atom primitive cell.
- Each method's equilibrium lattice parameter from a parabolic fit of the energy at 5 points (step
  0.01 Å).
- G mode (in-plane optical pair at Γ) by finite differences with δ = 0.005 Å.
- kT = 0.05 eV in both methods (the helix value).

**tbkit** (`xu_chn`, identical to Xu for carbon):
- a = 2.4556 Å.
- The G frequency converges with the k-mesh because of the Kohn anomaly: 1667.3 (24 × 24), 1683.8
  (48), 1685.8 (64), 1685.6 (96) and 1685.6 cm⁻¹ (128).
- We take ω_G = 1685.6 cm⁻¹.

**GPAW** (LCAO dzp, PBE, h 0.2 Å, 15 Å vacuum, point-group symmetry off because the displacements
break it):
- a = 2.4745 Å.
- ω_G = 1607.3/1598.7 cm⁻¹ with k = 36 × 36. The small splitting of the degenerate pair is
  numerical noise of the finite differences without symmetry.

**Scale factors** (`calibracion_G/calibracion_G.json`):
- Experiment/tbkit = 1582/1685.6 = **0.9385**, with the experimental ω_G = 1582 cm⁻¹ [6].
- PBE/tbkit = 0.954 (upper component) or 0.951 (mean of the pair). This matches the factor measured
  directly on the G modes of the 204-atom coil against GPAW (0.950). The agreement indicates that the
  factor depends on the model, not on the structure, and that it transfers to the curved network
  with pentagons and heptagons.

**Use.**
- The factor 0.9385 is shown as a secondary axis in the figures.
- Frequencies, spectra and data files are always given unscaled.
- It is not applied to the N–H region (> 3000 cm⁻¹), whose error is different (Section 11.2).

### 11.5 ΔSCF XPS (L4, complete) and static Raman (L5)

**L4: GPAW ΔSCF XPS** (`../legion/helix480_xps`).
- Ten 1s holes, with full core-hole setups and no added charge (the setup already carries the +1).
- LCAO dzp, PBE, h 0.2 Å, k (1, 1, 2), Fermi–Dirac 0.05 eV, on the same five structures. The
  pyridinic structure uses the corrected geometry of 11.3.
- N 1s sites: g024 N24 (reference), amine N480, q029 N33 and pyridinic N31 and N40.
- **N 1s result (complete).** GPAW shifts relative to g024 N24: amine −0.51, N in pentagon −0.22,
  pyridinic N31 −2.52 and N40 −2.57 eV. Against tbkit: r = 0.95 and RMS 0.40 eV over 4 sites. The
  pyridinic separation is confirmed; the order of amine and N in pentagon, which differ by 0.3 eV,
  is inverted in tbkit.
- **C 1s result (complete).** Relative to pristine C2: q029 C29 +1.99, amine C31 +1.03, pyridinic
  C27 −0.38 and pristine C38 −0.75 eV. Against tbkit: r = 0.96 and RMS 0.66 eV; the sp³ C order
  holds and tbkit compresses the scale (sp³ C shifts are 1.6–2.5 times larger in PBE).
- C 1s sites: pristine C2 (reference) and C38, q029 C29 (sp³), amine C31 and pyridinic C27.

**L5: GPAW finite-field static Raman** (`../legion/helix480_raman`).
- Up to three modes per dopant: the strongest local one, the strongest overall and one weak control.
  The pyridinic structure is not computed: its modes come from the collapsed geometry (11.3).
- For each mode, the in-plane ∂α/∂Q (xx, yy, xy) is computed with ±s·L_k (the atom that moves most is
  displaced 0.01 Å) and fields of 0.005 V/Å.
- Fermi–Dirac 0.01 eV and k (1, 1, 2).
- It is compared with the tbkit static (ω = 0) ∂α/∂Q on the same modes and displacements. GPAW does
  not give the resonance, so this comparison validates the order of the activities, not the resonant
  intensities.
- **First mode (amine, mode 1259, 1537 cm⁻¹).** The tbkit static ∂α/∂Q prepared for L5
  (independent particles, no local fields) does not match GPAW: activity 0.30 of GPAW's and
  opposite signs in yy and xy. The diagnosis (`scripts/l5_campo_tbkit.py`,
  `l5_campo/amina_a031_h037_1259.json`) shows the cause is the missing screening:
  - In-plane α: independent particles ~5900–6300 Å³; tbkit by finite field with self-consistent
    charges 1258 Å³; GPAW 1139 Å³.
  - The unscreened ∂α/∂Q is unstable: −730/−933/+362 at these geometries vs −3.8/+14.8/−5.4 with the
    displacement of modes.json.
  - Screened ∂α/∂Q (xx, yy, xy): −57/−57/−5 vs GPAW −19/−23/+6.5. The dominant components have the
    right sign but are ~2.7 times larger; the activity, ~6.6 times.
  - Consequence: the resonant Raman intensities (independent-particle periodic response, no local
    fields) are not validated in the plane perpendicular to the axis. IR does not have this
    problem: its Born charges come from finite field with self-consistent charges (§7).
- **Second mode (graphitic N, mode 955, 1208 cm⁻¹).** Unscreened, tbkit gives ∂α/∂Q 50 times
  GPAW's (−1206/−1120/+188 vs −24/−26/+3), with the helix nearly metallic (PBE gap 0.018 eV).
  Screened: −57/−51/+0.2, and in-plane α 1265–1318 Å³ vs GPAW's 1147–1161 Å³. With both modes, the
  screened tbkit ∂α/∂Q has GPAW's sign in the dominant components and a size 2.2–2.7 times larger
  (activity 4.7–6.6 times). That the factor is similar in both modes suggests a scale error rather
  than an order error; two modes are not enough to claim it.
- **Third mode (N in pentagon, mode 1252, 1538 cm⁻¹): the sign test.** GPAW gives the opposite sign
  to the other two modes (+23.5/+36.4/−3.9). Screened tbkit reproduces it (+32/+28/−4.7), with an
  activity equal to GPAW's (ratio 0.97). Unscreened it gave +806/+1713/−236. **Round 1,
  conclusion:** screened, tbkit gets the sign of the dominant components right in all 3 modes; the
  size ranges from 1 to 2.7 times GPAW's (activity 1 to 6.6 times). The factor is not uniform, so a
  single scale cannot be used. Blind predictions for Round 2 are in `l5_campo/`, fixed before GPAW
  computes them.
- **Round 2, first mode (amine, mode 1388, 1681 cm⁻¹; the strongest in tbkit's resonant Raman).**
  The blind prediction fails: screened tbkit −86.5/−83.0/−13.9, GPAW −1.0/−1.3/+0.4 (unscreened,
  −726/−927/+359). In the plane, PBE makes this mode almost inactive in the static limit and tbkit
  does not. Since GPAW does not give the component along the axis (zz), it is unknown whether
  tbkit's resonant activity for this mode comes from there. Reading: tbkit's screening (charges
  only; intra-atomic dipoles are not screened in periodic systems) is not enough for in-plane
  intensities.
- **Round 2, second mode (graphitic N, mode 1252, 1540 cm⁻¹).** The blind prediction gets the sign
  right: screened tbkit +52.0/+60.6/+7.8, GPAW +34.4/+35.1/+0.2 (unscreened, +983/+894/−125); size
  1.5–1.7 times. It also reproduces the sign change from mode 955 of the same dopant (−57/−51 →
  +52/+61; GPAW −24/−26 → +34/+35). Balance over the 5 modes with GPAW: right sign in 4, factor
  1–2.7 in the active ones, and one mode (amine 1388) that tbkit makes active and PBE inactive.
- **Open boundaries (`tbkit.dipoles.polarizability_wire`, `scripts/l5_hilo_tbkit.py`, `l5_hilo/`).**
  The finite-field α of the previous points used the periodic SCC, whose Ewald γ treats the vacuum
  around the helix as a supercell: in a transverse field each helix feels the induced dipoles of
  its images, ~44 Å away (tinfoil boundary). It was repeated with each interaction summed only over
  the images along the axis (`dipoles.wire_kernel`; the line-charge tail, the same for every pair,
  is subtracted and no neutral change feels it), in two variants: charges only, and full (charges,
  intra-atomic dipoles and extra polarisability, screened among themselves). The kernel is
  converged in the images (300 vs 600: 10⁻⁶ relative); a molecule in a long cell gives its finite
  α and the result does not depend on the vacuum (tbkit tests). k = 2 along the axis, kT 0.05 eV,
  field 0.005 V/Å.
  - In-plane α: 790–816 Å³ (charges) and 840–875 Å³ (full), vs 1258–1340 Å³ in the box and
    1139–1205 Å³ from GPAW. The box inflated α by ~60 % and ∂α/∂Q by ~2.8 times, nearly the same in
    every mode.
  - ∂α/∂Q (xx/yy/xy, Å²/amu^½):

  | Mode | tbkit, open boundaries (full) | tbkit, 3D box | GPAW |
  |---|---|---|---|
  | amine 1259 | −20.7/−20.0/−2.0 | −57/−57/−5 | −19.0/−23.1/+6.5 |
  | amine 1388 | −32.1/−29.3/−5.1 | −86.5/−83.0/−13.9 | −1.0/−1.3/+0.4 |
  | graphitic 955 | −21.0/−17.9/+0.2 | −57/−51/+0.2 | −24.2/−25.5/+2.6 |
  | graphitic 1252 | +19.1/+21.0/+2.8 | +52.0/+60.6/+7.8 | +34.4/+35.1/+0.2 |
  | pentagon 1252 | +11.3/+9.6/−1.8 | +32/+28/−4.7 | +23.5/+36.4/−3.9 |
  | pentagon 1378 | +15.7/+16.2/+6.0 | +42.9/+47.8/+16.8 | +9.2/+3.0/−0.0 with ±s (§11.6) |
  - Intra-atomic dipoles and the extra polarisability change ∂α/∂Q by less than 2 %.
  - **Conclusion.** The 1–2.7-fold excess of the previous rounds was the supercell. With open
    boundaries the size is 0.35–1.0 times GPAW's (amine 1259 0.97, graphitic 955 0.78, graphitic
    1252 0.58, pentagon 1252 0.35) with the right sign in all 4 active modes. Amine 1388 still fails
    (−32/−29 vs −1.0/−1.3), so it is neither the box nor the screening. That mode does not move
    the amine: its weight within 10 Å of N is 0.00 (participation ~76 atoms, 69 % on the opposite
    side of the helix); it is a carbon-network mode. The cause is still unidentified. The
    open-boundary blind prediction for pentagon 1378 is fixed in the table before GPAW computes it.
  - The resonant Raman of Section 4 still uses the independent-particle periodic α; an
    open-boundary resonant version does not exist in tbkit yet.
- **Electronic smearing (`scripts/l5_kt_tbkit.py`, `l5_hilo/kt/`,
  `l5_hilo/pruebas_amina_1388/`).** Everything above used kT 0.05 eV, the study's; GPAW uses 0.01.
  tbkit's gaps of the doped helices are 0.34–0.41 eV, and in graphitic and pentagon N the N level
  lies within 0.02 eV of E_F, so thermal occupation enters the response. With kT 0.01 (open
  boundaries, charges):

  | Mode | tbkit kT 0.01 | GPAW | A_tbkit/A_GPAW |
  |---|---|---|---|
  | amine 1259 | −9.4/−10.8/+2.7 | −19.0/−23.1/+6.5 | 0.22 |
  | amine 1388 | −2.1/−2.1/+0.1 | −1.0/−1.3/+0.4 | inactive in both |
  | graphitic 955 | −17.2/−15.7/−0.4 | −24.2/−25.5/+2.6 | 0.43 |
  | graphitic 1252 | +15.6/+16.3/+1.1 | +34.4/+35.1/+0.2 | 0.21 |
  | pentagon 1252 | +16.5/+22.8/−1.4 | +23.5/+36.4/−3.9 | 0.42 |

  - The amine 1388 failure was the smearing: the same displacement on the pristine helix gives
    −26/−27 with kT 0.05 and −2.1/−2.2 with 0.01. The k mesh plays no role (k = 4 equals k = 2:
    flat bands along the axis).
  - With kT 0.01 the sign is right in all 4 active modes, the inactive mode comes out inactive,
    and the size is uniformly low (amplitude 0.45–0.65 times GPAW's), consistent with an in-plane
    α ~35 % smaller (750 vs 1150 Å³): a scale defect of the minimal basis, not of order. It is not
    rescaled (tbkit rule).
  - IR with kT 0.01 (`ir_hilo/*_kt0.01.json`): the total changes by −1 % to +15 % and the shape is
    kept (r 0.96–0.98). Smearing matters for the Raman response, hardly at all for IR.
  - Phase-3 criteria and blind predictions fixed before GPAW:
    `validation/legion/helix480_raman/CRITERIOS_F3.md` (pentagon 1378 with kT 0.01:
    +34.1/+21.3/+12.1; Round 3 in `prediccion_ronda3.json`).

### 11.6 Phase 3: error bars of the reference, fragments and blind test

Criteria, sets and predictions were fixed before each GPAW calculation
(`validation/legion/helix480_raman/CRITERIOS_F3.md`, 21 Dec, with dated annexes; predictions carry
the SHA-256 of every geometry). The model was not changed at any point. All GPAW numbers in this
section were recomputed here from the dipoles uploaded by the Legion workstation.

**Criteria.** On the static in-plane ∂α/∂Q (open boundaries, charges only, kT 0.01 eV, k = 2), with
the activity A = xx² + yy² + 2·xy²; a mode is active if its GPAW A is at least 0.05 times the
largest GPAW A of its set. (1) Right sign of the components of active modes. (2) tbkit A within a
factor 2 of GPAW's for active modes. (3) No spurious bands: no mode inactive in GPAW with an
active-mode tbkit A. Development set: the five modes of §11.5 (amine 1259 and 1388, graphitic 955
and 1252, pentagon 1252). Blind test set: pentagon 1378 and Round 3 (amine 1143, graphitic 0976,
pentagon 1325).

**Development.** Criterion 1: met (4 of 4 active modes). Criterion 2: fails (tbkit A between 0.21
and 0.43 times GPAW's, uniformly low). Criterion 3: met (amine 1388 is inactive in both codes at
kT 0.01).

**Blind test** (dα/dQ xx/yy/xy, Å²/amu^½):

| Mode | GPAW | tbkit | A GPAW | A tbkit |
|---|---|---|---|---|
| amine 1143 (1386 cm⁻¹) | +0.11/+1.10/−0.14 | +0.25/+0.00/−0.19 | 1.3 | 0.13 |
| graphitic 0976 (1241 cm⁻¹) | +1.82/+2.22/+1.96 | +3.78/+3.26/+1.63 | 15.9 | 30.2 |
| pentagon 1325 (1628 cm⁻¹) | −2.16/+5.23/−1.63 | −0.88/−3.28/−0.99 | 37.3 | 13.5 |
| pentagon 1378 (1681 cm⁻¹), ±s | +9.18/+3.04/−0.01 | +34.1/+21.4/+12.1 | 93 | 1905 |

- All four modes turned out weak in GPAW (A between 0.1 and 2 % of the active development modes,
  ~1000–2400). No mode of the test set is active, so **criteria 1 and 2 were not evaluated blind**;
  this is a design flaw (the three Round 3 modes were chosen as weak controls and 1378 turned out
  weak), stated here. The test informs criterion 3 and the signs of weak modes.
- Graphitic 0976: all three signs right and A within the factor 2 (1.9). Pentagon 1325: yy, the
  dominant component, has the wrong sign. Amine 1143: within the noise.
- Pentagon 1378: with ±s, tbkit ×20 (spurious band); checked not to depend on the step (below).

**Linearity of the reference (F3-1, pentagon 1378).** With half the field (0.0025 V/Å), α(+s)
changes by ≤ 0.08 %: the response is linear in the field. The doubled step (±2s, s = 0.183
amu^½·Å) gave a very different α at +2s (xx +39, yy −26 Å³), first read as nonlinearity in Q. The
Maxwell check rules this out: ∂μ_y/∂E_x and ∂μ_x/∂E_y must agree, and they do to ≤ 0.06 Å³ at every
amine and graphitic geometry and to −0.5 Å³ (systematic, proportional to the field) at the pentagon
ones, but at +2s they differ by −68 Å³. All four elements of α at +2s deviate together, as if one
The cause, found in the GPAW logs, is a bug in the script of that variant (`gpaw_alpha_f3.py`): the
x- and y-field SCF runs of +2s were computed at the −2s geometry (every atomic position in their
logs is the −2s one, and so is their energy), so α(+2s) mixed the zero-field dipole of +2s with the
field dipoles of −2s. The script is fixed; −2s is valid. Without +2s, α at −2s, −s and +s is
nearly linear: **there is no evidence of nonlinearity**, and the spin-paired verdict on 1378 is the
±s one (tbkit ×20). tbkit, at the same geometries, is linear (A = 1884, 1905 and 1956 with ±s/2,
±s and ±2s, `scripts/l5_escala_tbkit.py`). Since then, every GPAW geometry passes the Maxwell
check before entering a derivative (deviation > 1 Å³ from its mode's value: invalid).

**Levels near E_F.** Valence electrons: 1928 in the amine (even), 1921 in the graphitic and 1917 in
the pentagon helix (odd). At kz = 1/4, GPAW's k point (tbkit used kz = 0 and 1/2; with GPAW's k
points dα/dQ of 1378 and 1252 does not change, `l5_hilo/kmp/`), ε − E_F at +s/−s:

| Band | tbkit 1378 | GPAW 1378 | tbkit 1252 |
|---|---|---|---|
| 957 | −0.455/−0.495 | −0.368/−0.389 | −0.476/−0.485 |
| 958 (half-filled) | 0/0 | 0/0 | 0/0 |
| 959 | +0.075/+0.091 | +0.123/+0.128 | +0.082/+0.085 |
| 960 | +0.106/+0.111 | +0.136/+0.149 | +0.106/+0.111 |

- tbkit's 958→959 gap is 0.6 times GPAW's, and mode 1378 moves it by 0.016 eV in tbkit against
  0.005 eV in GPAW.
- In graphitic 0976 the half-filled level is the only one within ±0.15 eV of E_F; in pentagon 1325
  level 959 lies at +0.084 eV, as in 1378 (`l5_hilo/niveles/`). The failures of the test fall on the
  system with an empty level less than 0.1 eV above the half-filled one, not on any odd system.

**Fragments and a second code** (`validation/legion/fragmentos_alpha/TABLA_CORONENO.md`).
Coronene, G mode (dα/dQ xx + yy relative to GPAW FD with h 0.18 Å):
- GPAW FD converged: h 0.15 changes α and dα/dQ by < 0.1 %.
- GPAW LCAO dzp (the L5 basis): 0.97 in the plane; in-plane α −8 %; α_zz −36 %; out of the plane,
  dα/dQ_zz of the breathing mode −66 %.
- Quantum ESPRESSO (PBE, SSSP, sawtooth field with dipole correction): cutoff converged (60 vs
  80 Ry, ≤ 3 %); box not converged: 0.82 in GPAW's box and 0.89 with 8 Å more vacuum, towards FD.
  Not extrapolated (two sizes).
- tbkit: 1.28 for G, 0.97 for the breathing mode, in-plane α +1.4 %. In a closed graphenic fragment
  tbkit is fine; what fails in the helix belongs to the doped helix.
- dzp bias in the helix: the ring normals give ⟨n_z²⟩ = 0.52, so each xx/yy component carries ~24 %
  of local out-of-plane response. Order of magnitude: the dzp reference underestimates in-plane α by
  ~15 % and A by ~30 %, depending on the mode. The corrected reference would be larger: in the
  development set tbkit would be even lower, and the failure of criterion 2 is, if anything, more
  severe.

**Spin.** Without spin polarisation the pentagon helix keeps a half-filled level,
which is not the ground state of a radical. GPAW with free spin on 1378 (±s and ±s/2, 12 SCF,
`cola_espin.sh` and `cola_espin_mitad.sh`); criteria fixed beforehand in `CRITERIOS_ESPIN.md`: the
spin state counts if M ≥ 0.1 μB and the extrapolated energy drops by more than 1 meV at ±s; its A is
used only if dα/dQ with ±s/2 and ±s agree, comparing only components above 3σ of numerical noise
(σ of α per geometry 0.15 Å³, from the Maxwell check; fixed before the ±s/2 result). ±s done
(6 SCF): M = 0.9998 μB in all; energy −47.1 (+s) and −46.9 meV (−s) relative to spin-paired: the
spin state is the ground state. The half-filled level splits into 958↑ −0.09 and 958↓ +0.09 eV; the
empty group stays at +0.11-0.22 eV, so the small denominators are softened, not removed. dα/dQ =
+2.13/+1.05/+0.36 (3.7σ, 1.8σ, 0.6σ), A = 5.9 against 93 spin-paired. The ±s/2 run was stopped
unfinished (decision of the author, 1 Jan): with half the signal no component would exceed 3σ and
the linearity criterion would be indeterminate by construction. As fixed beforehand, linearity with
spin remains unchecked and A = 5.9 ± 1.5 (propagated σ) is reported as a bound and does not enter
criterion 3. The verdict on 1378 does not depend on it: revising it would need a spin A of 957.

**Figures** (`scripts/figura_fase3.py`): `figuras/fase3_activity_en.png` (tbkit A vs GPAW A,
development and test) and `figuras/fase3_alpha_q_en.png` (α(Q) of 1378 in both codes; GPAW's
+2s marked invalid); Spanish
versions `fase3_actividad.png` and `fase3_alfa_q.png`.

**Not computed.** A Round 4 with active modes and a +16 Å QE box were prepared and withdrawn (use of
the Legion workstation limited to what is essential). Round 4 would also have used the xu_chn
pyridinic geometries with the collapsed divacancy (§11.3), where agreement would say nothing about
the real pyridinic site.

---

## 12. Errors and limitations of the model

| Quantity | `xu_chn` error | Source |
|---|---|---|
| Carbon lattice parameter | −0.8 % vs PBE-dzp | 11.4; PBE force background of 0.78 eV/Å at the tbkit geometry |
| C–C frequencies (G band) | +6.5 % vs experiment, +4.9 % vs PBE | 11.4 |
| Single C–N bond | −0.05 Å | 11.2; 204-atom coil |
| H–N–H bend | −10 % | 11.2 |
| N–H stretches | −1 % | 11.2 |
| N₄V₂ divacancy | collapsed (N···N 1.97 Å vs 2.64 Å in PBE) | 11.3 |
| Gap | +0.18 eV vs PBE (pristine) | 11.1 |
| N 1s | RMS 0.40 eV vs ΔSCF; separations < 0.5 eV not resolved | 11.5 |
| C 1s | scale compressed 1.6–2.5× for sp³ C vs ΔSCF (RMS 0.66 eV) | 11.5 |
| In-plane static α (open boundaries) | −26 % vs GPAW | 11.5 |
| In-plane static ∂α/∂Q (open boundaries, kT 0.01) | A 0.21–0.43× GPAW in development (criterion 2 fails), right sign in 4 of 4 active modes; blind: spurious band on pentagon 1378 (×20) | 11.5, 11.6 |
| Levels above a half-filled one (pentagon) | first empty level at 0.075 eV vs 0.123 in PBE, 3× more sensitive to the mode | 11.6 |

**Other approximations.**
- **Fixed period:** without van der Waals, c is not optimised.
- **Embedded Hessian:** force constants more than 6 Å from the dopant are the pristine ones.
- **Raman:** only a subset of modes in the doped structures (Section 6.2).
- **Resonances:** evaluated with the model's transition energies.
- **Odd electron counts:** no spin polarisation in tbkit; GPAW with spin only for pentagon 1378, ±s (§11.6).

None of these errors was corrected by refitting the model to the helix: the parameters are those of
the published tbkit set, and each error is stated next to the result it affects.

---

## 13. Presentation of the spectra

- **Raman:** Lorentzians with FWHM 12 cm⁻¹ in the comparison figure (10 and 60 cm⁻¹ in the
  mode-origin figure), on a 1 cm⁻¹ grid from 900 to 1900 cm⁻¹.
- **IR:** FWHM 10 cm⁻¹ from 50 to 3500 cm⁻¹, in km/mol per cm⁻¹.
- **Common scale:** within each panel, all curves share the pristine scale (its maximum = 1), so
  that changes in absolute intensity are visible.
- **Files:** `dopados/spectra_broadened.csv` (unnormalised curves) and `dopados/spectra_lines.csv`
  (unbroadened lines) allow the figures to be redrawn with any program.

---

## 14. Software

- **tbkit 0.1.0:** this repository, `packages/tbkit`.
- **ASE 3.29.0** [7], **NumPy 2.4.6** and **SciPy 1.17.1**.
- **GPAW 26.11.0** [4] for the fragments and graphene. For the Legion calculations, the version is
  recorded in the header of each output file.
- **nanocarbon_lab:** candidate construction.
- **Reproducibility:** every step is resumable and writes its result to a file. The exact scripts
  that produced each number are in `scripts/`.

---

## References

1. C. H. Xu, C. Z. Wang, C. T. Chan, K. M. Ho, *J. Phys.: Condens. Matter* **4**, 6047 (1992).
2. M. Elstner *et al.*, *Phys. Rev. B* **58**, 7260 (1998).
3. A. Gillet, M. Giantomassi, X. Gonze, *Phys. Rev. B* **88**, 094305 (2013).
4. J. J. Mortensen *et al.*, *J. Chem. Phys.* **160**, 092503 (2024); A. H. Larsen *et al.*,
   *Phys. Rev. B* **80**, 195112 (2009) (LCAO).
5. J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
6. A. C. Ferrari *et al.*, *Phys. Rev. Lett.* **97**, 187401 (2006).
7. A. H. Larsen *et al.*, *J. Phys.: Condens. Matter* **29**, 273002 (2017).
8. T. Susi, T. Pichler, P. Ayala, *Beilstein J. Nanotechnol.* **6**, 177 (2015).
