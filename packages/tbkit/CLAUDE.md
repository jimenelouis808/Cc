# CLAUDE.md — tbkit

Parametrisable tight binding for nanocarbons. The fourth package of the
workspace; see the root `CLAUDE.md` for the rule that matters most: tbkit
imports none of the other packages (structures come in as files).

## Layout
```
tbkit/
├── params.py         # TBModel, distance laws, built-in sets (π Hückel, Xu sp3 carbon)
├── basis.py          # orbital index map
├── slater_koster.py  # s/p two-centre blocks; local "pi" orbital
├── hamiltonian.py    # System: bonds, H(k), S(k)
├── kpoints.py        # Γ, meshes, band paths
├── solver.py         # eigenstates, Fermi level, Solution (spin-resolved)
├── analysis.py       # P, Mulliken/Löwdin, bond orders, DOS/PDOS, bands, cube files
├── environment.py    # environment-dependent TB (Tang 1996): screening, scaled distances
├── scc.py            # self-consistent charges (finite, or periodic through ewald.py)
├── ewald.py          # periodic γ: Ewald for 1/r and 1/r³, short-range rest
├── hubbard.py        # mean-field Hubbard, magnetisation vs energy/field/doping
├── spin.py           # spin-polarised SCC (spin-DFTB): shell moments, W, fixed or free M, forces
├── xps.py            # XPS shifts: core hole inside the SCC (or Z+1); C/N/O 1s, Se 3d; calibration
├── skf.py            # DFTB .skf reader (simple format)
├── fit.py            # least-squares fitting (with a before/after report), GPAW log reader
├── repulsive.py      # pair / embedded repulsion, .skf spline
├── forces.py         # Mermin free energy, Hellmann-Feynman forces
├── calculator.py     # ASE calculator (relax, ase.vibrations)
├── tasks.py          # levels, dos, bands, hubbard, relax, phonons as functions
├── optics.py         # polarizability: sum over states, SCC linear response, ε∞
├── dipoles.py        # intra-atomic s-p dipoles: position operator, multipole screening
├── infrared.py       # IR: model dipole (SCC charges + intra-atomic dipoles), Born charges
├── modes.py          # mode analysis: participation, cylindrical character, symmetry, VDOS
├── sites.py          # rings (closing in space), heteroatom groups, projected frequency of a mode
├── screw.py          # n-fold screw of a wire (find, symmetrize, FixScrew); Hessian from one atom per orbit
├── phonopy_bridge.py # phonopy with the model's forces: dispersion, DOS, Γ irreps, thermodynamics
├── hybrid.py         # geometry/modes from any ASE calculator (MACE, DFT), α/μ from TB
├── delta.py          # linear SOAP Δ correction on a TB set (dscribe, optional): measured, not adopted
├── graphene.py       # graphene G / 2D / 2D' by (double) resonance, phonons in the whole BZ
├── raman.py          # non-resonant Raman on the model's own Γ phonons
├── resonance.py      # resonant Raman: ∂α(ω_L + iη)/∂Q, excitation profiles
├── record.py         # reproducible records, `tbkit run simulation.json`, replay
├── qe.py             # Quantum ESPRESSO Γ modes (dynmat/matdyn) for Raman with QE phonons
├── references.py     # DFT reference sets (JSON): GPAW levels, energies, forces, frequencies
├── recipes/          # reproducible fits: xu_family (machinery), xu_chn, xu_chno; GPAW references
│                     #   frequency_scaling: one scale factor per set against GPAW
│                     #   crystal_validation + run_crystals.sh: the sets in crystals vs GPAW (resumable)
│                     #   nanocoil: the 204-atom 5-7 coil, TB and GPAW stages (resumable)
│                     #   site_screening: substitutional dopant sites, TB ranking, top-N for DFT
│                     #   delta_fit: fit and cross-validate a Δ correction (writes to a workdir only)
│                     #   validation_report: writes docs/VALIDACION.md from validation/ and parameters/
│                     #   validation_figures: docs/GRAFICOS.md + docs/figuras (bands as lines, every GPAW check)
│                     #   band_validation: graphene and 5 tubes, every model vs GPAW PW bands (+ dzp)
│                     #   band_fit: electronic-only C set (c_bandas) fitted to those bands
│                     #   interlayer: GPAW PBE (+D3 apart) bilayers, graphite, ABC, sliding (resumable)
│                     #   interlayer_fit: c_capas (bands) and xu_capas (energies) with far hopping + dispersion
│                     #   spin_constants: W of each element from GPAW's atom (never fitted)
│                     #   spin_validation: spin SCC vs spin GPAW (ribbons, flakes, H/graphene, O2, CH2); fit of λ
│                     #   xtb_comparison: the sets vs GFN1/GFN2-xTB (tblite, optional) on the same GPAW data
│                     #   core_constants: core-valence J per element (GPAW atom, never fitted)
│                     #   xps_validation: hole/Z+1 shifts vs GPAW ΔSCF (core-hole setups it makes)
│                     #   coil_xps: C 1s/N 1s of the 204-atom coils by site class, GPAW ΔSCF inputs
│                     #   coil_raman_check: GPAW finite-field static dα/dQ (x, y) along chosen
│                     #     coil modes against doped_raman's resonant tensors (activity order only)
│                     #   coil_spectra: doped_raman's line lists -> validation/coil204_spectra_tb.json
│                     #     (summary with the first build's definitions, and the change from it)
│                     #   coil_figures: article figures of the coil (rings by size, XPS site map,
│                     #     mode amplitudes/arrows) from validation/ (+ out/doped_raman Hessians)
│                     #   helix_study: the article's 480-atom armchair helix (isolated 5/7, turns
│                     #     3.405 Å apart), xu_chn+SCC, relaxed and Hessian under its C10 screw
│                     #   pipeline: a recipe of one's own (structure + model + tasks), from «Nueva receta…»
│                     #   study: any set of systems (0D-3D), changes embedded in their host: modes,
│                     #     resonant Raman, IR, report, DFT request of the modes that matter
│                     #   coil_study: one file → study in one command (prepare/align the wire,
│                     #     relax, electronic, Born by field, Hessian and Raman in N processes)
├── parameters/       # built-in parameter sets (JSON, every number with unit and source)
├── cli.py            # `tbkit` console script
├── structure_io.py   # reading/writing structures: .xtl, periodic axes from bonds, cells by hand
├── dft_exchange.py   # DFT requests/results (nanocarbon-dft/1) run by carbonforge; tbkit vs DFT
├── majorana/         # tbkit-majorana: carbon wires on Ising superconductors (docs/MAJORANA.md)
├── gui/              # tbkit-gui (PySide6 + pyvista, extra `gui`): actions (no Qt), jobs (child
│                     #   process, no Qt), resources (CPU/RAM/GPU), worker, viewer, app
docs/                 # GUIA_USUARIO, METODOS, VALIDACION (generated: never edit by hand)
```

## Guardrails (do not weaken)
- Units: eV and Å everywhere. `.skf` values are converted from Hartree/Bohr on
  reading; nothing downstream sees atomic units.
- A π model uses the local `"pi"` orbital with no angular factor. A Cartesian
  `pz` with Slater-Koster angles loses the axial bonds of a nanotube (every
  atom ends with two bonds): that bug existed once and `test_zigzag_nanotubes`
  guards it.
- Parameters live in `parameters/*.json`, never inside functions. Every
  number has a unit and a source; every file its reference, system and
  validity (`test_reproducibility.py` enforces it). A fitted set is returned
  and saved as a new file, never written over a built-in one, and the fit
  reports each change (before -> after) and the metrics that moved.
- H = H† and S > 0 are checked on every build/diagonalisation, never assumed.
- Forces are derivatives of the Mermin free energy (band - TS + repulsion
  [+ SCC]); every force path is tested against finite differences of the
  energy. Laws that enter forces must be smooth: use `Tail` cutoffs.
- SCC forces need tightly converged charges (Anderson mixing, tol 1e-10 in
  the calculator); a loose tolerance shows up as a force error, not a crash.
- Validation against experiment states the model's error; do not retune a
  built-in set to hit a number.
- Resonant Raman (`resonance.py`) needs η > 0; its static, below-gap limit
  must equal the non-resonant result (tested). Resonance energies are the
  model's (small TB/KS gaps): never present them as optical energies.
- `resonant_raman(select=...)` differentiates α along each mode: same tensor as the
  per-atom derivative (tested, benzene and diamond, δ = 0.002 Å). Its finite-difference
  error is larger at the same δ (every atom of the mode moves): keep δ ≤ 0.005 Å.
  The per-mode cache is tied to lasers, η, k mesh, kT and model; a mismatch refuses.
- Raman is non-resonant: refuse gapless systems (any fractionally occupied
  state means no gap: `Solution.gap()`), open shells and lasers near the gap.
  Selection rules (diamond T2g, C60 2Ag+8Hg) are the first check of any
  change to optics or phonons. Finite polarizabilities default to the
  screened SCC linear response; the finite-field version is its test.
- In pair sums over states (χ, α), count each unordered pair once: with
  smearing a state can be both "occupied" and "empty" (the bug of a 20 %
  overcount that the linear-response = sum-over-states test caught).
- Published `.skf` sets are never bundled (their licences); tests generate
  synthetic files in the documented format.
- Periodic SCC sums γ over images (`ewald.py`, Elstner 1998): Ewald for C/r,
  a second Ewald for the Klopman-Ohno r⁻³ asymptote (its divergent G = 0
  constant dropped, stated), the r⁻⁵ rest in real space with a smooth taper.
  Checks: NaCl Madelung constant, a molecule in a large box equals the finite
  result, forces against finite differences (h-BN). Summing the r⁻³ tail in
  real space oscillated by 10⁻² eV: do not go back to it. Vacuum directions
  of slabs (and of a molecule in a 3D box) are a supercell; a wire's are not: `scc.boundary`
  sums its γ along the axis only (`ewald.wire_gamma`, line-charge tail subtracted), so ground
  state, forces, phonons, Born charges, XPS holes and α of a wire never see image wires beside
  it. A declared periodic axis no bond crosses with ≥ 5 Å of vacuum counts as open (the boxed
  ribbon of `test_progress` must equal the ribbon). `atoms.info["scc_boundary"] = "supercell"`
  restores the old Ewald box; results computed before dic-2026 used it (the helix's box Born
  charges were 1.8× too large in IR intensity, same shape). SCC linear-response α of crystals
  (`optics.polarizability_periodic_screened`, q → 0, charge local fields through
  the Ewald γ without G = 0): a molecule in a box must give the finite α with its
  Lorentz field, α/(1 - 4πα/3V), and pristine h-BN exactly the unscreened α
  (C3 sites carry no induced charge; both tested). Dipole channels are not
  screened in crystals yet. Raman of crystals uses it only with screening="scc".
- The sets were fitted on molecules; crystals are an extrapolation, measured in
  `recipes/crystal_validation.py` (13 crystals, GPAW with the model's k mesh
  and smearing; `validation/crystals_tb_vs_gpaw.json`) and stated in each set's
  `validity` through the recipe's `crystal_notes` (a test compares file and
  recipe: edit the recipe, never the JSON by hand). Scale errors by the set's
  own molecular error measured the same way, not by a pooled RMS. Strained
  GPAW cells keep the relaxed cell's grid (`gpaw_factory(grid_of=...)`):
  GPAW rounds gpts to multiples of 4 and a 2 % strain changed them (~1 eV).
  The GPAW stage is resumable (one file per point, BFGS trajectory and
  Hessian); relaunch `run_crystals.sh` after a restart, never start over.
- Environment-dependent TB (`environment.py`, Tang et al. 1996): `TBModel.environment`
  builds H, on-site and repulsion; forces carry the chain rule through screening atoms and
  coordinations (tested against finite differences). The published parameters
  (`tang1996_published.json`) do not give the paper's diamond with any cutoff tried: test
  use only, never ship them as a usable set. The paper's PDF is not versioned (journal).
  The usable set is `tang_carbon` (`recipes/tang_fit.py`): published electronic part,
  Δe scale, cutoff and repulsion fitted to `gpaw_carbon_env.json` with amorphous 3.2 and
  Stone-Wales held out. Refit by rerunning the recipe; do not tune it to one structure.
- `TBModel.scc` says which ground state the parameters were made for: True
  for `.skf` sets, `xu_chn` and `xu_chno`, False for Xu and π. Calculators, tasks and
  the linear-response α follow it unless told otherwise; a set fitted with
  SCC must not be run without it (and vice versa) by default.
- `.skf` heteronuclear convention: `A-B.skf` Hsp0 = <s_A|H|p_B>, verified
  against DFTB+'s `getFullTable`. Do not flip it without a new reference.
- `xu_chn` keeps Xu's C-C untouched; H and N are fitted around it
  (`recipes/xu_chn.py`, from `recipes/chn_references.py` GPAW data whose
  SHA-256 is stored in the parameter file). Refit by rerunning the recipe
  and saving a new file; never hand-edit fitted numbers. Hubbard U are
  computed (GPAW atom, dε/dn), not fitted.
- `xu_chnob`/`xu_chnos`/`xu_chnop`/`xu_chnose` (`recipes/xu_bsp.py`) are `xu_chno` held
  fixed (`XuFamily.base`) plus one element: a structure without B, S or P
  must give exactly the `xu_chno` energy (tested). Do not refit `xu_chno`
  without refitting them. Every pair among a set's elements (H-H aside) must
  have hopping laws: a missing law is silently zero, so the family refuses
  to build without it.
- Spurious minima are found with `recipes/active_learning.py` (relax from GPAW,
  sample the path, GPAW single points; `--torsions X` adds rigid X-O-H scans) and
  fed back to the fit. `CentredAngleTerm`/`CentredTorsionTerm` exist and are
  tested, but no shipped set uses them: on Se the all-ligand angle term broke
  divalent Se (H2Se 64 -> 289 cm⁻¹) and neither fixed the X-OH torsion of
  seleninic/phosphonic acids, which stays a stated limit in `validity`. An O-X-O-only
  angle term (`xu_bsp --angular-ligands O`, zero in H2Se) was fitted active
  (~0.9 eV) and still left CH3SeO2H drifting 0.83 Å (0.87 without). Cause,
  measured: the minimal basis. Along the rigid OH scan the TB repulsion is flat
  and the electronic energy puts 240-300° 0.1 eV below the minimum; GPAW with
  a minimal sz basis on every atom does the same (-0.06 eV; dzp +0.03), while
  GPAW without d on Se alone does not. No repulsive or angle term can fix an
  electronic, basis-set error: the fix is polarisation functions (out of scope). The boronic case was the missing H-H repulsion, now
  `repulsive.HHContactTerm` (`recipes/hh_contact.py`: GPAW H2···H2 wall, not
  fitted; zero between hydrogens of the same atom, through a smooth bond
  weight, and in H2). It sits second in every xu_ch* repulsion and is a fixed
  base term of any refit (`XuFamily.hh_contact`). Never scale it to hit a
  geometry: ×3 already overshoots PhB(OH)2 (321° against GPAW's 337°). Its
  cutoff must stay C2 (quintic, 2.0-2.4 Å): a cubic tail to 2.5 Å split
  benzene's E1u (ortho H···H 2.48 Å) through finite-difference phonons.
- Imported QE modes: L = e/√m with e normalised from the file's
  displacements (or eigenvectors), per degenerate set a real basis of the
  subspace; never take the real part of a complex Γ mode without fixing its
  phase. The model then gives only α (no repulsion needed).
- Intra-atomic dipoles (`dipoles.py`): ⟨s|r|p⟩ magnitudes are computed
  (GPAW free atom), never fitted; their sign comes from the model's orbital
  convention (probe), so flipping every spσ must leave α unchanged (tested).
  The multipole kernel derives from the same Klopman-Ohno γ; the ground
  state stays as fitted and the dipole terms act on δM. The finite-field
  solver of that functional is the test of the linear response.
- With dipoles, α along σ bonds drops (hybrid centroids): that is physics,
  not a bug. Do not retune d or U to recover a number.
- `extra_polarizability` is the only optical number fitted (one per element, to
  GPAW FD tensors, `recipes/xu_chn_alpha.py`; xu_chno fits only O and keeps
  H, C, N from xu_chn); extra dipoles never interact with
  their own atom. C60 and diamond are validation, never fit targets.
- Born charges by field (`infrared.born_by_field`, study `"ir": {"born": "campo"}`):
  ∂F/∂E with the field coupled to the same position operator (charges + intra-atomic
  dipoles) and the ground-state SCC as the only screening, plus the explicit ``Q_A E``.
  Two SCC solutions per open axis instead of six per atom; it equals `born_rows` to the
  displacements' own O(δ²) error (tested on pyridine and an N-doped ribbon). The SCC
  takes a field on a periodic system only across its periodic axes.
- Wires (one periodic axis): a field across a wire with the periodic SCC's γ sees the induced
  dipoles of the image wires of the supercell (tinfoil), not small for a wide wire in a few-nm
  box. `dipoles.polarizability_wire` screens charges, intra-atomic and extra dipoles with
  `dipoles.wire_kernel` (images along the axis only, the line-charge tail subtracted): a
  molecule in a long cell must give its finite α and the result must not depend on the vacuum
  (both tested). Static only; the resonant α of wires is still independent-particle.
  Born charges by field follow the SCC's boundary (open for wires; `wire=False` forces the box;
  cached force files are `force_wire_*` vs `force_*`, never mixed): Z* of a pyridine stack moved 11 % between 3 and 12 Å
  of vacuum with the Ewald γ and not at all with the wire γ (tested, with its forces against
  finite differences of the energy).
- Smearing in responses of small-gap systems: kT enters ∂α/∂Q through thermal occupation. In
  the 480-atom helix (tbkit gaps 0.34-0.55 eV, N levels within 0.02 eV of E_F) one mode went
  from -32 (kT 0.05 eV) to -2.1 (kT 0.01) against GPAW's -1.0 (kT 0.01); IR moved ≤ 15 %. Compare
  responses with a reference at the same kT, and check kT ≪ gap before trusting a Raman number.
- IR uses the same position operator as α (charges + intra-atomic dipoles,
  λ = 1): do not switch the default to "charges only" to improve static
  dipoles without re-running the GPAW comparison. Born charges must sum to
  the total charge (tested).
- Frequency scale factors (`frequency_scale` in each set, recipe
  `recipes/frequency_scaling.py`, against GPAW, not experiment) are reported
  beside the raw frequencies (`frequencies_scaled_cm1`); never apply them
  silently to phonons, Raman or IR, and rerun the recipe after any refit.
- Rings (`sites.rings`) follow lattice offsets: a cycle that returns to its first
  atom in another cell wraps the boundary and is not a face (3×3 graphene has
  such 6-cycles). `projected_frequency` is a Rayleigh quotient: exact only for
  an eigenvector of that calculator, an upper bound otherwise; say so wherever
  it is reported. phonopy stays optional (extra `phonons`); its tests skip
  without it. Its Γ must equal tbkit's direct Γ phonons in an insulator
  (diamond, tested); graphene's G differs by a few cm⁻¹ through the Kohn
  anomaly, which is physics, not a reason to loosen that test.
- Gapless crystals: phonons need a converged k mesh (graphene, Xu, kT 0.05 eV: G is
  1572 cm⁻¹ with 12 k, 1656 with 24, 1674 with ≥ 48). `modes.vibrations` and
  `tasks.phonons` warn (`GAPLESS_WARNING`); `tasks.kmesh_convergence` finds the mesh.
  Never lower graphene's Xu phonon mesh below 6×6 supercell × 8×8 k to save time.
- Mode identification (RBM, G) is by symmetry and character, never by
  frequency window alone: zone folding puts other A modes nearby (M-point
  modes in zigzag tubes). DFT force constants get the acoustic sum rule on
  loading; never report their raw acoustic "frequencies".
- The acute-angle term (`repulsive.AcuteAngleTerm`, xu_chno) must stay exactly
  zero for angles ≥ θ0 = 80°: graphene, diamond, nanotubes, fullerenes and
  aromatics keep Xu's results (tested). It exists for three-membered rings
  (epoxide, oxirane, aziridine, cyclopropane); never raise θ0 to fix
  something else. Its coefficients are only pinned down by the ring-opening
  scans (`chno_references.RING_SCANS`, ring C-C to 1.95 Å): random
  distortions sample only the minimum, and without the scans the fit left
  the rings with no barrier (epoxide C-C +0.57 Å). Check the relaxed
  coronene epoxide after any refit.
- Repulsion polynomials are only determined where the training data are:
  check V(r) and its slope in that range, not the coefficients, and state
  the range in `validity`.
- GUI: calculations live in `gui/actions.py` (no Qt, tested like the rest);
  `app.py` only lays out and draws. Every calculation of the window runs in a child
  process (`gui/jobs.py`, `spawn`), polled from a GUI-thread timer (`gui/worker.py`):
  «Cancelar» kills it, the RAM limit kills it, cores are its affinity + BLAS threads.
  Never run a calculation in the GUI process or a thread of it: a thread cannot be
  stopped, and the old thread runner had to pause the cyclic GC (the collector in the
  worker destroyed Qt objects of the GUI thread and crashed the window). Job functions
  and their arguments and results must pickle (module-level functions of `actions`);
  any `__main__` that can start the window keeps its `if __name__ == "__main__"`
  guard, or each spawned child opens a window of its own. Progress inside a job reaches
  the window through `tbkit.progress.SINK`; a relaxation's frames through
  `actions.FRAME_SINK`.
  PySide6/pyvista stay optional (the `gui` extra); GUI tests skip without them.
  Help texts (`actions.HELP` per control label, `actions.PANEL_HELP` per tab)
  are applied as tooltips and info boxes; a test fails if a new button, box
  or form row in `app.py` has no text there.
- Structures are read through `tbkit.structure_io` (window and command line): `.xtl`
  too. The window's periodicity is automatic by default (`auto_periodicity`): an axis is
  periodic where bonds cross the cell, and an axis declared periodic with ≥ `VACUUM_GAP`
  (5 Å) of empty slab is not (a tube in a box declared 3D cost 13 824 k points once);
  below that the declaration stands (graphite's 3.35 Å is a lattice no bond crosses).
  What the file declared is kept in `info["pbc_file"]`; «Periodicidad → Manual» edits the
  axes. A cell is never invented; «Celda…» sets one by hand. k is sampled only along
  axes some bond crosses (`System.k_axes`, exact). Every calculation of the window runs
  `actions.preflight` first (overlapping images, bonds cut by a non-periodic axis, SCC
  vacuum, k length per axis, memory): errors stop it before any work.
  `.xyz` is written as extended XYZ so the cell survives.
- Recipes: every recipe with a `main(argv)` must build its argparse parser before doing any work.
  The window's Recetas tab reads the options by calling `main([])` with `parse_args` patched to
  stop there (`actions.recipe_usage`); a `main()` without argv is never called (it would run).
  Numbers a recipe uses go either in `PARAMS` (`tbkit.settings`) or in an option with `help`; a
  cached result that depends on an adjustable number must record it and be recomputed when it
  differs (`tang_fit.grid_point`, `crystal_validation._settings_used`).
- Studies (`recipes/study.py`) embed a change in its host only when the host's atoms come
  first and in order (`Study.check_mapping`, `actions.change_centres`: no index more than
  0.5 Å from its pair outside the changed atoms); never relax that check to let a reordered
  structure through, the embedded Hessian would pair the wrong atoms silently. The coil's
  own recipes (`doped_raman`, `doped_gpaw`, `coil_double_resonance`) stay as they are: they
  are the record of the published numbers; new systems go through `study`.
- Mean-field moments are an order parameter, not a correlated ground state;
  user-facing text must not imply otherwise. Lieb's theorem is the check.
- Energies and forces require `model.repulsive`; the π model has none and
  must refuse (calculator, forces, relax).
- `docs/VALIDACION.md` is generated (`recipes/validation_report.py`) and a test compares
  it with the data: after changing a validation or parameter file, regenerate it. Numbers
  in README/METODOS/GUIA must agree with it; when they disagree, the data file wins (the
  README IR table once omitted its ω > 100 cm⁻¹ rule).
- Machine learning (step 7) was measured, not adopted (`validation/mace_mp_vs_gpaw.json`,
  `validation/delta_learning.json`): MACE-MP-0 without fine-tuning is no better than the TB
  sets on molecules and 11-18 % soft on the 5-7 coil; the Δ correction does not generalise
  with the stored data (worse on unseen molecules). Never make either a default, and never
  judge a Δ fit by its training error: report the cross-validated one. MACE and dscribe
  stay optional (not in the lockfile; tests skip without them).
- `c_bandas` (`recipes/band_fit.py`) is electronic only: fitted to GPAW PBE plane-wave
  bands of graphene at three lattice constants, (8,0) and (5,5); (10,0), (9,0) and (6,6)
  are held out and must stay out. Es is the GPAW atom's 2s − 2p (computed, not fitted).
  Use it for bands/DOS/optics at a geometry from Xu or DFT, never for energies or forces.
  Band RMS is taken in windows near E_F: whole-band RMS measures σ*/NFE states no minimal
  basis has. Armchair tubes cross off kz = 1/3: the path needs ≥ 31 points and
  `band_crossing`.
- Far hopping (`TBModel.far_hopping`) replaces `hopping` for pairs more than `far_bonds`
  (6) bonds apart, decided by the bond graph, not by distance: no pair of a sheet or tube
  within 5.5 Å is that far, so a set's in-plane bands are untouched (tested), while layers,
  walls and coil turns couple, even compressed. With 3 bonds, graphene's 4.27 Å pairs
  coupled their σ orbitals (graphene error 0.075 → 0.10 eV): do not go back. The bond
  graph is that of the geometry evaluated; forces are exact for fixed topology.
  `LayerDispersionTerm` uses the same exclusion. `c_capas`/`xu_capas` keep `c_bandas`/Xu
  untouched; `xu_capas`'s far laws are fitted to levels at K only (Xu's in-plane bands
  are 25 % slow) and its dispersion to PBE+D3(BJ) AB/AA curves; graphite, ABC and sliding
  are held out and must stay out. GPAW's D3 needs `dftd3` (simple-dftd3, optional).
- Spin SCC (`spin.py`, spin-DFTB): W are the free atom's (`recipes/spin_constants`,
  GPAW aeatom PBE; carbon = published -0.031/-0.025/-0.023 Ha); never fit them. With them,
  magnetic energies and AFM gaps of carbon come out 2-2.5× too small against spin GPAW;
  `W="scaled"` multiplies them by one λ (`parameters/spin_scale.json`) fitted only to the
  NM − AFM energy of zgnr6 (`spin_validation fit`): every other system is held out and
  must stay out. Its π limit (W = -U/2, no charge SCC) must equal `hubbard.mean_field`
  (tested, Lieb). GPAW fixes M at the sum of the initial moments: a broken-symmetry start
  must sum to the fixed M. CH2's singlet-triplet with atomic W has the wrong sign: the set's
  carbene levels (xu_chn HOMO-LUMO 1.26 eV), not the spin term.
- The xTB comparison (`recipes/xtb_comparison`, `validation/xtb_vs_tbkit.json`) is against
  PBE, which GFN was not fitted to: report it as distance to the reference, not as accuracy.
  tblite samples only Γ: periodic points use their relaxed cell's repeats (a strained cell
  that dipped under the length once grew to 1728 atoms); GFN needs `spin-polarization` to
  separate a triplet from a singlet. Stages cache per crystal/point: rerun, never restart.
  Measured: tbkit closer to PBE in molecular forces (all six files) and relative energies
  (five of six) and 2-4x faster from ~100 atoms; GFN closer in frequencies after
  relaxation (56-67 against 92 cm⁻¹) and in most doped-sheet forces; GFN binds compressed
  bilayers (no wall below 3.2 Å).
- Frequencies of the xu_ch* sets are soft in bends (H2CO 870-1150 against GPAW 1090-1450
  cm⁻¹): measured not to be fixable by refitting (`validation/vib_refit_xu_chno.json`).
  With the electronic part fixed, more Hessian weight or an angle term at O or C leaves
  the Hessian error at 1.3 eV/Å² and the held-out frequencies no better; a joint refit
  with weight 1.0 (`--hessian-split`) lowers the Hessian error (1.50 → 1.16) and makes
  the held-out molecules worse (median 122 → 134 cm⁻¹). It is the minimal basis. Do not
  ship a frequency refit without a held-out improvement; keep `frequency_scale`.
- XPS (`xps.py`): default method "hole": a +1 core hole inside the SCC (V_B = -γ^h_AB,
  J = ∂ε_valence/∂n_core of the free atom, `recipes/core_constants`, never fitted); "z+1"
  (equivalent core) stays as an option. Shifts only, never absolute. GPAW's reference
  (`recipes/xps_validation`): the core-hole setup already carries the +1 (no `charge=1` on
  top: a double ion, -6 to -16 eV) and the ion is isolated (FD, zero boundary; a charged
  plane-wave box adds a box-dependent energy). Measured (hole, raw): Se 3d r 0.994 / 0.31 eV,
  N 1s r 0.993 / 1.16 eV, O 1s r 0.95 / 0.37 eV, C 1s r 0.95 / 1.07 eV. A calibration
  (initial-state and relaxation weights) is shipped only at r ≥ 0.95 and a held-out gain:
  Se 3d and N 1s (N fitted on 4 sites only); C 1s narrowly misses (r 0.949) and is not.
  Do not lower the threshold to ship one; add GPAW sites instead.
- d orbitals (`slater_koster.py`): the full Slater-Koster table, s/p/d, with the reverse
  order by parity; mixed integrals (`sps`, `sds`, `pds`, `pdp`) are ordered by l. Any
  change to the table must keep the rotational-covariance test (every shell pair, real p
  and d representations) green: it is what catches a sign. `.skf` d columns are read;
  matching DFTB+ on a published d set is still to be checked. Spin constants exist for
  Ti-Zn, Mo, Pd, Ag (no relativity: the 4d ones are approximate). Fitted d sets:
  `xu_chnose_d` (Se with d) and `xu_chnosmo` (Mo, `recipes/xu_tm`).
- Crystals in a Xu fit (`--bands`, `--crystals`, `recipes/tm_crystals` references in
  `parameters/references/tm_crystals/`): molecules alone do not fix a TMD's d bands, and
  bands alone do not fix its forces; both go in. A law centred on a molecular bond dies
  before the crystal's distances: check every hopping at the crystal distances (Mo-Mo from
  the dimer made MoS₂ metallic; xu_chnos S-S is 0.02 eV at 3.15 Å, hence
  `XuFamily.long_range`, switched on past the base's bonds so molecules keep its laws).
  MoS₂'s direct gap at K is not SOC: the joint fit from the level fit lands indirect; it
  comes from the recorded start (`--joint-start`, `xu_chnosmo_start.json`). Its K − Γ
  valence offset is 0.2 eV off GPAW's 0.03: the direct character is fragile. `xu_chnosmo`
  lattice energetics are ~10× too stiff: never relax a cell with it. MoCS is out of tbkit.
- Tests compare with closed-form results (graphene, Hückel, Lieb). A new
  feature needs such a check, not only a regression number.

## Test
```bash
OMP_NUM_THREADS=1 uv run python -m pytest tbkit/tests -q -n 4 --dist loadscope
```
