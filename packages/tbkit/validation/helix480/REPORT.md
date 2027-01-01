# Results report — nitrogen-doped 480-atom armchair helix

**Status:** 31 December 2026.
- Complete with tbkit.
- DFT validation:
  - L1 and L3 (geometries, gaps and energies of the 9 sites): complete;
  - fragments and graphene calibration: complete;
  - L4 (ΔSCF XPS): complete (5 N 1s and 5 C 1s);
  - L5 (static Raman) and phase 3 (error bars, fragments, QE, blind test): complete;
  - spin-polarised GPAW for the pentagon helix: in progress (early January).

Methods are in `METHODS.md`; its sections are cited here as §. Frequencies are the model's; the
value in parentheses is scaled with the graphene G band (×0.9385, §11.4). Spanish version:
`REPORTE.md`.

---

## Summary

1. **The pristine helix is a small-gap semiconductor.**
   - Gap of 0.55 eV with tbkit and 0.37 eV with PBE.
   - Its resonant Raman depends strongly on the laser: the dominant band moves from
     1539 (1445) cm⁻¹ at 1.96 eV to 1499 (1407) cm⁻¹ at 2.33 eV and 1792 (1682) cm⁻¹ at 2.54 eV.
2. **Pentagons weigh somewhat more than their share in the Raman; heptagons, less.**
   - Without a threshold, the activity on pentagon atoms is 1.07–1.16 times their atomic fraction,
     and on heptagon atoms 0.68–0.93 times. The 204-atom coil gives the same (1.08–1.18 and
     0.80–0.91).
   - Modes with weight on the pentagons carry between a third and a half of the activity in both
     spirals.
   - The spectrum, however, is not "produced" by the 5/7 rings: it is a spectrum of the whole
     network, with pentagon modes somewhat favoured (Section 1, robustness test).
3. **N creates no new strong Raman bands: it redistributes intensity.**
   - Peak positions change by less than 2 cm⁻¹.
   - Relative intensities are what change.
   - The dopant's local modes carry between 9 % (amine) and 27–33 % (N in pentagon, pyridinic) of
     the activity.
4. **IR is what distinguishes the motifs.**
   - The total IR intensity grows 1.4 to 2.4 times relative to the pristine helix.
   - Each motif has its own bands: graphitic N, a group at 1734–1780 cm⁻¹; the amine, the N–H
     stretch at 3298 cm⁻¹ and the NH₂ scissor; N in pentagon, a local mode at 1682 cm⁻¹.
5. **N 1s XPS, validated with GPAW ΔSCF (L4).**
   - Pyridinic N lies 2.5 eV below graphitic N in PBE (2.2 eV in tbkit). With the literature anchor
     it falls at 398.5–398.6 eV, where pyridinic N is assigned experimentally.
   - The amine and N in pentagon lie within 0.6 eV of graphitic N with both methods, but their mutual
     order is inverted: PBE gives amine −0.51 and N in pentagon −0.22 eV.
   - tbkit error against GPAW: RMS 0.40 eV, better than the ~1.2 eV expected uncalibrated.
6. **tbkit Raman intensities are semi-quantitative, and fail for the pentagon** (§11.5–11.6).
   - With open boundaries and kT 0.01, the sign of the static ∂α/∂Q is right in the 4 active
     development modes, but the activity is 0.21–0.43 times GPAW's (outside the factor 2).
   - Blind, there are no spurious bands for the amine or the graphitic N; the two failures
     (pentagon 1378 and 1325) fall where tbkit puts an empty level 0.075–0.084 eV above the
     half-filled one (0.123 eV in PBE).
   - Pentagon 1378 is a spurious tbkit band (×20 spin-paired; with spin GPAW gives it even
     weaker, pending ±s/2). Raman is used for frequencies and mode assignment.
7. **Pyridinic N is a limitation of the model.** `xu_chn` collapses its divacancy and PBE reopens
   it (§11.3). Its vibrational spectra are shown marked (†) and are not interpreted.

---

## 1. The pristine helix

**Structure.**
- 480 C per cell in 200 hexagons, 20 pentagons and 20 heptagons.
- Exact C₁₀ screw symmetry after relaxation (deviation 6 × 10⁻¹⁴ Å).
- C–C bonds between 1.356 and 1.535 Å.

**Electronic structure.**
- Gap of 0.549 eV with tbkit. PBE gives 0.371 eV at the same geometry, and 0.338 eV along Γ–Z.
- The model overestimates the gap by ~0.18 eV, but both methods agree that the helix is a
  semiconductor, not a metal.

**Vibrations.**
- 1440 modes, no imaginary frequencies. The highest is at 1854 (1740) cm⁻¹.
- Of the 668 modes above 900 cm⁻¹, 335 can be Raman active by the screw symmetry (|m| ≤ 2).

**Resonant Raman** (strongest bands, normalised to the strongest at each laser;
`pristine/raman_full.json`):

| Laser | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| 1.96 eV (633 nm) | 1539 (1445) | 1509 (1416), 0.92 | 1681 (1578), 0.82 | 1655 (1553), 0.79 |
| 2.33 eV (532 nm) | 1499 (1407) | 1655 (1553), 0.56 | 1392 (1306), 0.50 | 1681 (1578), 0.47 |
| 2.54 eV (488 nm) | 1792 (1682) | 1498 (1406), 0.87 | 1758 (1650), 0.50 | 1417 (1330), 0.44 |

**Reading the Raman.**
- The spectrum is not a single G band. It is a set of bands in the D–G region that reorders with
  the laser.
- That is the signature of resonance: each laser energy selects different π–π* transitions of the
  band structure.
- Because resonance energies are the model's (§6.1), what is robust is the existence of this
  dependence, not which exact laser each band appears at.

**IR** (light perpendicular to the axis):
- The strongest band is at 1792 (1682) cm⁻¹.
- It is followed by 1542 (1447) at 0.40 and 1693 (1588) at 0.23.

**IR along the axis** (Berry phase, `ir_axial/RESUMEN.md`; details in methods §7):
- The strongest band is at 1384 (1299) cm⁻¹. It is followed by 1251 (1174), 1643 (1542),
  852 (800) and 924 (867), all at ~0.40.
- The axial component totals 641 km/mol, against 1141 in the plane (open boundaries).
- Doped helices, xy / z (km/mol): graphitic 1658 / 704, amine 1854 / 865, pyridinic 1631 / 920,
  pentagon 2456 / 942. The z peaks are the exact ones for the 10 largest of each. In the pentagon
  the embedding fails on 6 of those 10 peaks (1206.6 cm⁻¹ comes out at 29 % of the exact value),
  so only those 10 peaks are reliable.

**Origin of the modes** (`dopados/origen_modos.json`, 2.33 eV laser):

| Origin | Fraction of the Raman activity |
|---|---|
| Pentagon modes | 0.36 |
| Heptagon modes | 0.34 |
| Delocalised | 0.30 |

A mode is called a "pentagon mode" when its weight on the pentagons exceeds 1.3 times their atomic
fraction (100 of 480 atoms, 21 %; heptagons, 140, 29 %). This threshold classification overstates
the role of the rings: a "pentagon mode" can still have most of its weight on the hexagons.

**Robustness test** (`dopados/robustez_5_7.json`, `scripts/robustez_5_7.py`). We measured the
weight of the activity directly on the atoms of each ring type, without a threshold, and repeated
everything for the 204-atom coil:

| Spiral | Laser | Activity weight / atomic fraction: pentagons | heptagons | hexagons |
|---|---|---|---|---|
| helix 480 | 1.96 eV | 1.16 | 0.68 | 1.12 |
| helix 480 | 2.33 eV | 1.08 | 0.93 | 1.01 |
| helix 480 | 2.54 eV | 1.07 | 0.90 | 1.03 |
| coil 204 | 1.96 eV | 1.08 | 0.91 | 1.05 |
| coil 204 | 2.33 eV | 1.18 | 0.80 | 1.11 |
| coil 204 | 2.54 eV | 1.09 | 0.89 | 1.06 |

- **What is robust:** in both spirals and at all three lasers, pentagons are slightly
  over-represented (+7 to +18 %) and heptagons under-represented (−7 to −32 %).
- **What does not hold:** that the Raman "comes from the topological defects". The activity
  weight closely follows the atom distribution.
- **With a threshold:** the activity fraction in "pentagon modes" stays between 0.33 and 0.53 for
  thresholds from 1.15 to 1.5 in both spirals. In "heptagon modes" it drops with the threshold
  (down to 0.07 in the coil).
- **Conclusion:** modes with weight on the pentagons are a constant, important component of the
  spectrum, but not a 5/7 dominance.

![Mode origin at 2.33 eV](figuras/mode_origin_2.33eV_en.png)

---

## 2. Where N goes (screening)

414 candidates were built, one per symmetry orbit, and the best 4 of each motif were relaxed (§4).

| Motif | Best site | Second site, ΔE tbkit / PBE (eV) |
|---|---|---|
| Graphitic N | g024 | g027: +0.060 / +0.038 |
| Amine | a031_h037 | a037_h031: +0.017 / +0.085 |
| Pyridinic† | p037_038 | p026_113: +2.61 / +1.01 |
| N in pentagon | q029_034_030 | q028_027_023: +0.99 / +0.97 |

Third graphitic site, g017: +0.077 eV in tbkit and −0.014 eV in PBE.

**Reading.**
- **Order:** PBE confirms the tbkit order in all four motifs. The only inversion is g017 vs g024,
  by 14 meV, within the precision of both methods.
- **Graphitic and amine:** sites lie tens of meV apart with both methods. There is no clearly
  preferred site within the helix; N would be spread over several.
- **N in pentagon:** the best site lies 1 eV below the next, with almost the same value in tbkit
  (0.99) and PBE (0.97). It is a strong, confirmed preference.
- **Pyrrolic N–H:** it is not stable in the model. The vacancy closes and N becomes
  four-coordinated, so it was replaced by N in a pentagon without H.

---

## 3. Electronic effect of the dopants

| Structure | tbkit gap (eV) | PBE gap (eV) | States with weight on N near E_F |
|---|---|---|---|
| pristine | 0.549 | 0.371 | — |
| pyridinic† | 0.514 | 0.358 | −0.73 eV (17 % on the N) |
| amine | 0.398 | 0.297 | none within 1 eV |
| N in pentagon | 0.406* | 0.231* | at E_F (6 % on the N) |
| graphitic N | 0.337* | 0.018* | at E_F, delocalised (< 5 % on the N) |

\* Odd number of electrons: the "gap" separates fractionally occupied levels.

**Reading.**
- **Order of the gaps:** both methods agree: pristine > pyridinic > {amine, N in pentagon} >
  graphitic. Only the amine and N in pentagon swap.
- **Graphitic N and N in pentagon are donors.** The extra electron occupies the bottom of the
  conduction band (the CBM falls at E_F).
  - For graphitic N the state is delocalised along the helix.
  - For N in pentagon it has somewhat more weight on the N.
- **Pyridinic:** its N states lie inside the valence band (−0.7 eV), with no level in the gap.
- **Amine:** it introduces no states near E_F. It lowers the gap through the sp³ deformation of
  the wall.

---

## 4. Raman: what each dopant changes

![Raman and IR comparison](figuras/comparison_en.png)

**How to read the comparison.**
- Peak positions are practically those of the pristine helix (changes < 2 cm⁻¹). The dopant does
  not shift the network's bands.
- Relative intensities change.
- The total activities of the doped helices are 0.68–0.90 of the pristine one. The comparison is
  over the same set of strong modes (§6.2), so the reading is that N partly quenches the network's
  resonance.

| Dopant | Most visible change | Local dopant activity (2.33 eV) |
|---|---|---|
| Graphitic N | At 2.54 eV, the 1498 (1406) band matches the 1792 (1682) one; in the pristine helix it is 0.87 | 21 % |
| Amine | At 2.33 eV, the 1655/1681 (1553/1578) bands rise: 0.74/0.59 vs 0.56/0.47 | 9 % |
| N in pentagon | Strong local mode at 1682 (1578), active in Raman and IR | 27 % |
| Pyridinic† | At 2.33 eV, the 1392 (1306) band rises: 0.70 vs 0.50 | 33 % |

**Strongest local modes** (`dopados/espectros/*/espectros.json`):

| Dopant | Local mode | Weight in the region |
|---|---|---|
| Graphitic N | 1208 (1134) | 27 % |
| Graphitic N | 1393 (1307) | 21 % |
| Graphitic N | 1511 (1418) | 57 % |
| Amine | 1790 (1680) | 42 % |
| Amine | 1660 (1558) | 88 % |
| N in pentagon | 1682 (1578) | 29 % |
| N in pentagon | 1504 (1412) | 44 % |

**Reading.**
- The activity fraction in "pentagon modes" is kept in all doped helices (~0.26–0.30 at 2.33 eV,
  vs 0.36 in the pristine one). Part of it moves to the dopant's local modes.
- N does not erase the contribution of the 5/7 network: it adds to it.

---

## 5. Infrared: the channel that distinguishes the motifs

| Dopant | Total IR / pristine | Strongest own bands (km/mol) |
|---|---|---|
| Graphitic N | 1.72 | 1734 (1627) 134; 1780 (1670) 94; 1772 87 |
| Amine | 1.76 | N–H 3298, 113; NH₂ scissor 1459, 96; 1221 (1146) 78 |
| N in pentagon | 2.42 | 1682 (1578) 112; 1514 49 |
| Pyridinic† | 1.42 | 1398 63; 1720 41 |

**Reading.**
- Each motif has an IR signature separate from the network.
- For the amine, the graphene factor does not apply to its N–H modes (§11.4). Their errors measured
  against PBE are −1 % for the stretches (3298 → ~3335 cm⁻¹) and −10 % for the scissor
  (1459 → ~1612 cm⁻¹ in PBE).
- Intensities computed in the 3D box. With open boundaries (methods §7) they drop to ~0.55 times
  in every structure without changing shape (r ≥ 0.995); the ratios in the table become 1.68, 1.80,
  2.29 and 1.47.

---

## 6. XPS: tbkit and GPAW ΔSCF (L4)

![XPS](figuras/xps_tbkit_en.png)

The figure carries a top binding-energy axis anchored at graphitic N = 401.1 eV and mean sp² C =
284.5 eV (literature; §10 of the methods). It is one constant per panel: order and separation
remain the computed ones. Black diamonds are GPAW ΔSCF on the same geometries, with the same
reference (`../legion/helix480_xps/compare.json`).

**N 1s** (relative to graphitic N; in parentheses, on the anchored axis):

| Site | tbkit (eV) | GPAW ΔSCF (eV) | tbkit − GPAW |
|---|---|---|---|
| Graphitic N, N24 | 0 (401.1) | 0 (401.1) | — |
| Amine, N480 | −0.16 (400.9) | −0.51 (400.6) | +0.35 |
| N in pentagon, N33 | −0.70 (400.4) | −0.22 (400.9) | −0.48 |
| Pyridinic, N31 (corrected geometry) | −2.24 (398.9) | −2.52 (398.6) | +0.28 |
| Pyridinic, N40 (corrected geometry) | −2.11 (399.0) | −2.57 (398.5) | +0.46 |

**Reading.**
- **Large separation, confirmed:** pyridinic N lies 2.5 eV below graphitic N in PBE. With the
  anchor it falls at 398.5–398.6 eV, the value at which pyridinic N is assigned in spectra. Nothing
  was fitted to get there.
- **Small separations, not resolved by tbkit:** the amine and N in pentagon both lie within 0.6 eV
  of graphitic N, but tbkit inverts their order. PBE places the amine lower (−0.51 eV), closer to
  the ~400 eV usually assigned to it.
- **tbkit error:** RMS 0.40 eV and r = 0.95 over 4 sites, better than the ~1.2 eV measured for
  other uncalibrated sets. Practical conclusion: tbkit separates N 1s shifts that differ by more
  than ~1 eV (pyridinic vs the rest), not those that differ by tenths.

**C 1s** (relative to the pristine helix; GPAW uses C2 as reference, which differs from the
tbkit mean by 0.005 eV):

| Site | tbkit (eV) | GPAW ΔSCF (eV) | On the anchored axis, GPAW (eV) |
|---|---|---|---|
| N in pentagon, C29 (sp³, bonded to N) | +0.80 | +1.99 | 286.5 |
| Amine, C31 (sp³, bonded to NH₂) | +0.63 | +1.03 | 285.5 |
| Pristine, C2 (reference) | 0 | 0 | 284.5 |
| Pyridinic, C27 (bonded to N) | −0.44 | −0.38 | 284.1 |
| Pristine, C38 | −0.33 | −0.75 | 283.8 |

**Reading.**
- **Order:** it holds for the sp³ C and the reference. Only C27 and C38 swap, both below the
  reference.
- **tbkit compresses the C 1s scale:** sp³ C shifts are 1.6–2.5 times larger in PBE (r = 0.96, RMS
  0.66 eV over 4 sites).
- **Prediction:** the sp³ C bonded to N in pentagon gives a component at ~286.5 eV, 2 eV above sp²
  C, and the amine's another at ~285.5 eV. This is the region assigned to C–N and sp³ C in spectra.
- **Pristine:** the carbons of the curved network spread more in PBE than in tbkit (C38 −0.75 vs
  −0.33 eV). The C 1s width of the undoped helix would be larger than the model gives.
- **Why C38:** it is a pentagon carbon with strong pyramidalisation (13.8°, vs 9.0° for C2, which
  sits between three hexagons). In tbkit, the shift of the 48 pristine sites follows the
  pyramidalisation (r = −0.91), and pentagon carbons lie 0.29 eV below on average. This is
  curvature physics, not an artefact. C2 is a valid reference: in tbkit it lies 0.005 eV from the
  mean of the 480 C. Prediction: pentagon carbons give a low-energy shoulder of the C 1s
  (~283.8–284.2 eV).

---

## 7. Validation so far

| Test | Result | Consequence |
|---|---|---|
| PBE vs tbkit gaps (L1, L3) | tbkit +0.1–0.3 eV; same order except amine/N in pentagon | gaps qualitative |
| PBE forces at tbkit geometries (L3) | uniform 0.78 eV/Å background from the 0.8 % short lattice; graphitic, amine and N in pentagon do not exceed it | geometries acceptable |
| PBE forces on pyridinic (L3) | 7.9 eV/Å (p037_038) and 4.7 eV/Å (p026_113) | collapsed geometry |
| ΔE within each motif (L3, 9 sites) | same order in all 4 motifs; N in pentagon 0.99 vs 0.97 eV | tbkit screening confirmed |
| N 1s, GPAW ΔSCF (L4) | RMS 0.40 eV, r = 0.95; pyridinic −2.5 eV confirmed; amine and N in pentagon inverted | XPS reliable for differences > 1 eV |
| C 1s, GPAW ΔSCF (L4) | r = 0.96, RMS 0.66 eV; sp³ C order correct; scale compressed (PBE 1.6–2.5×) | C 1s qualitative; use the GPAW values |
| 5/7 share of the Raman activity (helix and 204 coil) | pentagons ×1.07–1.18, heptagons ×0.68–0.93 | no 5/7 dominance; pentagons somewhat favoured |
| Amine fragment | C–N −0.05 Å; N–H −1 %; scissor −10 % | errors stated |
| Pyridinic fragment | PBE reopens the divacancy: N···N from 1.97 to 2.64 Å | pyridinic marked †; XPS recomputed |
| Graphene G | tbkit 1686, PBE 1607, experiment 1582 cm⁻¹ | factor 0.9385 on the secondary axis |
| PBE/tbkit factor, graphene vs coil | 0.951–0.954 vs 0.950 | the factor transfers to the 5/7 network |
| Static ∂α/∂Q, open boundaries, kT 0.01 (L5, 5 development modes) | right sign in the 4 active ones; A 0.21–0.43× GPAW | criterion 2 fails; intensities semi-quantitative |
| Blind test (pentagon 1378 and Round 3) | no spurious bands for amine and graphitic; pentagon: 1325 with yy flipped, 1378 ×20 with ±s | no active mode in the set: criteria 1-2 not tested blind |
| GPAW linearity (F3-1, pentagon 1378) | field linear (≤ 0.08 %); +2s fails the Maxwell check (−68 Å³) and is discarded; without it, linear; tbkit linear | ±s verdict stands; every geometry passes Maxwell before use |
| Spin, pentagon 1378 (±s) | M = 1.00 μB; −47 meV vs spin-paired; dα/dQ +2.1/+1.1/+0.4 (A 5.9, vs 93) | the spin state is the ground state; its A awaits the ±s/2 linearity check |
| Levels above the half-filled one (pentagon) | tbkit 0.075 eV, PBE 0.123 eV; graphitic isolated | explains the pentagon failures |
| Coronene: dzp, FD, QE, tbkit | FD converged; dzp 0.97 in plane, −66 % out of plane; QE 0.82→0.89 with the box; tbkit 1.28 | tbkit fine on a closed fragment; dzp reference ~15 % low in the helix |
| IR with open boundaries | absolute ×0.52–0.57; shape r ≥ 0.995; doped/pristine ratios ±0.13 | IR conclusions intact |

---

## 8. What is missing and where it goes

- **Spin-polarised GPAW for pentagon 1378** (±s and ±s/2, criteria fixed beforehand in
  `validation/legion/helix480_raman/CRITERIOS_ESPIN.md`). ±s done: moment 1.00 μB, −47 meV
  relative to spin-paired (the spin state is the ground state), A = 5.9 vs 93 spin-paired. ±s/2 is
  still running (around 3 Jan). It will tell whether, with the half-filled level
  split into ↑/↓, the pentagon reference becomes linear in Q and its activity can be compared with
  tbkit. When it arrives, §11.6 of the methods and the corresponding row of Section 7 are completed.
- **Not to be computed** (use of the Legion workstation limited to what is essential): a Round 4
  with active modes, to test criteria 1 and 2 blind, and the +16 Å QE box. They are stated as
  limits of the validation (§11.6).

---

**Data:**
- Curves and lines: `dopados/spectra_broadened.csv` and `dopados/spectra_lines.csv`.
- Modes with their origin: `dopados/mode_origin.csv`.
- Figures in Spanish and English: `figuras/`.
