# nanocarbon_lab

Modular Python framework to **generate, validate and export** realistic
nanocarbon structures (1D, 2D, 3D) for first-principles (Quantum ESPRESSO)
and classical molecular dynamics (LAMMPS) simulations.

Everything that is stochastic — dopant placement, vacancy choice, foam
construction — is **seeded and reproducible**. Every exporter runs a
validation pass before writing.

## Features

| Module          | What it does                                                                 |
|-----------------|------------------------------------------------------------------------------|
| `builders`      | CNT (armchair / zigzag / chiral), graphene, nanoribbons, **nanocoils**, 3D carbon foam, **capped/defected fullerene-CNTs** |
| `dopants`       | Substitutional heteroatoms in carbon (N, B, P, S, Se, O, Si, Ge, Al and the 3d single-atom metals), placed at random, on **pentagons**, on edges or in the bulk |
| `dopants/codoping` | **Several heteroatoms at once**, each with its own fraction of the original carbon count, and a say in whether the species pair up (`seek`, the B–N domain case), keep apart (`avoid`) or ignore each other |
| `analyse`       | **Describe a structure this package did not build**: composition, shape, bonds, rings (as faces of the surface), coordination, validation and a verdict — with recorded, measured and inferred kept apart |
| `functionalize` | **Surface groups** (–OH, –COOH, =O, –CHO, –NH2, –SH, –CH3, –NO2, –F, epoxide) grafted onto carbon **or** MX2, with the elements swappable and the geometry rebuilt |
| `defects`       | Mono- and divacancies, Stone-Wales, local random distortion                  |
| `topology`      | networkx-based bond graph, coordination, connectivity, ring statistics       |
| `validation`    | Minimum distances, coordination sanity, density, vacuum, cell consistency   |
| `exports`       | Quantum ESPRESSO `pw.x` input, LAMMPS data + script (AIREBO default), XYZ + Blender render bundle |
| `relax`         | ASE optimizer wrapper + calculator-free harmonic pre-relaxation              |
| `viz`           | Matplotlib 3D viewer / PNG exporter                                          |
| `workflows`     | **Parameter sweeps of any mode** + ML-ready dataset exporter (XYZ + features CSV + manifest) |
| `cli`           | `nanocarbon` command-line entry point                                        |
| `gui`           | `nanocarbon-gui` desktop app: sliders, live 3D preview, export, Blender render |
| `implicit`/`remesh`/`junction` | L/T/Y/X nanotube junctions and periodic schwarzite unit cells from implicit surfaces |
| `haeckelite`    | **2D carbon allotropes you design**: Stone-Wales rotations patterned into graphene. A catalogue entry (`r57`) is a solved tiling with **no hexagons at all**; the generative rules reach ~67%. `sum(6-n) = 0` exact either way |
| `network`       | **Periodic 3D networks of interconnected nanotubes** — cubic and diamond nets, topology derived not prescribed |
| `cell`          | **Any structure → a DFT-ready periodic unit cell**, with the vacuum measured rather than assumed |
| `scene`         | **Several finished structures → one illustration** for VESTA or Blender: placed in 3D, bonds and rings carried rather than re-guessed |
| `render`        | Where Blender is, which script, what argv — the importable half of the render pipeline, shared by the GUI and `nanocarbon render` |
| `swept`         | Coils and arbitrary curved tubes whose ring topology is **derived from the curvature** |
| `fullerene`     | Closed cages (C60, C240, C540, C20, C80, …) and carbon nano-onions |
| `assemblies`    | Multi-wall nanotubes and hexagonally packed bundles, at the van der Waals gap |
| `tmd`           | **Transition-metal dichalcogenides** (MoS2, WS2, …): monolayers, stacks, bulk crystals, ribbons, rolled nanotubes, helical coils, **schwarzites** and **L/T/Y/X junctions**; Janus layers, alloys, vacancies and antisites |
| `builders/knee` | **The exact-census route**: straight all-hexagon tube joined by mitred knees. The ring census is fixed by the skeleton *before* anything is meshed rather than counted afterwards — toroids, coils (finite and periodic), Y/X/tetrahedral junctions, super-graphene and super-square sheets, and the Schwarz P, D and gyroid cells, every one of them landing on `sum(6-n) = 6*chi` with its disclinations on the correct side of the curvature |
| `mof`           | **Metal-organic frameworks**: a catalogue of 47 reference MOFs (H2, CH4, CO2, water, ions and batteries, conductive 2D layers, 3-6.5 Å pores), searchable by tag, metal and pore size, CIF import that separates framework from guests **by periodicity**, and checks of metal coordination, missing hydrogens and unresolved disorder. No CIF is bundled (CSD licence): bring your own |
| `hetero`        | **Twisted bilayers and van der Waals stacks**: commensurate moiré cells (including the 1.08° magic angle), graphene/hBN/MX2 in any combination |
| `nanoparticle`  | **Import a `.cif` and cut a nanoparticle out of it** — 23 shapes (sphere, rod, cube, disc, cone, torus, prism, bipyramid, octahedron, cuboctahedron, truncated octahedron, tetrahedron, rhombic dodecahedron, decahedron, icosahedron, star, tetrapod, dumbbell, concave cube, …), any of them **hollow** as a nanocage, plus the **Wulff construction** from your own surface energies. Then **wrap it in graphitic carbon**: one shell or a nano-onion, pure, doped or functionalised |

## Installation

> Step-by-step instructions in Spanish, including the tkinter prerequisite
> and the common failure modes, are in [`INSTALL.md`](INSTALL.md).

```bash
git clone <this repo>
cd nanocarbon_lab
pip install -e .[dev]
```

Python 3.10+ required. Dependencies: `numpy`, `scipy`, `ase`, `networkx`,
`scikit-image` (marching cubes, for junctions and schwarzites).
For the desktop app add `pip install -e ".[gui]"` (matplotlib) — plus
`python3-tk` on Linux, see [Graphical interface](#graphical-interface).

## Quick start — Python API

```python
from nanocarbon_lab.builders import build_cnt
from nanocarbon_lab.dopants   import dope_random
from nanocarbon_lab.defects   import introduce_vacancies
from nanocarbon_lab.exports.qe     import write_qe_input, QESettings
from nanocarbon_lab.exports.lammps import write_lammps

cnt = build_cnt(n=6, m=6, length=12.0)           # (6,6) armchair, ~12 Å
cnt = dope_random(cnt, "N", 0.03, seed=42)        # 3% N substitutional
cnt = introduce_vacancies(cnt, n_defects=1, seed=42)

write_qe_input(cnt, "out/cnt/qe", settings=QESettings(calculation="relax"))
write_lammps  (cnt, "out/cnt/lammps")
```

## Quick start — CLI

```bash
# (6,6) armchair CNT, 12 Å long, export to QE and LAMMPS
nanocarbon cnt --n 6 --m 6 --length 12 --out out/cnt --format both --calculation relax

# 4x4 graphene supercell, 3% N doping, write QE input
nanocarbon graphene --nx 4 --ny 4 --dopant N --dopant-conc 0.03 --out out/gr --format qe

# Zigzag nanoribbon, 6 wide, 3 long, passivated
nanocarbon ribbon --width 6 --length 3 --edge zigzag --passivate --out out/ribbon --format qe

# Carbon nanocoil: (6,6) SWCNT wound into a helix, R=25 Å, pitch=12 Å, 1.5 turns
nanocarbon nanocoil --n 6 --m 6 --coil-radius 25 --pitch 12 --turns 1.5 --out out/coil --format both --force

# 3D carbon foam, LAMMPS only (relaxation recommended before DFT)
nanocarbon foam --box 30 --flakes 25 --radius 4 --seed 0 --out out/foam --format lammps

# What is in a .cif, and the faces of a Miller family (normals from the
# reciprocal lattice, so for anything but a cubic cell they are NOT
# parallel to the indices)
nanocarbon crystal-info Fe3C.cif --family 1,0,0 --family 1,1,1

# Every shape there is, with its parameters in positional order
nanocarbon nanoparticle --list-shapes

# A 3 nm gold rod, cut from an imported crystal, centred on a gold atom
nanocarbon nanoparticle --cif Au.cif --shape rod --size 7 12 \
    --centre atom:Au --out out/au_rod

# A truncated-octahedral Fe3C core inside two graphitic shells, the shells
# N-doped on their pentagons and carboxylated on the outside. The dopant
# and the groups go on the SHELL -- the core is never substituted
nanocarbon nanoparticle --cif Fe3C.cif --shape "truncated octahedron" \
    --size 8 --centre atom:Fe --shells 2 --gap 3.35 \
    --dopant N --dopant-conc 0.03 --dopant-site pentagon \
    --graft carboxyl --graft-coverage 0.03 --out out/fe3c_onion

# A hollow MgO nanocage, trimmed to stoichiometry so the cluster is neutral
nanocarbon nanoparticle --cif MgO.cif --shape cube --size 20 --hollow 5 \
    --centre atom:Mg --stoichiometric --out out/mgo_cage

# The same crystal in six habits, in one command: the shape is a swept
# parameter like any other. Each takes the catalogue's default size,
# since a per-shape size is a dict and the CLI's --set passes scalars;
# from Python, vary shape_params instead for a size series
nanocarbon sweep --mode nanoparticle --set cif=Au.cif --set centre=atom:Au \
    --vary shape=sphere,cube,octahedron,rod,disc,icosahedron --dry-run

# Validate any ASE-readable structure file
nanocarbon validate out/cnt/qe/pw.in

# Turn anything into a periodic unit cell for DFT
nanocarbon unitcell out/cnt/qe/pw.in --out out/cell

# Sweep a parameter and write an ML-ready dataset (--dry-run costs it first)
nanocarbon sweep --mode fullerene --vary freq=1,2,3 --dataset --out out/cages
```

Structures for rendering (XYZ + Blender render bundle, plus CIF for the
periodic ones). All of these share `--anneal-sweeps`, `--roughness`,
`--dopant`, `--dopant-conc`, `--dopant-site` and `--seed`:

```bash
# Capped tube swept onto a left-handed conical coil, CVD-rough, 2% N-doped
nanocarbon cnt-cap --rings 6 --freq 3 --shape helix \
  --helix-radius 90 --helix-pitch 30 --helix-handedness left --helix-taper 0.7 \
  --roughness 0.2 --dopant N --dopant-conc 0.02 --out out/coil_swept

# Nanocoil whose rings follow the curvature (slower, no elastic strain)
nanocarbon coil --coil-radius 30 --pitch 20 --turns 1.5 --tube-radius 6 --out out/coil

# Y junction, annealed smooth
nanocarbon junction --kind Y --tube-radius 6 --arm-length 22 --out out/junction

# Periodic gyroid schwarzite unit cell (writes .cif too)
nanocarbon schwarzite --kind gyroid --cell 26 --out out/gyroid

# The KNEE ROUTE: straight all-hexagon tube joined by mitred knees, so the
# ring census is fixed by the skeleton before anything is meshed rather
# than counted afterwards. Every one of these lands on sum(6-n) = 6*chi
# with its disclinations on the correct side of the curvature, and not
# every (circumference, arm_rows) pair closes -- the refusal names the
# ones that do.
#
# A torus: a pentagon-heptagon pair turns the axis 30 degrees and a ring
# asks for 360, so six knees is the whole budget. 1032 atoms,
# {5: 12, 6: 492, 7: 12}, sum(6-n) = 0.
nanocarbon toroid-knees --knees 6 --out out/toroide

# One turn of the same knee welded through the cell: periodic along the
# axis, no rims, D/d = 3.52 -- inside the band the single-wall coil
# papers report. A periodic coil cell is a TORUS, so sum(6-n) = 0 too.
nanocarbon coil-knees-periodic --out out/bobina

# Nodes. Each KIND has its own shape: a Y closes at circumference 14 and
# a tetrahedral node does not close there at all.
nanocarbon junction-knees --kind y --out out/y             # {6: 240, 7: 6}
nanocarbon junction-knees --kind tetrahedral --out out/td  # {6: 328, 7: 12}

# Minimal surfaces, with no pentagon at all -- which is what a surface of
# purely negative curvature must look like.
nanocarbon schwarzite-knees --kind diamond --out out/D     # {6: 608, 7: 96}

# The same node repeated on a 2D net instead of standing alone.
nanocarbon supernetwork-knees --net super-graphene --out out/sg

# Build every exact structure and print the measured census beside the
# budget the skeleton fixes. This is the check, not the documentation.
python -m nanocarbon_lab.examples.verify_exact_structures --all

# Haeckelite: pentagons and heptagons patterned into graphene.
# "none" returns graphene exactly, which is the baseline every check here
# is calibrated against; "sparse" is an isolated 5-7-7-5 superlattice.
# r57 is the catalogue lattice: pentagons and heptagons only, no hexagons.
# It tiles a 4x4 block, so nx and ny must be multiples of 4.
nanocarbon haeckelite --nx 4 --ny 4 --pattern r57 --out out/r57
# ...and the generative end of the same engine:
nanocarbon haeckelite --nx 6 --ny 6 --pattern dense --out out/dense
nanocarbon haeckelite --nx 6 --ny 6 --pattern sparse --period 6 \
    --out out/one_sw_defect

# C60, and a C60@C240@C540 nano-onion
nanocarbon fullerene --family C60 --freq 1 --out out/c60
nanocarbon onion --shells 3 --out out/onion

# Two-wall nanotube and a 7-tube rope
nanocarbon mwcnt --shells 2 --inner-freq 3 --rings 10 --out out/mwcnt
nanocarbon bundle --shells 1 --freq 3 --rings 10 --out out/rope
```

Dichalcogenides (MoS2, WS2, …) have their own sub-commands, since none of
the sp2 flags above mean anything for them:

```bash
# MoS2 monolayer and bilayer, 2H (trigonal prismatic) or 1T (octahedral)
nanocarbon tmd --material MoS2 --layers 1 --phase 2H --out out/mos2_mono
nanocarbon tmd --material MoS2 --layers 2 --stacking 2H --out out/mos2_bi

# Bulk crystal, 2H or 3R
nanocarbon tmd-bulk --material MoS2 --stacking 2H --out out/mos2_bulk

# Nanoribbon with a chosen zigzag edge chemistry
nanocarbon tmd-ribbon --material MoS2 --width 8 --termination metal --out out/mos2_rib

# Rolled (40,0) nanotube
nanocarbon tmd-tube --material MoS2 --n 40 --m 0 --out out/mos2_nt

# Helical coil — a swept tube, so the atom count follows the coil radius
nanocarbon tmd-coil --material MoS2 --n 30 --coil-radius 220 --pitch 90 \
    --turns 0.25 --out out/mos2_coil

# Schwarzite on a minimal surface. --parity trades M/X alternation
# against bond strain; 'split' makes every ring even.
nanocarbon tmd-schwarzite --material MoS2 --kind primitive --cell 36 \
    --parity flip --out out/mos2_sw

# Branched tube: L, T, Y or X. Sphere-like, so 'split' reaches a
# perfectly alternating net — hence the default.
nanocarbon tmd-junction --material MoS2 --kind Y --tube-radius 12 \
    --arm-length 26 --out out/mos2_y
```

Stacks of 2D layers — twisted or aligned, and mixing families freely:

```bash
# Twisted bilayer graphene. The angle is snapped to the commensurate
# series and the achieved value reported; 1.1 gives the 1.0845° magic angle.
nanocarbon twist --layer graphene --angle 21.8 --out out/tbg
nanocarbon twist --layer graphene --angle 1.1 --max-index 40 --out out/magic

# Graphene on hBN, twisted. The 1.8% mismatch is strained onto the top layer.
nanocarbon twist --layer graphene --top-layer hBN --angle 7.3 --out out/g_hbn

# Aligned stack, no moiré, so the cell stays primitive
nanocarbon stack --layers graphene hBN graphene --nx 2 --ny 2 --out out/sandwich
```

Every one of these prints an **sp2 verdict** alongside the measured bond
and angle statistics — `CLEAN`, `STRAINED` or `BROKEN`, with the reason.
It exists because "0 close contacts" is not the same as "physical": an
over-tight coil keeps its atoms apart while stretching its bonds to
1.69 Å, which is longer than even an sp3 C–C bond.

## Every structure as a unit cell, for DFT and periodic viewers

Every plane-wave code — Quantum ESPRESSO, VASP, CASTEP — and every
periodic viewer — VESTA, OVITO, XCrySDen — is **three-dimensionally
periodic**. There is no "molecule" setting: a molecule is a molecule in
a box big enough not to see its own images. So every structure here has
a unit cell, and what it becomes depends on how many directions it
genuinely repeats in:

| starts | examples | becomes |
| --- | --- | --- |
| 0D | fullerene, capped tube, junction | molecule in a box |
| 1D | (n,m) nanotube | tube period + vacuum |
| 2D | graphene, MX2 layer, twisted cell | slab + vacuum along z |
| 3D | schwarzite, nanotube network, bulk | already a unit cell |

Add `--unit-cell` to any build, or convert a file you already have:

```bash
nanocarbon fullerene --family C60 --freq 1 --unit-cell --out out/c60
nanocarbon tmd --material MoS2 --unit-cell --out out/mos2
nanocarbon unitcell some_structure.xyz --out out/converted --format qe
```
```
  cell        = 30.893 x 30.893 x 30.893 A, angles 90.0/90.0/90.0 deg
  periodicity = 3D, pbc (True, True, True), volume 29483 A^3
  density     = 0.041 g/cm3
  images      = >= 20.0 A apart across vacuum
```

In the GUI it is a button of its own — **Save unit cell (.cif) for
DFT…** — separate from the render bundle because it answers a different
question: the bundle is for looking at, this is for computing with.

Three things make it more than a `set_cell` call:

**A periodic axis is never touched.** Its lattice vector *is* the
physics; padding it would change the crystal rather than the box around
it. Only directions that do not repeat get vacuum.

**A non-periodic axis is rebuilt from the atoms, not padded.** A finite
builder's cell is already a bounding box with padding in it, so padding
that would compound the error every time the conversion ran. Converting
twice now gives the same cell as converting once.

**Convergence is measured across vacuum only.** The number that matters
is the nearest approach to a neighbouring image — but only across a
direction the structure does not repeat in. Counting every image is
exactly backwards: in a real crystal an atom *bonds* to its image, so a
nanotube's 1.42 Å contact along its own axis is the structure, not a
failure. Measuring all of them reported every correct periodic cell as
unconverged.

### Supercells

```python
from nanocarbon_lab.cell import supercell

big = supercell(gyroid, (2, 2, 2))          # 1502 -> 12016 atoms
```

`Atoms.repeat` would give the same atoms and the wrong metadata: it
copies `info` verbatim, so the supercell keeps the bond list, the ring
list and the ring census of a single cell. Nothing about the atom count
shows it, and three things downstream are quietly wrong — the preview
draws bonds on the first copy only, the JSON bundle exports a
connectivity covering an eighth of the atoms, and the Euler check calls a
sound 2×2×2 gyroid broken because the census no longer matches.

`supercell` re-indexes rather than re-guesses. Every bond appears once
per copy, and a bond that crossed a face joins two copies — which copy is
exactly what `bond_shifts` already computes. The result is what
`guess_bonds` would return on the supercell, without a bond tolerance
quietly changing the connectivity on the way. Rings are walked bond by
bond so one straddling a face comes out whole, and the Euler budget is
scaled by the number of copies, because it is a sum over rings.

Repeating a direction that carries vacuum rather than a lattice vector is
an error, not something to obey silently: the copies would sit inside
each other.

## Doping carbon: which heteroatom, how much, and where

**The host is always carbon.** Every builder returns pure carbon; doping
is an edit applied afterwards, and nothing is substituted unless you ask.

Fifteen heteroatoms are available, and the table is not just a longer
element list — each entry carries the site it occupies and the fraction
above which the placement stops describing a real material:

| site | elements | up to | what it means |
| --- | --- | --- | --- |
| **planar** | N, B | 20% | Within 0.15 Å of carbon and isoelectronic to within one electron. The only two that stay in the plane, and the only two that reach tens of per cent in real samples — past ~25% they order into BC3 and C3N4 rather than doping anything. |
| **puckered** | P, S | 5% | ~40% larger than carbon, so the site pulls out of the plane and turns sp3. |
| | Se, O, Si | 3% | Si is characterised atom-by-atom in STEM; substitutional O is uncommon, since oxygen on carbon usually means epoxide or carbonyl at a defect. |
| | Ge, Al | 2% | Isolated substitution only. |
| **vacancy** | Mn, Fe, Co, Ni, Cu, Zn | 1% | Single-atom catalysis. These belong in a vacancy with nitrogen around them — the M–N4 motif — not on a pristine lattice site. Substituting one for a carbon is a *starting geometry* for that, not the motif. |

The interfaces offer **1–15%**. Past an element's own ceiling you get a
warning, never a refusal — metastable and purely computational
structures are a legitimate subject, and refusing them would make the
package useless for the studies that need them. But going ahead silently
is how such a structure ends up in a figure:

```
10.0% Fe exceeds the ~1% that is physically meaningful — Fe is a
single-atom site: it belongs in a vacancy, usually with N around it, and
two adjacent ones are not a stable motif. Building it anyway; relax the
result before drawing conclusions from the geometry.
```

`nanocarbon dopants` prints the whole table with the reasoning.

**Co-doping** places several elements in one pass, so each fraction is of
the original carbon count rather than of what the previous species left:

```bash
# B and N as bonded pairs -- the BN-domain case
nanocarbon cnt-cap --rings 8 --freq 3 \
    --codope "N:0.04,B:0.04" --codope-affinity seek --out out/bn_pairs

# the same amounts, spread so no two dopants are bonded
nanocarbon cnt-cap --rings 8 --freq 3 \
    --codope "N:0.04,B:0.04" --codope-affinity avoid --out out/bn_spread
```

Both report the achieved fraction and the measured heteroatom-heteroatom
bond counts, which is how you check the affinity did what it says — `seek`
gives 29 dopant-dopant bonds on that tube, 29 of them between unlike
species; `avoid` gives 0.

### Placement: on the pentagons, or anywhere

Where a heteroatom sits matters as much as how many there are. On a
curved nanocarbon the pentagons are not decoration — they carry the
positive curvature, they are pyramidalised, and that pyramidalisation
makes them the most reactive carbons in the structure. A fullerene's
chemistry happens at its pentagons and a capped tube's happens at its
cap, so a nitrogen on a pentagon is a different object from one 40 Å away
on the cylinder.

```bash
nanocarbon cnt-cap --rings 6 --freq 2     --dopant N --dopant-conc 0.10 --dopant-site pentagon --out out/capN
```
```
  doping      = 6 N  (2.5% of all atoms, ring5)
                10.0% of the 60 5-ring sites
```

Both fractions are reported because they differ by a factor of four here
and quoting either alone reads as the other: `--dopant-conc` counts
against the **pentagon sites** under this placement, not the structure.

This needs no ring perception at all. Every mesh-based builder — capped
tubes, fullerenes, nano-onions, junctions, schwarzites, multi-wall tubes,
bundles — already records `info["rings"]` as the real atom indices per
ring, so the placement reads them directly. A plain `build_cnt` sheet has
no such metadata and says so rather than guessing; re-deriving rings from
coordinates on a curved shell is exactly the mistake the mesh machinery
exists to prevent.

`--dopant-site` also takes `random` (the default), `edge` and `bulk`.

```python
from nanocarbon_lab.dopants import dope_rings, ring_size_census

ring_size_census(cage)                      # {5: 60, 6: 60} for C60
dope_rings(cage, "N", ring_size=5, count=6, seed=0)
dope_rings(junction, "N", ring_size=7, concentration=0.1)   # the saddle
```

## Surface functionalisation: groups you can rebuild

Doping *replaces* a host atom. A functional group is *added on top of* a
surface — so unlike a dopant it applies to carbon, to a dichalcogenide
and to a stack alike. On an MX2 it attaches to the **chalcogen**: the
metal is buried between the two chalcogen planes and nothing can reach
it, which the builder enforces rather than suggests.

```bash
nanocarbon groups                       # what each group is, and its swaps

# an acid-treated tube: carboxyls on the open ends and defect sites
nanocarbon cnt-cap --rings 10 --freq 3 \
    --graft carboxyl --graft-where edge --graft-coverage 0.4 --out out/cooh

# fluorographene, at full CF stoichiometry
nanocarbon graphene --nx 5 --ny 5 \
    --graft fluorine --graft-coverage 1.0 --graft-face both --out out/cf

# thiols healing an MoS2 surface
nanocarbon tmd --material MoS2 --nx 4 --ny 4 \
    --graft thiol --graft-coverage 0.25 --out out/mos2-sh
```

### The library is composable, not a fixed menu

A hydroxyl is not a set of coordinates. It is *an oxygen on the surface,
a hydrogen on it at 108.5°* — and written that way, swapping the oxygen
for sulphur gives a thiol **with the right geometry**, because both bond
lengths are recomputed:

```bash
--graft hydroxyl --graft-swap O:S       # a thiol,   C-S 1.81 Å
--graft hydroxyl --graft-swap O:Se      # a selenol, C-Se 1.96 Å
--graft amine    --graft-swap N:P       # a phosphine
--graft methyl   --graft-swap C:Si      # a silyl
```

Store the Cartesians instead and that same swap leaves a sulphur sitting
at oxygen's 1.42 Å — a 0.4 Å error in the one bond the group is defined
by. So only the **angles** are stored; every length comes from the
covalent radii, which reproduce the literature across the whole library:

| bond | built | literature |
|------|-------|------------|
| C–O (alcohol) | 1.420 | 1.43 |
| O–H | 0.970 | 0.97 |
| C–S | 1.810 | 1.82 |
| C–N (aniline) | 1.470 | 1.47 |
| C=O | 1.221 | 1.23 |
| C–OH of an acid | 1.321 | 1.34 |
| C–F | 1.330 | 1.35 |

Swaps are restricted to the **same valence**. An -OH whose oxygen became
nitrogen is not a group with a different element, it is a group with a
missing bond — so oxygen reaches S/Se/Te, nitrogen P/As/B, carbon Si/Ge,
and hydrogen the halogens. Anything else is refused with the reason.

Ten groups ship: hydroxyl, carboxyl, carbonyl, aldehyde, amine, thiol,
methyl, nitro, fluorine, and the bridging epoxide. With the swaps, that
is most of the surface chemistry these materials actually undergo.

### Coverage is measured, not assumed

Ask for full coverage and you get what fits, with the shortfall and its
reason reported:

| group on graphene | achieved at 100% requested |
|-------------------|----------------------------|
| fluorine | **100%** — real CF stoichiometry |
| hydroxyl | 46% |
| epoxide | 31% of the *bonds* |
| carboxyl | 28% |
| methyl | 21% |

Each placement is tested against the wall, against the groups already
placed, and against their periodic images, trying twelve rotations about
the surface bond and keeping the roomiest. Fluorine only reaches CF in
the **chair** conformation, which is what `--graft-face both` builds: it
alternates by sublattice, so no two neighbouring carbons take the same
face. Alternating by any other rule stalls at 42%, because two fluorines
on adjacent carbons on the same side are 1.42 Å apart.

The epoxide ceiling is not steric at all — no two bridges may share a
carbon, so it is a maximum matching on the surface, and the report says
so rather than blaming a clash.

### Where the groups go

```bash
--graft-where all        # every surface atom (default)
--graft-where edge       # under-coordinated atoms: open ends, ribbon
                         # edges, vacancy rims — where oxidation happens
--graft-where defect     # any non-hexagonal ring
--graft-where ring:5     # the pentagons a cage carries its reactivity on
```

The last two read the rings the builder recorded; they raise on a
structure that has none rather than re-deriving rings from distances,
which is the failure `builders/fullerene_mesh.py` exists to prevent.

Graphene oxide is two grafts, and both are kept in the record:

```python
from nanocarbon_lab.functionalize import functionalize, describe_functionalization

go = functionalize(sheet, "epoxide", coverage=0.25, seed=1)
go = functionalize(go, "hydroxyl", coverage=0.2, face="both", seed=2)
print(describe_functionalization(go))     # both grafts, both coverages
```

## Nanocoils

`build_nanocoil` generates a helical CNT by mapping a straight `(n, m)`
segment onto a helix with configurable **coil radius** `R`, **pitch** `P`
and **number of turns**. The arc length is set exactly to
`n_turns · √((2πR)² + P²)` so the underlying CNT is neither stretched nor
compressed on average; bond-length distortion stays below ~`r_tube/R` (a
few percent for `R ≥ 25 Å`).

Parameters:

| Argument              | Meaning                                                        |
|-----------------------|----------------------------------------------------------------|
| `n, m`                | Chirality of the underlying CNT                                |
| `coil_radius`         | Helix radius (Å), must be ≥ 2× the tube radius                 |
| `pitch`               | Vertical advance per turn (Å)                                  |
| `n_turns`             | Number of helical turns (float — 1.5 gives 1½ loops)           |
| `stone_wales_density` | Fraction of bonds to SW-rotate, biased to the outer wall (≤0.02) |

Post-construction, apply `relax.harmonic_pre_relax` or an ASE calculator to
relieve the bending strain before DFT / MD.

```python
from nanocarbon_lab.builders import build_nanocoil
from nanocarbon_lab.relax    import harmonic_pre_relax

coil = build_nanocoil(n=6, m=6, coil_radius=25.0, pitch=12.0, n_turns=1.5,
                      stone_wales_density=0.005, seed=0)
harmonic_pre_relax(coil, steps=300)
```

## Pre-relaxation

`relax.relax_with_calculator(atoms, calc, algorithm='lbfgs', fmax=0.05)`
runs BFGS / L-BFGS / FIRE against any ASE calculator (LAMMPS via
`LAMMPSlib`, DFT, M3GNet / MACE / GAP…).

`relax.harmonic_pre_relax(atoms)` is calculator-free: it fixes the
topology once (bond graph via covalent radii), then minimises a
Hooke-spring potential toward `bond = 1.42 Å`. Handy for foams and
coils before handing the structure to a proper force field.

## Parameter sweeps and ML datasets

Any of the nineteen modes can be swept, not just nanotubes. Say what to
vary and the Cartesian product is built, exported and catalogued:

```bash
# Cost it first — a sweep is where a small mistake becomes an expensive one
nanocarbon sweep --mode "capped tube" --set freq=3 \
    --vary n_body_rings=4,6,8 --vary shape=straight,arc \
    --out out/study --dry-run

# Then run it, with an ML-ready features table
nanocarbon sweep --mode "capped tube" --set freq=3 \
    --vary n_body_rings=4,6,8 --dopant N --dopant-conc 0.03 \
    --dataset --out out/study
```
```
6 structures of mode 'capped tube' (carbon)
  atoms       = 160–540 each, 2100 in total
  capped_tube__n_body_rings4__shapestraight
  capped_tube__n_body_rings4__shapearc
  ...
```

`--vary` is repeatable and takes `name=v1,v2,...`; `--set` holds a
parameter fixed. Values are typed automatically, so
`--vary freq=2,3` sweeps integers and `--vary kind=Y,X` sweeps strings.

Four things this does that a hand-rolled loop usually does not:

**It costs the sweep before running it.** Three parameters at four values
each is 64 structures, and if each is a two-minute schwarzite that is two
hours. `--dry-run` prints the count, the predicted atom range and every
name, then stops.

**It rejects a mistyped parameter up front**, checked against the
builder's real signature — otherwise the estimate quietly falls back to
the default and the mistake surfaces as a `TypeError` on the first build,
hours in:

```
'capped tube' has no parameter(s) 'rings'. It accepts: bend_angle, bond,
defect_separation, defects, freq, ..., n_body_rings, ...
```

**Every structure gets its own derived seed.** A shared seed would put
the identical defect pattern in every structure of the dataset — the one
thing a training set must not have, since the model would learn the
pattern rather than the physics.

**It works for every mode because it is built on `jobs.py`**, the same
mapping the GUI and the CLI use. Adding a mode there gets it a sweep for
free; there is no `batch_schwarzite_sweep` to write.

`workflows.write_ml_dataset(jobs, root)` runs a batch of jobs and writes:

* `structures/<name>.xyz` (extended XYZ per structure),
* `features.csv` with one row per structure — composition, density,
  dimensionality, mean coordination, ring statistics (3 through 8) and
  per-element counts — ready for scikit-learn / pandas ingestion,
* `manifest.json` with validation outcomes and `atoms.info` payloads.

## Analysing a structure someone else made

Everything this framework builds records what it did. A file from another
code records nothing, so `nanocarbon analyse` recovers what it can from
the coordinates — and keeps **what the file recorded**, **what was
measured** and **what was inferred** in separate sections, because
"pentagons: 12" reads the same whether a builder placed twelve pentagons
or a distance cutoff guessed them.

```bash
nanocarbon analyse relaxed.xyz
nanocarbon analyse POSCAR --tolerance 0.25      # tighter bond cutoff
nanocarbon analyse structure.cif --json out/analysis.json
```

In the GUI, **Analyse a file → Open structure file…** does the same and
loads the structure as the current one, so every other button — export,
unit cell, Blender render, grafting a group onto it — then applies to it
exactly as to something built in the app.

```
schwarzite.xyz: C1134, 1134 atoms

MEASURED  (true of the coordinates)
  composition   C 100.0%
  C-C            1701 bonds  1.340 / 1.420 / 1.519 Å  (std 0.0223)
  C coordination  1134x3
  density       0.5834 g/cm3

INFERRED  (a rule, not a fact; bond cutoff = radii sum + 0.3 Å)
  shape         3D bulk  — periodic in all three directions, with no
                vacuum gap along any of them.
  cell says     pbc [True, True, True], of which [0, 1, 2] really repeat
  rings         {5: 41, 6: 457, 7: 65}  sum(6-n) = -24
                [faces of the embedded surface]

RECORDED  nothing: no builder metadata in this file, so everything above
          is measured or inferred.

VALIDATION  passed
VERDICT  [sp2 carbon]  CLEAN: bonds, angles and spacings are all in the
         sp2 range.
```

Those ring counts are the *exact* ones the schwarzite builder recorded
before the metadata was stripped, and `sum(6-n) = -24` is the Euler
budget for genus 3.

### Rings are faces, not short cycles

For a trivalent surface — graphene, any tube, any cage, any schwarzite,
any junction — a ring is a **face of the embedded graph**, and the faces
can be read off exactly rather than searched for. What is not used, and
why:

| method | C60 | Y junction heptagons | verdict |
|--------|-----|----------------------|---------|
| face tracing | 5:12, 6:20 | **16 of 16** | exact; `F = E − V + 2 − 2g` holds |
| shortest-path rings | 5:12, 6:20 | 4 of 16 | misses large rings on a tiled surface |
| `networkx.cycle_basis` | reports 9- and 10-rings | — | answers a different question |

A heptagon every one of whose bonds also borders a hexagon is never the
*smallest* ring through any bond, so a shortest-path search never emits
it. Shortest-path rings are still the fallback for anything that is not a
trivalent surface — an MX2 sandwich, a bulk crystal, a molecule — and the
report always says which method ran.

A cell so small that two atoms are bonded through **more than one
periodic image** cannot be written as a simple graph at all. That is
detected and refused, rather than answered with a number that describes
nothing.

### Shape is measured, not read off `pbc`

Every plane-wave code writes a slab as `pbc=(True, True, True)`, because
that is the only periodicity it has. Trusting the flag would call it bulk
and then quote a density for the vacuum padding, so an axis counts as
periodic only when it also has no vacuum gap:

| structure | verdict |
|-----------|---------|
| graphene | 2D sheet |
| MoS₂ monolayer | 2D sheet, 3.13 Å thick |
| MoS₂ bilayer | 2D **slab**, 9.28 Å thick, 2 disjoint pieces |
| (6,6) nanotube | 1D tube |
| MoS₂ nanotube | 1D tube |
| MoS₂ ribbon | 1D ribbon |
| C60 | 0D cage |
| Y junction | 0D branched shell |
| multi-wall tube | 1D tube, 2 nested pieces |
| bundle | 1D tube, 7 pieces |
| schwarzite | 3D bulk |

A tube and a cage both have three large spans, so what tells them from a
solid is that they are **hollow** — the relative spread of the radial
distances, which needs no length scale to compare against.

A **decorated** structure is not a different structure. A nanotube
carrying 72 carboxyls has 288 extra atoms at assorted radii, enough for
the whole to read as a solid cluster — while every atom of its wall is
exactly where it was. Shape and rings both fall back to the backbone
(the graph 2-core, which strips each pendant group one atom at a time),
so a carboxylated tube is still reported as a tube, with the exact ring
census of its wall.

## Visualisation

```python
from nanocarbon_lab.viz import save_structure_png
save_structure_png(atoms, "coil.png", view=(20, 45))
```

Matplotlib-based 3D scatter with bond lines. Intended for quick QA —
for publication rendering export to `.xyz`/`.cif` and use OVITO / VESTA.

## Typical workflow

1. **Build.** Pick a builder and parameters; obtain an `ase.Atoms` with
   correct `pbc` and vacuum padding.
2. **Customise.** Compose `dopants.*` and `defects.*` — they return new
   `Atoms` objects and accept a `seed` for reproducibility.
3. **Validate.** `nanocarbon_lab.validation.run_basic_checks(atoms)` returns
   a structured report (errors, warnings, info dict). Exporters call this
   automatically and refuse to write bad structures unless `force=True`.
4. **Export.** Use `exports.qe.write_qe_input` or `exports.lammps.write_lammps`.
   Dimensionality, vacuum and k-mesh are inferred from `pbc` and the cell.
5. **Scale up.** Build a list of `workflows.BatchJob` (or use the
   `batch_cnt_sweep` helper) and call `workflows.write_dataset(jobs, root)`.
   You get one folder per structure and a `dataset.json` manifest with
   geometry, formula, validation outcome and export paths.

## Integration with QE and LAMMPS

### Quantum ESPRESSO

The writer produces a complete `pw.in` with `&CONTROL`, `&SYSTEM`,
`&ELECTRONS`, and, when relevant, `&IONS` / `&CELL`. `ATOMIC_SPECIES`,
`ATOMIC_POSITIONS`, `CELL_PARAMETERS` and `K_POINTS` cards are included.

Auto-detected from the structure:

| Detected                         | Effect                                |
|----------------------------------|---------------------------------------|
| 0 periodic axes                  | 1×1×1 k-mesh, `assume_isolated='mp'`  |
| 1 periodic axis                  | nₖ×1×1 along that axis                |
| 2 periodic axes                  | nₖ×nₖ×1, `assume_isolated='2D'`       |
| 3 periodic axes                  | full MP mesh                          |

Defaults: `ecutwfc=60 Ry`, `ecutrho=480 Ry`, `smearing='mv'`, PAW pseudos
(edit `QESettings.pseudopotentials` to override).

### LAMMPS

The writer produces a `data.lammps` (box, tilt factors if needed, masses,
atomic coordinates) and an `in.lammps` that performs:

1. Minimisation (`minimize`),
2. NVT equilibration (Nosé-Hoover),
3. Optional NPT stage.

Default pair style for pure-carbon systems: `airebo 3.0 1 1` with the
`CH.airebo` parameter file. Customise via `LAMMPSSettings`.

## Running the test suite

```bash
pytest -q
```

105 tests covering builders (including nanocoils and capped/defected
fullerene-CNTs), dopants, defects, topology, validation, exporters,
workflows, the GUI, and the bonus modules (relax / viz / ML dataset).

The capped-CNT tests assert **physical** quality, not only topology:
bond lengths in 1.30-1.55 Å, bond angles in 100-135 deg, and zero
non-bonded contacts below 2 Å, across straight, bent and defected cases.
GUI tests run headlessly under `xvfb-run` and skip cleanly when tkinter
or a display is unavailable.

## Capped & defected CNTs for rendering (Blender / journal-cover art)

Everything above builds **open, infinitely-periodic** tubes -- correct for
DFT/MD, but with no ends and no way to host a genuinely closed-shell
defect. `builders.build_capped_cnt` instead builds a **finite, fully
closed shell**: a straight or gently bent cylindrical body terminated at
both ends by hemispherical fullerene domes, with pentagon/heptagon/octagon
defects composed in on request -- meant for exporting to `.xyz` and
rendering in Blender (or another external tool) for illustration/cover
art, not for DFT input decks.

### Graphical interface

```bash
pip install -e ".[gui]"
nanocarbon-gui            # or: python -m nanocarbon_lab.gui
```

Eight structure types from one dropdown — **capped tube**, **coil
(relaxed)**, **fullerene**, **nano-onion**, **junction**, **schwarzite**,
**multi-wall** and **bundle** — with only the panels that apply to the
current one shown, in a scrolling column so nothing falls off a laptop
screen.

**Every number is typeable.** Each parameter is a slider *and* an entry
box, and the box accepts values outside the slider's comfortable range,
up to the builder's real limit. A coil radius of 37.5 Å is a perfectly
good request that no slider detent will land on; so is 640 Å.

**Builds can be cancelled.** They run in a separate process, not a
thread, precisely so that Cancel can terminate one — a coil spends
minutes inside numpy with nothing checking a flag, and Python cannot
safely interrupt a thread. If the environment cannot start a process
(a frozen executable, a restricted sandbox), the GUI falls back to a
thread automatically and says that Cancel is then only advisory.

**You are told the cost before you commit.** The estimate line predicts
the atom count — exactly for the seed-polyhedron modes, within a few per
cent for the meshed ones — and flags whether you are asking for a
tenth of a second or six minutes.

Twelve **presets** (C60, nano-onion, gyroid, Y junction, seven-tube rope,
CVD-rough tube, …) are one click away, and any parameter set can be saved
to and loaded from JSON. **Copy equivalent CLI command** puts the exact
`nanocarbon …` invocation on the clipboard, so anything found by dragging
sliders can be scripted, reproduced, or pasted into a methods section.

The preview colours atoms by ring type and can **hide ring sizes** —
switching the hexagons off is the fastest way to see where the curvature
actually went, since on a junction or a coil the 5s and 7s are a handful
of atoms buried in thousands. A **session history** keeps every build so
a promising result is not lost the moment you nudge the next parameter.

**Bonds that leave through a face are drawn as the short bonds they
are.** A bond list built under the minimum image convention records the
pair and not the cell the far atom is in, so a naive drawing puts a line
straight across the structure for every bond that crosses the boundary —
on a 1502-atom gyroid cell that is 131 lines up to 46 Å long, and it
looks like a rendering fault rather than what it is, a missing
subtraction. The preview subtracts it, so each of those bonds appears as
the 1.4 Å stub leaving the cell, and repeated copies join up seamlessly.
The **edge** switch hides them outright for a completely clean picture.

**Supercells.** Set the copies along x, y and z and the preview shows
them immediately; **Make supercell** then makes them real, so every
export button writes the supercell rather than the single cell. Only
directions that genuinely repeat are used — repeating a vacuum direction
would stack copies through each other, so a count there is ignored. The
bond list, the ring list and the ring census are carried over rather than
copied, which matters more than it sounds: `Atoms.repeat` copies metadata
verbatim, so a supercell built the obvious way keeps one cell's
connectivity while having eight times the atoms — the preview draws bonds
on one copy, the Blender bundle exports an eighth of them, and the Euler
check calls a sound structure broken. The atom count looks right
throughout.

The readout reports ring counts, the Euler check, wall or shell spacing
where it applies, achieved coil dimensions, the measured
bond/angle/contact statistics and the **sp2 verdict**. Errors appear in a
panel that can be read and copied, never a modal dialog — a modal blocks
the event loop and throws away the parameters you were about to fix.

Live hints do the arithmetic before you build: the coil panel reports how
much tube a given radius/pitch/turns consumes and what outer-wall strain
that implies (green / amber / red), taper included — a conical spring is
judged at its **tightest** end, since that is where the wall gives way.

`tkinter` is part of the standard library but ships separately on some
Linux distributions -- `sudo apt install python3-tk` (Debian/Ubuntu) or
`sudo dnf install python3-tkinter` (Fedora). The python.org installers for
Windows and macOS already include it. Everything the GUI does is also
available from `nanocarbon cnt-cap`.

#### Windows, step by step

1. Install **Python 3.10+** from [python.org](https://www.python.org/downloads/)
   (not the Microsoft Store build). Tick **“Add python.exe to PATH”** on the
   first screen of the installer. tkinter is included.
2. Unzip the project, then in PowerShell:

   ```powershell
   cd path\to\nanocarbon_lab
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev,gui]"
   nanocarbon-gui
   ```

   If PowerShell blocks the activation script, either run
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use
   `cmd.exe` with `.venv\Scripts\activate.bat` instead.
3. Optional, for rendering: install **Blender** from
   [blender.org](https://www.blender.org/download/). The Windows installer
   does **not** add Blender to `PATH`, so the GUI also searches
   `C:\Program Files\Blender Foundation\Blender *\blender.exe`
   automatically. If you installed it somewhere else (portable build, Steam),
   use the **“Locate Blender…”** button, or set a `BLENDER` environment
   variable pointing at `blender.exe`.

Command line on Windows is the same, with backslashes in paths:

```powershell
nanocarbon cnt-cap --rings 10 --target-radius 7.8 --defect stone_wales:2 --out out\demo
blender -b -P blender\render_cnt.py -- --xyz out\demo.xyz --json out\demo.json --style nature_dark --out out\cover.png
```

### Why the ring topology is guaranteed correct

A capped nanotube is topologically an **elongated fullerene**: a closed,
3-coordinate carbon shell. Euler's polyhedron theorem forces
`sum(6 - ring_size)` over every ring to equal exactly `+12`, always. In
this framework:

* **pentagons** carry positive curvature → **convex** points (the two end
  caps, 6 pentagons each, 12 total for a plain capped tube);
* **heptagons** carry negative curvature → **concave/saddle** points
  (paired with pentagons at a Stone-Wales 5-7-7-5 defect, or at a bend);
* **octagons** appear at a reconstructed divacancy (5-8-5: one octagon
  flanked by two pentagons).

Rather than editing the honeycomb lattice directly (easy to silently
build an invalid ring pattern), `builders.fullerene_mesh` works one level
down on the honeycomb's **triangulated dual** (each ring = one mesh
vertex; a degree-5/6/7/8 vertex *is* a pentagon/hexagon/heptagon/octagon).
Local defects become simple, providably-correct combinatorial edits
(`edge_flip` = Stone-Wales, `contract_edge` = divacancy) that can never
produce a topologically inconsistent structure -- see the module
docstring for the full construction and `tests/test_capped_cnt.py` for
the Euler-invariant assertions.

### Why the geometry is physically realistic

Correct topology is not enough: a structure can have perfect ring counts
and still be geometrically absurd. The shell is therefore relaxed against
a **valence force field** -- bond stretching toward 1.42 Å, *true* angle
bending toward 120 deg, and short-range non-bonded repulsion -- minimised
with L-BFGS using exact analytic gradients (verified against finite
differences to ~1e-9).

Two details matter, and both were found by measuring rather than
assuming:

* **A real angle term is essential.** Bond springs alone, or a 1-3
  *distance* proxy for angles, leave the sheet free to pyramidalise and
  fold: an earlier fixed-step relaxer produced near-perfect bond lengths
  alongside 66-164 deg bond angles and dozens of sub-2 Å contacts.
* **The mesh is smoothed before the dual is taken.** Barycentric
  subdivision yields quite unequal triangles; taking the dual first and
  moving atoms afterwards leaves hexagons so uneven that beyond ~1000
  atoms the optimiser cannot recover and the shell folds through itself.
  Projecting and Laplacian-smoothing the *mesh* onto the capsule first
  fixes this.

A clean capped tube now relaxes to **1.415-1.423 Å** bonds and
**107.8-120.0 deg** angles -- the 107.8 deg floor being exactly the
interior angle of the cap pentagons, which is the correct physical answer.
Every structure carries its own measured statistics in
`atoms.info["geometry"]`, so you can assert on quality instead of
trusting the builder.

### Diameter is quantised, not free

The body circumference must fit a whole number of hexagons, so the radius
follows from `freq`: `R = 5 * freq * sqrt(3) * bond / (2*pi)`, about
`1.96 * freq` Å. This is the same constraint that fixes a real `(n, m)`
nanotube's diameter from its chiral indices. Pass `target_radius` to have
the nearest realisable `freq` chosen for you, then read back
`atoms.info["radius"]`.

```python
from nanocarbon_lab.builders import build_capped_cnt
from nanocarbon_lab.exports import write_render_bundle

cnt = build_capped_cnt(
    n_body_rings=12,          # body length
    target_radius=7.8,         # Å -- picks freq=4; exact value reported back
    bend_angle=0.4,             # radians, 0 = straight (max 1.0)
    defects=[
        {"type": "stone_wales", "count": 2},  # 5-7-7-5 pairs
        {"type": "divacancy", "count": 1},     # 5-8-5 (octagon)
    ],
    seed=7,
)
print(cnt.info["ring_counts"])  # e.g. {5: 18, 6: 938, 7: 4, 8: 1}
print(cnt.info["geometry"])     # bond/angle/contact statistics
write_render_bundle(cnt, "out/cnt_cap/demo")  # writes demo.xyz + demo.json
```

Or from the CLI:

```bash
nanocarbon cnt-cap --rings 12 --target-radius 7.8 --bend-angle 0.4 \
  --defect stone_wales:2 --defect divacancy:1 --seed 7 \
  --out out/cnt_cap/demo
```

### Curved, coiled and randomly meandering tubes

`shape=` sweeps the whole tube along a 3D centreline — `"arc"`,
`"s_curve"`, `"helix"` or a seeded `"random"` meander (`"straight"` is the
default). `waviness` (0–1) sets how far the path wanders and
`shape_points` how many wiggles it has.

```bash
nanocarbon cnt-cap --rings 40 --freq 2 --shape random \
  --waviness 1.0 --shape-points 10 --seed 11 --out out/wavy
```

**How curved a tube can be is set by physics, not by taste.** The outer
wall of a bent tube is stretched by roughly `r_tube × κ`, so the builder
computes that strain and trims the path's amplitude until it fits a
budget, rather than letting you request something the lattice cannot
survive. Measured on a 3200-atom tube:

| strain | outcome |
|---|---|
| ~8% (default) | clean sp2: 1.33–1.51 Å bonds, no close contacts |
| 12–16% | bonds stretched but structure intact — fine for artwork |
| ≥20% | bonds past 1.6 Å; no longer physically meaningful |
| ~100% | 2.2 Å "bonds" and overlapping atoms |

Raise `max_strain` past 0.15 and the builder warns you that you have left
the physical regime. Since strain is `r_tube × κ`, **a thinner, longer
tube curves far more dramatically at the same strain** — for a strongly
meandering cover image use a low `freq` and a high `rings` (e.g.
`--freq 2 --rings 40`) rather than turning `waviness` up on a fat tube.

Two implementation details matter and are unit-tested: the path is
parameterised by **arc length** (otherwise the tube stretches where the
spline runs fast), and the cross-section is carried by a
**rotation-minimizing frame** rather than a Frenet frame — the Frenet
normal flips 180° at every inflection point, and a random meander is full
of them, which would shear the tube apart.

Bending via `bend_angle` (a single planar arc, kept for compatibility) is
imposed as an arc-length-preserving sweep after the straight relaxation,
then re-relaxed with both caps restrained. Past roughly
0.6 rad the outer wall is visibly stretched -- which is real elastic
strain -- and beyond 1.0 rad the request is rejected outright, because a
real nanotube buckles into a localised kink rather than straining
uniformly, and this smooth-arc model does not represent that.

This writes `demo.xyz` (plain XYZ, readable by any molecular viewer) and
`demo.json` (a sidecar with explicit bonds and per-atom ring membership,
consumed by the Blender pipeline below to colour pentagons/heptagons/
octagons differently).

### Composing several structures into one figure

`nanocarbon scene` arranges finished structures -- anything this package
built, or any file ASE reads -- into one file for VESTA or Blender:

```bash
nanocarbon scene c60.xyz tube.xyz particle.xyz \
  --label cage --label tube --label NP \
  --layout row --gap 8 --rotate tube:0,90,0 --out out/figure
```

It writes `figure.xyz`, `figure.json`, `figure.cif` and a `figure.txt`
report. Four layouts (`row`, `stack`, `grid`, `circle`), then per-item
`--translate ITEM:X,Y,Z`, `--rotate ITEM:RX,RY,RZ` and `--scale ITEM:S`
on top, where `ITEM` is a label or its position on the command line. The
GUI has the same thing as a panel: collect the structure in the preview
or files from disk, nudge and turn whichever row is selected, then
**Compose → preview**, which makes it the current structure so Export and
Render apply to it.

**What comes out is an illustration, not a structure.** The items are
placed where they look right, there is no relaxed interface between any
two of them, and nothing about the gaps is physics -- so it is marked
`is_illustration`, the report says so in its first line every time, and
it must not be quantified, relaxed or handed to a DFT code.

What it does get right is the connectivity: each item's recorded bonds
and rings are **carried and re-indexed, never re-guessed**. Re-running a
bond search over the whole scene would invent bonds between structures
that merely sit 4 Å apart, which is the one thing a composition must not
claim. Each atom keeps its item index as an ASE tag, which is what
`--colour-by structure` reads.

Three things the report tells you about, each of which was a measured
failure rather than a worry:

* **The gap you ask for is the gap you get**, to about a tenth of an
  Ångström for `row`, `stack` and `grid`. Spacing is measured between the
  items' *oriented* bounding boxes; the first version used bounding-sphere
  radii and ignored rotation, and a requested 8 Å came out at 17.9 Å in a
  row and 23.3 Å in a grid. `circle` spreads items round a ring, so there
  the gap is a floor rather than a target.
* **Bonds that left a periodic cell are dropped, and counted.** A
  composition is finite, so the image such a bond reached into is not in
  the scene; drawn from the raw coordinates one of them was a 12.4 Å line
  across a (5,5) tube whose every real bond is 1.42 Å. Repeat a periodic
  item before composing it if you want its seam filled in.
* **A scaled item has non-physical bond lengths**, which is a legitimate
  choice for a figure and is recorded as one.

### Rendering in Blender

`nanocarbon_lab/blender/` is a small, self-contained Blender Python
pipeline. It needs `bpy`/`bmesh`, which come either from a Blender
application or from the `bpy` wheel on PyPI -- so there are two ways to
run it, and the second needs no Blender installed at all:

```bash
pip install "nanocarbon_lab[render]"        # Blender as a Python module
python nanocarbon_lab/blender/render_cnt.py -- --xyz ... --out cover.png
```

The GUI uses whichever is available and says which, so its render button
works on a machine with no 3D software on it. Through a Blender
application instead:

```bash
blender -b -P nanocarbon_lab/blender/render_cnt.py -- \
  --xyz out/cnt_cap/demo.xyz --json out/cnt_cap/demo.json \
  --style nature_dark --mode ballstick \
  --out out/cnt_cap/cover.png --resolution 2000 2400 --samples 256
```

* `--mode ballstick` builds coloured spheres + cylinders (good for
  close-ups where the lattice/defects should read clearly);
  `--mode surface` instead skins the bond graph into one continuous
  glossy tube (Blender's Skin + Subdivision modifiers -- good for wide
  macro shots where the tube's silhouette is the hero); `--mode both`
  does both.
Or, without remembering any of that, through the CLI -- which finds
Blender (or the `bpy` module) itself:

```bash
nanocarbon render out/cnt_cap/demo.xyz --style paper_figure \
  --colour-by element --background solid --out out/figure.png
nanocarbon render --list-styles          # all twelve, with their defaults
```

* `--mode ballstick` builds coloured spheres + cylinders (good for
  close-ups where the lattice/defects should read clearly);
  `--mode surface` instead skins the bond graph into one continuous
  glossy tube; `--mode both` does both.

### Style, colour and background are three independent choices

They used to be one: a style carried its colouring, so ring colouring
could not be turned off, and it carried its backdrop, so "this look on
white for the paper" needed a second style.

| option | what it decides |
|---|---|
| `--style` | the *character* of the surfaces: metallic, roughness, clearcoat, which shader, the lights, the lens |
| `--colour-by` | what the colour **means**: `ring`, `element`, `structure`, `uniform` |
| `--background` | the backdrop: `gradient`, `solid`, `transparent`, `studio` |

Leave `--colour-by` out and each style's own default applies -- a cover
style keeps ring colouring, a figure style takes element -- and a style
survives a recolour: element colours inside `gold_nanotech` give a
gold-finish oxygen rather than a flat primary.

`--colour-by ring` is what this pipeline always did, and it is the right
answer for a defected tube and a poor one almost everywhere else. On a
closed C60 every atom sits on a pentagon, so the picture said "all
pentagons" about twelve pentagons and twenty hexagons; on a doped shell
or a composition of three structures it said nothing at all. Two things
follow from the choice automatically: bonds are drawn as two half
cylinders when the colour belongs to the atom (a C–O bond in carbon's
grey says the oxygen is carbon), and atom radii follow the element when
the colour does.

### Twelve styles

Run `nanocarbon render --list-styles` for the current list with each
one's backdrop and default colouring. The five journal looks are
unchanged; seven are new, and four of those use a shader a Principled
BSDF cannot express by parameter alone.

| style | mood |
|---|---|
| `nature_dark` | matte-black void, single dramatic key + cool rim light, near-black graphite body, glowing defect accents |
| `acs_nano_vivid` | saturated blue-magenta gradient backdrop, glossy clear-coated colour, punchy 3-point lighting |
| `small_minimal` | clean white seamless backdrop, large soft studio lights, matte pastel body |
| `blueprint_technical` | deep navy void, thin glowing emissive bonds/defects, circuit-diagram mood |
| `gold_nanotech` | warm near-black backdrop, polished gold/bronze metal, 3-point studio rig |
| `paper_figure` | flat white, element colours, soft even light, no depth of field -- a manuscript figure, not a cover |
| `electron_micrograph` | greyscale, hard raking light; defaults to **uniform** colour, a micrograph that colour-codes its defects being a drawing again |
| `glass_cryo` | **refractive glass**, so the far side of a cage shows through the near one; 512 samples, which is what caustics need |
| `clay_studio` | matte **clay** on a studio sweep with a floor to sit on; purely diffuse, no specular at all |
| `neon_cyber` | black field, the body and bonds are themselves **emissive** |
| `toon_schematic` | flat banded **toon** shading, for a slide or a thumbnail |
| `transparent_overlay` | no background at all, with a **shadow-catching** floor so the subject keeps its contact shadow when composited |

Styles are plain dataclasses in `blender/styles.py` with no Blender
dependency, so they are editable and testable outside Blender -- as is
`blender/bundle.py`, which decides which colour each atom gets.

* `--floor` / `--no-floor` add or remove the ground plane. Left out, the
  style decides; a `studio` background brings one.
* `--transparent-background` gives a PNG you can composite over other
  art (`--background transparent` does the same and adds the shadow
  catcher). Drop `--samples` to use the style's own default.
* `--atom-scale` and `--bond-scale` multiply the radii.

### Periodic structures: the bonds that cross the cell

A bond list records the pair `(i, j)` and not which *image* `j` was in,
so drawn from the raw coordinates a bond across a cell face is a line as
long as the cell. On a 920-atom super-graphene cell that was **70 of its
1380 bonds, up to 41.1 Å** against a real bond of 1.41 — five per cent
of the bonds drawn as girders across the picture.

```bash
nanocarbon render net.xyz                 # --seams stub, the default
nanocarbon render net.xyz --seams drop    # leave them out entirely
```

`stub` draws a half-bond pointing the way the structure continues, which
is what a crystallographic viewer draws at a cell face. The sidecar
carries the cell, so the image is recovered rather than guessed.

### Colour by depth, and the surface model

```bash
nanocarbon render net.xyz --colour-by depth
nanocarbon render net.xyz --model surface
```

On an all-carbon net `element` is one hue and `ring` is nearly all
hexagons. `depth` grades each atom along the structure's **own** longest
axis (by principal component, so a diagonal structure is still graded
along its length), on a viridis ramp that is monotone in brightness —
so the figure keeps its ordering when it is printed in black and white.

`surface` is now one of the models rather than a separate flag: at a
thousand atoms the thicket of sticks hides the shape.

### Mesh detail, and why the spheres were faceted

`sphere_subdiv` was fixed at 2 — **80 triangles per atom**, visibly
faceted on anything that fills the frame:

```bash
nanocarbon render cage.xyz --detail ultra    # 5120 faces/atom
nanocarbon render net.xyz                    # chosen from the atom count
```

| level | faces per atom | bond sides |
|---|---|---|
| `low` | 80 | 8 |
| `normal` | 320 | 12 |
| `high` | 1280 | 20 |
| `ultra` | 5120 | 32 |

Left out, it follows the atom count: a 60-atom cage gets `ultra`, a
1200-atom net `normal`, a 7500-atom one `low`. That is not a compromise
— it is the right answer. 2000 atoms at subdivision 5 is ten million
triangles before a single bond is drawn, and an atom three pixels across
looks identical at every level.

### For superstructures (900–2000 atoms)

Four presets, because at that size three defaults have to change
together: the atoms shrink (or the picture becomes a wall of spheres),
the depth of field opens (a lattice at f/2 is a blur with a sharp band
through it), and the colour comes from curvature rather than the
element (an all-carbon net by element is one grey mass).

| style | what it is |
|---|---|
| `lattice_dark` | rim-lit against black, so the struts separate by their edges |
| `lattice_depth` | haze in the air, so the far side fades — atmospheric perspective is the only depth cue that survives repetition |
| `lattice_blueprint` | **no spheres at all** (licorice) on a glowing grid: for a figure about connectivity |
| `lattice_studio` | flat even light on white, no accent, no bloom |
| `porous_depth` | graded through its own thickness, back-lit with haze — you can see *into* it |
| `membrane` | the net as one translucent **surface**, lit from behind: for transport, sieving, surface area |
| `catalyst_stage` | dark metal on a lit stage with a floor grid and motes; built for `--model auto`, so a metal phase is solid against the open support |

### Ball-and-stick, space-filling — or both at once

```bash
nanocarbon render cage.xyz --model ballstick    # a lattice
nanocarbon render np.xyz   --model spacefill    # a metal particle
nanocarbon render np.xyz   --model auto         # both, in one picture
```

| model | what it draws |
|---|---|
| `ballstick` | spheres at display radii joined by sticks — right for a lattice, where the connectivity *is* the subject |
| `spacefill` | spheres at their real **van der Waals** radii, no sticks — the shape the structure actually occupies |
| `auto` | **space-filling for metals, ball-and-stick for everything else** |
| `licorice` / `wireframe` | sticks only, thick or thin |

`auto` is the one that matters. A carbon-coated gold particle comes out
as a **solid metal core inside an open carbon cage**, which is what it
is — and `auto` draws no stick into a space-filling atom, because it
would start inside a sphere of its own radius and come out the far side,
and between two metals it is an invention anyway: a gold cluster's atoms
are packed, not bonded in pairs.

The radii are the real ones (Bondi; Alvarez 2013 for the metals), not
display radii scaled for taste — a space-filling model is *defined* by
atoms touching at their vdW contact.

### It renders anything with a bundle, not just carbon

The pipeline reads a **render bundle**, not a structure type — so
nanoparticles, compositions, dichalcogenides and anything else a builder
writes all go through the same path:

```bash
nanocarbon render np.xyz    --style cosmos  --colour-by element
nanocarbon render trio.xyz  --style plasmon --colour-by structure
```

A nanoparticle is where `--colour-by element` earns its keep: an Au₄₉₀
core inside an N-doped graphitic shell is three elements and reads
instantly, where the same mode on a pure-carbon cage is one colour.

### Atoms and bonds are separate materials

They were not — whenever the colour belonged to the atom, the bonds
reused the atoms' materials, so glass atoms meant glass bonds:

```bash
nanocarbon render cage.xyz --colour-by element \
  --finish glass --bond-finish metal --bond-colour neutral
```

| `--bond-colour` | what the bonds do |
|---|---|
| `auto` | split where the colour belongs to the atom, the style's bond where it does not — the old behaviour, and the default |
| `atoms` | each half takes its own atom's colour |
| `style` | the style's single bond material throughout |
| `neutral` | one grey, so the atoms carry all the colour |

`--bond-finish` is independent of `--finish`.

### Quality: resolution and samples as one choice

```bash
nanocarbon render cage.xyz --quality print   # 2400 px, 512 samples
nanocarbon render cage.xyz --quality cover   # 4096 px, 1024 samples
```

`print` is 300 dpi across a single journal column with room to crop;
`cover` is 300 dpi across a full page. The preset scales the **longer**
side and keeps `--resolution`'s aspect ratio, so a cover asked for at
2000×2400 stays 5:6. They move together because a 6000 px frame at 64
samples is a big noisy picture and a 600 px one at 1024 is a slow
thumbnail.

### Finishes: glass, glow, metal, wax — on any style, any colour mode

A **finish** replaces every material's character and keeps its colour,
so it composes with the style and the colour mode rather than replacing
them:

```bash
nanocarbon render cage.xyz --colour-by element --finish glass
nanocarbon render cage.xyz --style cosmos --finish iridescent
nanocarbon render --list-finishes
```

| finish | what it is |
|---|---|
| `style` | leave the style's own character alone — the default |
| `glass` / `crystal` | refractive; crystal at diamond's index, so edges catch colour |
| `glow` / `neon` | a surface that also emits, or pure light with no surface |
| `metal` / `gold` / `brushed` / `chrome` | polished, gold under a tinted coat, anisotropic, mirror |
| `plastic` / `ceramic` / `clay` / `matte` | coated body, glazed, purely diffuse, velvet rim |
| `wax` | subsurface scattering — wax, jade, skin |
| `iridescent` | thin-film interference, colour shifts with the angle |
| `toon` | flat banded shading |

Colouring by element and then asking for glass gives a **glass carbon
and a glass oxygen, each still its own colour** — which is the point of
keeping the axes separate.

One number in there is not taste: a glass finish lifts a dark colour
toward white (`GLASS_TINT`). Transmitted light is multiplied by the base
colour at every bounce, so glass over carbon's element grey, through a
cage's near wall and far wall, comes out nearly black — soot, not glass.

### Cycles or EEVEE

**Every style renders in Cycles and always has** — a path tracer, with
real refraction, caustics and soft shadows. `--engine` is an override,
not a correction:

```bash
nanocarbon render cage.xyz --engine eevee     # seconds, for checking
nanocarbon render cage.xyz                    # Cycles, for the final
```

EEVEE is a rasteriser, so it needs a GPU context. Without one it does
not fail politely — it aborts the process — so the render script checks
for EGL first and falls back to Cycles with a note rather than dying.

### Cover art: angles, effects, space and iridescence

Five of the seventeen styles are built for a cover rather than a figure,
and each **brings its own effects**, because a style that is about a
laser should arrive with the laser:

| style | what it is |
|---|---|
| `model_kit` | a physical ball-and-stick kit on a bench: glossy moulded spheres, **matte white rods**, background thrown far out of focus |
| `clusters_on_sheet` | metal clusters on a lattice — warm gold packed spheres against a cold blue sheet on a glossy floor; defaults to `--model auto` |
| `clear_glass` | translucent blue-grey glass on a pale warm ground, the lattice receding into blur |
| `neon_violet` | deep blue-violet, magenta rim, a reflective grid and **real out-of-focus bokeh** behind |
| `teal_lab` | saturated red and cyan enamel on flat teal — the bright TOC-graphic register |
| `science_cover` | high-key, single subject, shallow depth of field on a pale graded ground — reads at thumbnail size under a masthead |
| `nature_nano` | near-black, one hard key from behind, body dark enough that the **rim light** is the drawing |
| `advanced_materials` | saturated, glossy, crowded with colour; element colouring, because these covers are usually about a composition |
| `acs_nano_studio` | the product shot: brushed metal on a seamless sweep, no accent colour, geometry carries the picture |
| `matter_section` | an inside-page figure: flat light, white ground, neutral bonds, no bloom or depth of field — for when a reviewer counts atoms |
| `cosmos` | the structure alone in deep space -- procedural starfield and nebula, polished gold with a tinted clear coat, bloom |
| `plasmon` | brushed **anisotropic** metal with standing-wave shells around it: for when the point is that something is *ringing* |
| `laser_probe` | a beam striking the structure in a hazy dark room, the shaft visible in the air |
| `electric_storm` | discharge -- filaments arcing over the structure against black, with a faint halo |
| `iridescent` | **thin-film interference**, so the colour changes with the viewing angle because it is computed as interference, not painted on |

`--no-style-effects` drops what a style brings; `--effect` adds more.

```bash
nanocarbon render cage.xyz --style cosmos --out cover.png
nanocarbon render cage.xyz --style nature_dark \
  --effect "laser:color=laser-green,azimuth=150" \
  --effect "arc:count=9" --effect resonance --effect glare
nanocarbon render --list-effects       # every effect and every parameter
```

Seven effects -- `laser`, `arc`, `resonance`, `orbit`, `halo`, `fog`,
`glare` -- each with its own parameters, written
`name:key=value,key=value`.

They are built as **light, not as lines**, which took three rewrites:
every filament tapers (Blender's spline radius channel), every one is a
hot thin core inside a wide faint sheath, and the arcs are **midpoint
displacement** — the way lightning is actually generated, with large
bends carrying smaller kinks. The first version used a random walk,
whose displacement is the sum of its steps, so it drifted smoothly and
read as a wire someone had bent. The halo is a **volume**: a surface
shell keeps the sphere's silhouette however it is tuned, so it reads as
a disc or a ring drawn round the structure. Colours take a name, a `#rrggbb` or
`r/g/b` with slashes (commas already separate parameters).

**Every distance is in subject radii, never Ångström**, so an effect
means the same thing on a 3 Å cage and a 90 Å network -- the property
the light rig already has, for the same reason. And most effects glow
without *lighting* the scene: an emissive object is a light source in
Cycles, so a dozen bright arcs do not only look like lightning, they
light everything. An arc is drawn over the picture; a laser, which
should illuminate what it hits, keeps `light=1`.

Backgrounds now include `space` and `nebula`, generated procedurally, so
nothing has to be shipped or found at render time and a 6000 px cover
still has stars that are points rather than blurs.

### The camera finds the angle, and frames the subject rather than a sphere

```bash
nanocarbon render fig.xyz --view auto      # the default
nanocarbon render fig.xyz --view hero --camera-fill 0.9 --lens 85
```

`--view auto` **measures** it: each candidate direction projects the
atoms and the one with the largest silhouette wins, which is the
direction that shows the most structure. A row of three structures is no
longer photographed down its own length and a nanotube is no longer seen
end-on. Named angles (`iso`, `hero`, `front`, `top`, …) remain for when
you want a specific one.

Framing is done on the **projected bounding box**, not the bounding
sphere. For a cage the two agree; for a 77 Å row the sphere is the
diagonal and backing off to fit it left the subject covering 0.56 of the
frame width against the 0.86 asked for.

### Finishing the scene in Blender yourself

```bash
nanocarbon render figure.xyz --open              # a live Blender window
nanocarbon render figure.xyz --save-blend figure.blend --no-render
```

`--open` builds the lights, camera, materials and background and then
hands the session over, because no number of presets replaces moving a
camera by hand. The GUI's **"Open scene in Blender…"** button is the same
thing, and it saves the `.blend` beside the bundle first so the session
can be reopened.

What lands in that `.blend` is every preset, unpacked and editable —
verified by saving one and reopening it:

```
engine   : CYCLES | samples: 320
objects  : ['Atoms', 'Bonds', 'Camera', 'Light0', 'Light1']
materials: mat_element_B, mat_element_C, mat_element_H, mat_element_N, mat_element_O
world    : Background, Output, TexCoord, TexVoronoi, ColorRamp, MixRGB, TexNoise, ...
```

One material per element (or per ring size, or per item) with its own
node tree, the lights at their scaled positions, the camera at the angle
that was chosen, and the starfield's full node graph in the world — all
of it ordinary Blender data to pull apart.

This one needs the Blender **application**: the `bpy` wheel is a full
Blender inside your interpreter and has no window, so asking it for one
says why rather than rendering headless and reporting success.

### Running the whole suite inside Blender

Blender runs Python, so it can run this package -- building and
rendering in one process rather than passing files between two:

```bash
blender -b -P nanocarbon_lab/blender/nanocarbon_blender.py -- --check
blender -b -P nanocarbon_lab/blender/nanocarbon_blender.py -- \
  --build "fullerene:freq=2" --style cosmos --out cover.png
blender -b -P nanocarbon_lab/blender/nanocarbon_blender.py -- \
  --scene a.xyz b.xyz --layout row --style plasmon --out figure.png
```

**Rendering an existing bundle needs nothing but Blender** -- that path
is numpy-only by design, and numpy is what Blender ships. *Building*
needs `ase`, `scipy`, `networkx` and `scikit-image` inside Blender's own
Python, and `--check` says which are missing and prints the exact
`pip install` line with that interpreter's path filled in:

```
Blender      : 5.0.1
Python       : 3.11.17 at /path/to/blender/python/bin/python3.11
  numpy    yes
  ase      NO
  render   ready
  build    needs ase, scipy, networkx, skimage
```

That check exists because the failure is otherwise an ImportError from
inside a 3D application, with nothing to suggest the fix is one install
into an interpreter you did not know you were using.

#### The framing and the lighting follow the subject

Two things in here were wrong in a way that only showed up at some
sizes, which is the worst way for a renderer to be wrong.

**The camera cropped.** The distance was a hardcoded `3.2 × radius`.
A camera's half-angle is `atan(sensor / 2f)`, so fitting a sphere needs
`radius / sin(that)` — 2.95 R at 50 mm, but 4.83 R at 85 mm and 5.10 R
at 90 mm. All but one of the styles use a longer lens than 50 mm, so all
but one cut the structure off at the frame edge. The distance is now
computed from the lens and the aspect ratio (Blender maps the sensor
onto the longer image axis, so a 2000×2400 cover clips vertically first).

**The lights did not scale.** They sat at the literal coordinates in the
style — about 10 units out — but those coordinates are Ångström. So the
rig stood outside a fullerene, level with a nanotube, and *inside* a
90 Å one, whose far side then got nothing. Measured subject luminance on
`nature_dark`: 0.50 on C60, 0.32 on a 25 Å tube, **0.04** on a 90 Å one —
a black subject on a black background.

Positions now scale with the subject and energies with the square of
that scale, which holds the irradiance at the surface constant. That is
the property a preset needs: the same style name should mean the same
look at every size. After the fix the same three structures measure
0.46 / 0.22 / 0.11, and none of the six style-size combinations crops.

## Junctions (L, T, Y, X) and schwarzites

Branched and sponge-like carbon comes from a different route than the
tube builder: an **implicit surface**, meshed and remeshed, with the
topology left to follow from the geometry.

```bash
nanocarbon junction --kind Y --tube-radius 6 --arm-length 22 --out out/yj
nanocarbon schwarzite --kind gyroid --cell 32 --out out/gyroid
```

```python
from nanocarbon_lab.builders import build_junction, build_schwarzite

y = build_junction("Y", tube_radius=6.0, arm_length=22.0, blend=4.0)
print(y.info["ring_counts"])   # e.g. {5: 50, 6: 443, 7: 38}
print(y.info["genus"])          # 0 — capped, so sphere-like

g = build_schwarzite("gyroid", cell=32.0)
print(g.info["genus"])          # 5 — five handles
print(all(g.get_pbc()))          # True — a real periodic cell
```

The pipeline is: signed-distance field → marching cubes → **isotropic
remeshing** → dual → valence-force-field relaxation. The remeshing step is
the one that matters. In the dual, **a mesh vertex of degree d becomes a
carbon ring of size d**, and raw marching cubes produces degrees from 3 to
9 — three-membered rings and nine-membered holes. Repeated
split/collapse/flip/smooth passes pull the degrees onto 6, leaving 5s and
7s only where curvature demands them.

Nothing tells the code that a Y junction needs heptagons. The branch is a
saddle, saddles carry negative Gaussian curvature, and that emerges from
the remesher as degree-7 vertices. Euler's theorem then holds on its own:

| structure | genus | `sum(6 - ring_size)` | character |
|---|---|---|---|
| capped tube | 0 | +12 | 12 pentagons close the two caps |
| L / T / Y / X junction | 0 | +12 | pentagons at arm tips, heptagons at the neck |
| gyroid unit cell | 5 | −48 | saddles everywhere; heptagons outnumber pentagons |
| Schwarz D unit cell | 9 | −96 | more handles, more heptagons |

Because a schwarzite is *supposed* to break the "+12" rule, the builder
reads the expected budget from the mesh's own Euler characteristic
instead of assuming it, and refuses to emit a structure that disagrees.

### Periodic schwarzite unit cells

`build_schwarzite` returns a **genuinely periodic** `ase.Atoms`
(`pbc=True`, cubic cell), not a clipped fragment: one period of the
surface is meshed and then welded onto itself across the cell faces, so
the tubes run out of one face and back in the opposite one exactly as in
the published structures. Tile it 2x2x2 to see the network continue.

Getting the textbook genus out of the mesh is the check that the weld
really closed:

| surface | genus | `sum(6 - ring_size)` | minimum cell |
|---|---|---|---|
| Schwarz P (`primitive`) | 3 | −24 | 30 Å |
| gyroid | 5 | −48 | 36 Å |
| Schwarz D (`diamond`) | 9 | −96 | 36 Å |

**Two corrections here, both from measuring rather than assuming**, and
together they are what fixed schwarzites coming out visibly defective.

*Annealing makes them worse, not better.* On a junction, a stray
pentagon–heptagon pair is genuine disorder and flip annealing helps
(39 → 14 on a Y). On a triply periodic **minimal** surface it is not
disorder at all: the surface saddles everywhere, and 5–7 pairs are the
mechanism by which a hexagonal net covers that Gaussian curvature.
Anneal them away and the remaining lattice has to stretch to cover the
same curvature instead. Sweeping every surface and cell size, the
`sp2 verdict` got monotonically worse with annealing:

| Schwarz P, 36 Å | 0 sweeps | 20 | 80 |
|---|---|---|---|
| stray 5–7 pairs | 41 | 12 | 9 |
| longest bond | 1.519 Å | 1.534 Å | 1.575 Å |
| verdict | **clean** | strained | broken |

So `build_schwarzite` defaults to `anneal_sweeps=0`, and the GUI turns
the shared annealing slider off when you switch to schwarzite mode. A
high stray count on these structures is a sign the surface is being
tiled correctly, not something to polish out.

*The minimum cells were too low.* They had been set at the point where
the mesh stopped tearing, which let through cells that passed the tear
gate and still relaxed to bonds well outside the sp2 range — Schwarz P
at 24 Å gives 1.328–1.560 Å, Schwarz D at 30 Å gives 1.343–1.586 Å. The
limits above are now the smallest cell whose *geometry* is not broken.
Bigger is better throughout: larger cells curve more gently, so if a
result still looks strained, widen the cell before anything else.

Two things make the periodic path work, and both were found by measuring
rather than assuming. **Everything downstream is minimum-image**: the
remesher, the dual, the relaxation and the geometry report all measure
across the cell seam, or a bond wrapping the boundary reads as a
cell-length stretch. And the **cell is relaxed along with the atoms** —
holding it fixed leaves the network unable to reach 1.42 Å bonds, which
on the denser Schwarz D surface showed up as 6 Å "bonds" and 28 atomic
overlaps.

Whether a given neck is resolved also depends on how the surface falls
between marching-cubes sample points, so an isolated `(cell, resolution)`
pair can fail where both its neighbours are fine — the gyroid at 26 Å did
exactly that. That is discretisation, not physics, so the builder retries
with a shifted grid before giving up.

### 3D interconnected nanotube networks

A schwarzite gets its negative curvature from a minimal surface — a
smooth sponge, straight nowhere. A **nanotube network** is the other
shape a 3D carbon architecture takes: straight tubes joined at discrete
nodes, which is what a template-grown or junction-assembled solid
actually looks like. Same implicit route, so the topology is still
derived rather than prescribed.

```bash
nanocarbon network --kind cubic --cell 40 --tube-radius 6 --out out/net
nanocarbon network --kind diamond --cell 70 --tube-radius 6 --out out/net_d
```

| net | nodes/cell | coordination | angle | genus | budget |
| --- | --- | --- | --- | --- | --- |
| `cubic` | 1 | 6 | 90° | 3 | −24 |
| `diamond` | 8 | 4 | 109.47° | 9 | −96 |

What the derivation buys, and the reason for building these implicitly
instead of gluing junctions together by hand:

* The straight sections come out **all-hexagon**, as a real tube wall is.
* The nodes come out with **heptagons**, because a node is a saddle and a
  saddle carries negative Gaussian curvature. Nobody puts them there.
* `sum(6 − n) = 6·χ` holds, and χ is fixed by the net's own topology, so
  the two are checked against each other rather than either being
  assumed.

Measured:

| build | atoms | rings | budget | bonds | contacts |
| --- | --- | --- | --- | --- | --- |
| cubic, 40 Å, r=6 | 1184 | 5:52, 6:462, 7:72, 8:2 | −24 = 6·χ ✓ | 1.346–1.518 Å | 0 |
| diamond, 70 Å, r=6 | 5156 | 5:184, 6:2100, 7:276, 8:2 | −96 = 6·χ ✓ | 1.342–1.550 Å | 0 |

The two nets are not interchangeable. Cubic joins three tubes at 90°,
the sharpest branch a graphitic sheet is ever asked to cover; diamond
joins four at 109.47°, the angle sp2 carbon wants anyway, so its nodes
are far gentler — at the cost of eight per cell, needing a much larger
cell and many more atoms.

`tube_radius` is **free here, not quantised**. A rolled (n,m) tube has
its diameter fixed by its indices; this wall is meshed, so the lattice
adapts to the radius instead.

The builder refuses a cell too small to leave a tube between the nodes,
and says which cell would work — below that the nodes grow into each
other and what comes out is a sponge, not a network of nanotubes:

```
cell=20.0 Å is too small for a 'cubic' network of 6.0 Å tubes: the struts
are 20.0 Å long and each node eats about 11.0 Å of either end, so nothing
recognisable as a tube is left between them. Use cell >= 28 Å, or a
narrower tube.
```

### Coils with real dimensions

`shape="helix"` takes `helix_radius` and `helix_pitch` in **Å**, and sizes
the tube to the coil's arc length rather than squeezing the coil onto
whatever tube you asked for — so the dimensions you request are the ones
you get, and `n_body_rings` is derived.

```python
coil = build_capped_cnt(
    shape="helix", helix_radius=60.0, helix_pitch=25.0,
    helix_turns=1.5, freq=2,
)   # 570 Å of tube, 6.6% wall strain
```

Because the other shapes are qualitative, they get trimmed to the strain
budget; a coil given explicit dimensions is a specification, so it is
honoured and the resulting strain is **reported and warned about**
instead. That matters here: outer-wall strain is `r_tube / R_coil`, so a
25 Å coil around a 4 Å tube is already at 16% and visibly degrades. Real
carbon nanocoils have coil radii of hundreds of Å for exactly this
reason.

### Two ways to bend a tube, and when to use each

`build_capped_cnt(shape=...)` **sweeps** a finished all-hexagon tube onto
a curved centreline. The lattice is unchanged, so the bend is carried
entirely as elastic strain — and that is a hard geometric fact, not a
relaxation failure: a pure-hexagon tube bent onto an arc *must* have a
longer outer wall than inner. On a 90 Å coil around a 5.9 Å tube, 6.5%
path strain leaves bonds spanning 1.33–1.51 Å, and weakening the
positional restraints only lets atoms wander (1 Å drift) without
recovering a hundredth of an Ångström of bond length.

`build_coil` / `build_swept_tube` take the **implicit** route instead —
the same one junctions and schwarzites use. The curved tube is built as a
signed-distance surface, meshed, and remeshed; ring sizes then follow the
curvature, with pentagons on the compressed inner wall and heptagons on
the stretched outer wall, exactly as real coiled nanotubes relieve the
strain. Bonds come back to graphitic length.

```python
from nanocarbon_lab.builders import build_coil

coil = build_coil(coil_radius=30.0, pitch=20.0, turns=1.5, tube_radius=6.0)
coil.info["ring_counts"]            # e.g. {5: 85, 6: 1854, 7: 71, 8: 1}
coil.info["achieved_coil_radius"]   # measured off the relaxed atoms
```

| | swept (`shape="helix"`) | implicit (`build_coil`) |
|---|---|---|
| speed | seconds | minutes |
| caps | exact 6-pentagon domes | derived from the surface |
| tight curvature | bonds stretch out of range | absorbed by 5–7 pairs |
| dimensions | honoured exactly | radius honoured, pitch relaxes |

Use the swept route for gentle curves and when you need exact dimensions
fast; use the implicit route when the curvature is tight enough that the
`sp2 verdict` (printed by the CLI and shown in the GUI) reports
`BROKEN`. Budget minutes, not seconds: a 2800-atom coil takes about
6 minutes to mesh, remesh and relax. The GUI runs it on a worker thread
so the window stays responsive, and the tests that build one are marked
`slow` (`pytest -m "not slow"` skips them).

Two things about the implicit coil are worth knowing. Its pitch must
clear two tube walls plus a graphitic gap or the turns merge into one
solid, and the builder refuses rather than emitting that.

And ring topology encodes a tube's **curvature** but not its **torsion**.
So the coil radius comes back as asked — 29.4 Å measured against a
requested 30.0 — while the pitch is a soft mode free to move. How far it
moves depends on how hard the coil is working: a tight one (30 Å coil,
6 Å tube) opens from 20 Å to 26.7, while a gentler one (34 Å coil, 4.5 Å
tube) barely shifts, 20 Å to 22. `pin_ends=True` holds the axial length by
restraining the end caps, but it fights the relaxation where the network
is most distorted: the same coil then came out with 1.18–1.71 Å bonds and
three overlapping atom pairs, failing the quality gate the free
relaxation passes cleanly. The default is therefore to let the coil find
its own pitch and report it in `atoms.info["achieved_pitch"]`, rather
than hold a requested number at the cost of the chemistry.

**One honest limitation.** The remesher settles into a local minimum
containing scattered pentagon–heptagon pairs along the arms, beyond the
ones curvature requires — roughly 39 spurious pairs on a Y junction.
These are dislocations: topologically neutral, geometrically sound (bond
and angle statistics stay in range), and genuinely present in
CVD-grown junctions, so the structures are realistic rather than
idealised. Raising `remesh_iterations` barely helps (38 → 35 pairs for 5×
the work), but **flip annealing** does: `anneal_sweeps=80` takes a Y
junction from 39 pairs to 14–15 in about a second. Set `anneal_sweeps=0`
to keep the as-grown wall.

### Surface finish: smooth or CVD-rough, on purpose

Two independent knobs, on every builder and in the GUI's *Surface finish*
panel:

* `anneal_sweeps` — Metropolis flip annealing of the mesh. `0` keeps the
  as-remeshed defect population (rougher, as-grown); `80` removes the
  strays curvature does not require.
* `roughness` — RMS out-of-plane corrugation in Å, applied *after*
  relaxation by displacing each atom along its local surface normal and
  re-settling. Normal-direction displacement is the soft one; isotropic
  jitter merely strains bonds and gets undone. Topology is untouched.

Measured on a capped tube: σ = 0 → 0.001 Å radial RMS; σ = 0.3 → 0.133 Å
with bonds still at 1.387–1.469 Å; σ = 0.5 → 0.193 Å at 1.365–1.496 Å.
The wall looks CVD-grown and stays chemically valid throughout.

### Fullerene cages and nano-onions

A fullerene is the `half_length = 0` limit of the capped tube — a sphere
instead of a capsule — so it reuses the same dual/Euler/force-field
machinery. What is specific is the **seed**, because on a sphere the seed
decides which cage you get:

```python
from nanocarbon_lab.builders import build_fullerene, build_nano_onion

c60 = build_fullerene(freq=1, family="C60")     # 12 pentagons, 20 hexagons
onion = build_nano_onion(n_shells=3)            # C60@C240@C540, 840 atoms
```

| family | seed | series | atoms | radius step |
|---|---|---|---|---|
| `"C60"` | pentakis dodecahedron | GP(f,f), class II | 60, 240, 540, 960 | ~3.5 Å |
| `"C20"` | icosahedron | GP(f,0), class I | 20, 80, 180, 320 | ~2.0 Å |

Two seeds rather than one, because **C60 is not in the class-I series at
any frequency** — an icosahedron seed cannot produce the one fullerene
everybody actually wants. Both seeds are built as the convex hull of
points on the unit sphere, which is the honest way to triangulate a point
set on a sphere: the hull *is* the spherical Delaunay triangulation, so
the connectivity cannot be got wrong by hand-listing faces.

Measured, relaxed: C60 comes out at radius 3.52 Å (literature 3.55) with
every bond at 1.420 Å and angles spanning exactly 108.0°–120.0° — 108°
being the pentagon's interior angle, which is the right answer rather
than a coincidence.

The radius step is why `"C60"` is the default for onions. At ~3.5 Å per
frequency it lands within a tenth of an Ångström of graphite's 3.4 Å, so
C60@C240@C540 nests at the physical spacing with no fudge: **shell
spacing 3.48 Å, closest approach 3.37 Å**. The class-I series steps by
only ~2.0 Å and no `freq_step` combination reaches 3.4. (Contrast the
multi-wall *tube* below, where the lattice quantises radius in 1.96 Å
steps and 3.9 Å is the closest realisable wall spacing — the spherical
family is the luckier geometry.)

As with multi-wall tubes, shells are relaxed independently and then
nested: the covalent force field has no dispersion term, so what holds an
onion together is precisely the term the model lacks, and relaxing the
assembly as a whole would collapse the cages into one another. The
achieved spacing is measured and reported.

### Multi-wall tubes and bundles

```python
from nanocarbon_lab.builders import build_bundle, build_multiwall_cnt

mwcnt = build_multiwall_cnt(n_shells=3, inner_freq=3, n_body_rings=10)
rope = build_bundle(n_rings_across=1, freq=3, n_body_rings=10)   # 7 tubes
```

Neither is a new topology — each shell or tube is an ordinary capped
tube, so each pays its own 12-pentagon Euler budget and the assembly's
counts are simply their sum. What makes them their own objects is the
**van der Waals spacing**, which the covalent relaxation knows nothing
about, so the builders place independently-relaxed shells and *measure*
the separation rather than assuming it.

Measuring it correctly took two attempts worth recording. Excluding only
bonded pairs reported 2.29 Å (that is a pentagon's 1–3 diagonal);
excluding 1–2 and 1–3 pairs reported 2.79 Å (a hexagon's 1–4 diagonal).
Both are intra-wall distances that have nothing to do with the gap. The
separation is now measured **between known shell index ranges**, giving
3.41 Å for a MWCNT and 3.43 Å in a rope, and `nan` for a lone tube —
which is the honest answer when there is no second wall.

The lattice quantises tube radius in ~1.96 Å steps, so a MWCNT's wall
spacing cannot land on graphite's 3.35 Å exactly; `freq_step=2` gives
3.9 Å, the closest realisable value, and the achieved spacing is reported
in `atoms.info["wall_spacing"]`.

### Other free/open tools for this pipeline

Blender is the right choice specifically because the request was for
*artistic* control (arbitrary shaders, compositing, non-photorealistic
looks) -- but depending on what you need, these are worth knowing about
too, all free and open source:

* **[OVITO](https://www.ovito.org/)** (Basic edition is free) reads
  `.xyz` directly with zero setup and has a built-in ambient-occlusion +
  Tachyon ray-traced renderer that already produces publication-quality
  stills -- the fastest path from `.xyz` to a clean figure if you don't
  need Blender-level artistic control.
* **[Molecular Nodes](https://bradyajohnston.github.io/MolecularNodes/)**
  is a free, actively-maintained Blender add-on (geometry-nodes based)
  purpose-built for importing molecular/crystal structures with
  ball-and-stick or surface representations and node-based styling. This
  repo ships its own minimal `bpy`/`bmesh` pipeline instead (no add-on
  dependency, full control over the ring-type colouring described above),
  but Molecular Nodes is a strong alternative or complement if you want a
  GUI-driven workflow inside Blender.
* **VMD** + its Tachyon renderer is the traditional computational-chemistry
  choice, scriptable in Tcl, and widely used for MD trajectory rendering.
* **POV-Ray** is a free ray tracer some structure tools (incl. OVITO) can
  export directly to, useful for scripted/batch rendering without a full
  3D DCC tool.

## Transition-metal dichalcogenides (MoS2, WS2, …)

A TMD is **not** a decorated graphene. It is a three-plane X–M–X sandwich:
a metal layer between two chalcogen layers, held to its neighbours by van
der Waals forces alone. Almost nothing from the carbon side transfers —
the metal is six-coordinate rather than three, the bond is 2.4 Å rather
than 1.42, and there are no rings to count — so this lives in its own
`nanocarbon_lab.tmd` package with its own quality verdict.

```python
from nanocarbon_lab.tmd import (
    build_tmd_monolayer, build_tmd_layers, build_tmd_bulk,
    build_tmd_ribbon, build_tmd_nanotube,
)

mono   = build_tmd_monolayer("MoS2", phase="2H")        # 2D
bilayer= build_tmd_layers("MoS2", n_layers=2, stacking="2H")
bulk   = build_tmd_bulk("MoS2", stacking="2H")          # 3D
ribbon = build_tmd_ribbon("MoS2", width=8, termination="metal")   # 1D
tube   = build_tmd_nanotube("MoS2", n=40, m=0)          # 1D
```

### Pick the metal and the chalcogen, not a formula

Twenty-seven compounds ship with measured lattice constants, and you
choose them the way the choice is actually made — a metal and a
chalcogen, rather than hunting a formula in a long list:

```python
from nanocarbon_lab.tmd.materials import (
    material_for, available_metals, chalcogens_for,
)

material_for("W", "Se")        # WSe2
available_metals()             # Ti Zr Hf V Nb Ta Mo W Pt Sn
chalcogens_for("Sn")           # ('S', 'Se') — no tabulated telluride
```

| group | metals | with |
| --- | --- | --- |
| 4 | Ti, Zr, Hf | S, Se, Te |
| 5 | V | S, Se, Te |
| 5 | Nb, Ta | S, Se |
| 6 | Mo, W | S, Se, Te |
| 10 | Pt | S, Se, Te |
| 14 | Sn | S, Se |

The CLI takes either form, and the GUI's two dropdowns narrow the second
to what the first actually forms a compound with, so an impossible pair
cannot be selected at all:

```bash
nanocarbon tmd --metal W --chalcogen Se --out out/wse2
nanocarbon tmd --material WSe2 --out out/wse2     # same thing
```

`material_for` is deliberately a **lookup, not a constructor**. An MX2
that is not in the table is one whose lattice constants this package does
not know, and deriving them from covalent radii would produce a structure
that looks authoritative and is not. A missing pair says which way to
move:

```
No tabulated SnTe2. Sn is available with S, Se; Te is available with
Ti, Zr, Hf, V, Mo, W, Pt.
```

Some absences are chemistry rather than laziness. ReS2 and ReSe2 are
real and well studied but distort into diamond chains, and NbTe2 and
TaTe2 into a different pattern again; none of them is an ideal 1T or 2H
cell, so building them here would misrepresent them.

One number in the table looks wrong and is not: the platinum
dichalcogenides have a van der Waals gap of ~2.4 Å against MoS2's 3.0.
That unusually strong interlayer coupling is exactly why PtSe2's band gap
depends so sharply on layer count — do not "correct" it.

### Geometry is two numbers, and the third is derived

Each material stores the in-plane lattice constant `a` and the
chalcogen–chalcogen separation `h`. The M–X bond follows,
`d = sqrt(a²/3 + h²/4)`, rather than being stored alongside them — three
stored numbers is an invitation for them to disagree. For MoS2 that gives
**2.404 Å against the 2.41 Å usually quoted**, and the built bulk cell
comes out at a = 3.160 Å, c = 12.294 Å against the measured 12.29.

### Phases: what actually differs

| phase | metal coordination | chalcogen planes | typical |
|---|---|---|---|
| `2H` | trigonal prismatic | eclipsed, both over the same column | MoS2, WS2 (semiconducting) |
| `1T` | octahedral | staggered by 60° | TiS2, PtS2 (metallic) |
| `1T'` | distorted octahedral | staggered, metals dimerised | metastable MoS2 |

That is the whole difference: **where the bottom chalcogen plane sits**.
1T' adds a metal–metal pairing on top, and the builder reproduces the
2.80 Å Mo–Mo dimer against the undistorted 3.16 Å.

**On "tetragonal": no TMD has one.** 2H, 1T and 1T' all sit on a
hexagonal (or, for 1T', a slightly distorted hexagonal) lattice. What
varies between them is the coordination polyhedron around the metal, not
the crystal system — and the 2H/1T distinction is almost certainly what
is meant when a paper contrasts "the hexagonal phase" with another one.

### Stacking

`2H` (AA′) alternates a 180° rotation, `3R` shifts each layer by (1/3,
2/3) without rotating, `AA` is eclipsed. 2H and 3R both put the metal of
one layer over the chalcogen of the next and are **indistinguishable as
bilayers** — they diverge at the third layer, ABAB against ABCABC, which
is what makes them different crystals rather than different slabs.

### Ribbons: the edge is a chemical choice

Graphene's zigzag edge is just a zigzag edge. MX2's comes in two forms,
metal-terminated or chalcogen-terminated, and they differ in nearly
everything that matters — the metal edge is metallic and magnetic, and it
is what gives CVD-grown MoS2 its triangles. So `termination` is an
explicit argument, and a terminated ribbon is **deliberately
off-stoichiometry** (Mo₁₂S₂₀, not Mo₁₂S₂₄); the quality check is told to
expect that rather than calling it broken.

### Nanotubes: why MX2 tubes are big

Rolling graphene costs only bond bending. Rolling a TMD puts the outer
chalcogen plane on a larger circle than the inner one, and the strain is
geometric and unavoidable:

    outer plane strain = h / 2R

For MoS2 (h = 3.13 Å) that is **15.6% at R = 10 Å and 5.2% at R = 30 Å**.
This is the reason real MoS2 nanotubes are tens of nanometres across
where carbon ones are one — the same curvature costs far more. The
builder warns past 10% and the verdict reports the resulting bond spread.

### MX2 coils

A coil is a nanotube swept onto a helical centreline with a
rotation-minimizing frame. Carbon has two routes to a coil — sweep a
finished tube and carry the bend as elastic strain, or mesh the curved
surface so ring sizes follow the curvature. For a dichalcogenide only the
first is available, and that is chemistry rather than a missing feature:
the implicit route absorbs curvature by introducing odd rings, and an odd
ring in MX2 forces an M–M or X–X bond. Sweeping keeps every ring a
hexagon and every bond M–X, and pays in strain.

Two strains stack, and they have opposite cures:

| strain | formula | set by |
|---|---|---|
| roll | `h / 2R_tube` | the tube's own radius |
| bend | `R_outer × κ` | how tightly it is coiled, `κ = R/(R² + (p/2π)²)` |

Widening the tube cuts the first and **raises** the second, so they cannot
be minimised together — the coil radius is the free parameter. A (30,0)
MoS2 coil at R = 220 Å spends 10.4% on the roll and 7.6% on the bend; a
coil under 6% total is genuinely enormous, which is why the builder
reports both numbers separately rather than their sum. The atom count
follows the helix arc length, so it grows with the coil radius rather than
with anything that reads as a size: that same coil is 11 340 atoms at a
quarter turn.

### MX2 schwarzites

MX2 on a triply periodic minimal surface, periodic in all three
directions. `nanocarbon tmd-schwarzite --material MoS2 --kind primitive
--cell 36 --parity flip --out out/mos2_sw`.

An earlier version of this file said this was impossible because
pentagons are forbidden. Pentagons *are* forbidden — M and X alternate,
so only even rings are allowed — but that argument only rules out the
*sphere*. Negative curvature never needed pentagons: it needs
**octagons**, which are even. `sum(6 - n) = 6χ`, each octagon pays −2, so
Schwarz P (χ = −4) wants twelve. h-BN schwarzites in the literature are
built exactly this way.

Atoms sit at triangle centroids and bond across shared mesh edges, so
ring size equals mesh-vertex degree and the M/X question becomes "is
every degree even". Two moves get there, and they trade against each
other:

* an **edge flip** toggles four degrees at once, so with odd vertices
  sparse it can only shuffle them — it never reaches zero, but it adds no
  vertices and the geometry survives;
* an **edge split** toggles exactly the two vertices opposite the edge.
  That is the weight-two move that *does* reach zero, at one new vertex
  each, and enough of them crowd the surface with more sites than its
  area holds at spacing `a/√3`.

Measured on Schwarz P, MoS2 (all with zero atomic overlaps and
coordination 6/3 throughout):

| cell | `--parity` | atoms | homoelemental | X/M | M–X p95 | worst |
|---|---|---|---|---|---|---|
| 30 Å | `none` | 758 | 12.4% | 1.893 | 6.2% | 12.2% |
| 30 Å | `split` | 921 | **0.0%** | **2.0000** | 13.4% | 30.6% |
| 36 Å | `none` | 1066 | 11.1% | 1.978 | 3.9% | 8.4% |
| 36 Å | `split` | 1298 | 2.2% | 1.991 | 11.5% | 25.0% |
| 48 Å | `none` | 1856 | 10.4% | 1.994 | 2.4% | 4.6% |
| 48 Å | `split` | 2264 | 3.1% | 1.995 | 7.9% | 24.8% |

Two things worth reading off that table. **A perfectly alternating,
exactly stoichiometric MoS2 schwarzite exists** — the 30 Å split cell has
zero homoelemental bonds and X/M = 2.0000. And it is not guaranteed: even
degrees are a sphere result, and at genus 3 there are six more Z/2
classes that even-degree meshes sit on both sides of. When the repair
lands on the wrong side, the leftover bonds are a real **inversion-domain
boundary** — the line defect seen in grown MoS2 and h-BN — so the count
is reported rather than assumed away.

Larger cells curve more gently and cut the bond strain (p95 6.2% → 2.4%
from 30 to 48 Å) without much helping the parity, so the two knobs are
worth turning independently.

The verdict here does **not** go through the usual `tmd_quality`. That
finds bonds by distance, which is right for a slab and wrong on a saddle:
a 2.4 Å bond's cutoff reaches 3.0 Å and sweeps up non-bonded neighbours,
reading a sound cell as 4–8 coordinate metal. The builder keeps the real
bond graph and judges from that.

### Branched MX2 tubes: L, T, Y and X junctions

`build_tmd_junction` runs the schwarzite machinery over the *junction*
field instead of a minimal surface: capped arms fused at a blend radius,
marching cubes, isotropic remesh, then the same parity repair and
two-colouring before the X–M–X sandwich is hung off the net.

The topology is easier here than on a schwarzite, and for a reason worth
stating. A capped junction is sphere-like whatever its arm count — the
arms are handles-free tubes with caps — so `chi = 2` and the ring budget
is `sum(6-n) = +12`, exactly as for a fullerene. Positive curvature in a
binary compound is paid in **squares** (+2 each), the way MoS2's
nano-octahedron pays it, and the negative curvature at the crotch between
arms is paid in **octagons** (−2) and **decagons** (−4). No pentagon
appears anywhere, so no bond is ever forced to be homoelemental by ring
parity alone.

Genus 0 also means the parity repair has nothing left to fight: the
homology classes that keep a torus or a Schwarz P cell from being
perfectly bipartite do not exist on a sphere, so `parity="split"` reaches
exactly zero odd rings and the colouring is then exact. That is why the
default here is `split` and not the schwarzite's `flip`.

Measured, `tmd-junction --kind Y --tube-radius 12 --arm-length 26`:

| quantity | value |
| --- | --- |
| atoms | 3153 (Mo 1051, S 2102), X/M = 2.000 |
| genus / Euler | 0 / 2 |
| rings | 4:205, 6:664, 8:169, 10:15 |
| Euler budget | `sum(6-n) = 12 = 6*chi` ✓ |
| parity | split → 0 odd rings, 217 splits |
| homoelemental bonds | 0 / 3153 (0.0%) |
| coordination | metal 6–6, chalcogen 3–3 |
| verdict | STRAINED (p95 bond strain 7.3%) |

The residual strain is the sandwich bending over the crotch, not a
network fault — the bond graph is chemically perfect. `tube_radius` is
refused below `2*h` (6.3 Å for MoS2): thinner than that and the two
chalcogen planes of the sandwich meet on the axis.

```bash
python -m nanocarbon_lab.cli.main tmd-junction --material MoS2 --kind Y \
    --tube-radius 12 --arm-length 26 --out out/mos2_y
```

### Twisted bilayers and moiré superlattices

Two hexagonal sheets share a periodic cell only at special angles. For
integers `m > n ≥ 0`, `m·a1 + n·a2` in one layer is exactly as long as
`n·a1 + m·a2` in the other, so

```
cos θ = (m² + n² + 4mn) / (2(m² + mn + n²))
```

and the cell holds `m² + mn + n²` primitive cells **per layer**. That is
not a curiosity: `(2,1)` is 21.79°, and `(31,30)` is **1.0845° — the
magic angle** of twisted bilayer graphene, where the moiré bands flatten
and the system superconducts.

So a twist is not a free parameter. Ask for 1.1° and you get 1.0845°,
with 11 164 atoms and a 129.9 Å moiré period, because nothing periodic
exists in between. The builder snaps and reports both.

| request | achieved | (m,n) | cells/layer | atoms |
|---|---|---|---|---|
| 21.8° | 21.7868° | (2,1) | 7 | 28 |
| 13.2° | 13.1736° | (3,2) | 19 | 76 |
| 7.3° | 7.3410° | (5,4) | 61 | 244 |
| 1.1° | **1.0845°** | (31,30) | 2791 | **11 164** |

Layers are described uniformly, so any pair stacks: graphene, hBN, and
every dichalcogenide. Unlike layers have different lattice constants, so
a common cell needs one of them strained — graphene on hBN is 1.8%, which
is routinely modelled; graphene on MoS2 would be 28%, and that is refused
rather than silently returned.

`stack` is the untwisted counterpart: with every layer aligned there is
no moiré, the cell stays primitive, and an arbitrary number of layers
costs nothing.

### MX2 chemistry after the build

`tmd.modify` edits a finished structure's chemistry without touching its
geometry, so they compose in any order — build a tube, make it Janus,
alloy it, knock sulphur out of it:

* **Janus** (`make_janus`) — one chalcogen species on top, another
  underneath, as in MoSSe. Breaks the mirror symmetry, which switches on
  an out-of-plane dipole and piezoelectricity neither parent has. Which
  face a chalcogen belongs to is decided from its own outward direction,
  not from a global z, so this works on a **rolled tube** too: `side=+1`
  is the outer wall and `-1` the inner one.
* **Chalcogen vacancies** (`chalcogen_vacancies`) — the dominant point
  defect in grown MoS2. `paired=True` removes both sides of a site.
* **Alloys** (`alloy`) — Mo(1−x)W(x)S2 and friends, on either sublattice.
  The **achieved** fraction is reported, since nine metal sites cannot be
  split in half.
* **Antisites** (`antisites`) — a metal on a chalcogen site, as in
  sulphur-poor growth.

All four are on every `tmd-*` sub-command and in the GUI's **MX2
chemistry** panel — they are what a dichalcogenide actually undergoes,
where `--dopant` is meaningless (there is no carbon to replace):

```bash
nanocarbon tmd --metal Mo --chalcogen S --nx 3 --ny 3 --janus Se --out out/mosse
nanocarbon tmd --material MoS2 --alloy W --alloy-fraction 0.4 --out out/mowS2
nanocarbon tmd-tube --material MoS2 --n 40 --chalcogen-vacancies 6 --out out/nt
nanocarbon tmd-junction --kind Y --antisites 4 --out out/y_defect
```

Judging these needed a fix. `geometry_report` matched bonds and counted
sublattices against the two symbols naming the **parent** compound, and
every one of these edits introduces a third species — so a Janus MoSSe
had its Mo–Se bonds ignored and an Mo(1−x)W(x)S₂ alloy its W–S bonds.
Both came out under-coordinated, with X/M reading 1.00 and 3.60 against
a true 2.00, and all four correct structures were reported **BROKEN**.
Species are now classified by **role** — S/Se/Te are the X and
everything else the M — so a second metal or a second chalcogen counts
without being enumerated anywhere. A point defect is off-composition by
construction, so vacancies and antisites are exempted from the
stoichiometry check the way a deliberately terminated ribbon already
was.

## Repository layout

```
nanocarbon_lab/
├── builders/      # structure generators (CNT, graphene, ribbon, nanocoil, foam,
│                  #   capped/defected fullerene-CNTs: capped_cnt.py + fullerene_mesh.py)
├── dopants/       # substitutional chemistry
├── defects/       # vacancies, Stone-Wales, distortion
├── topology/      # networkx connectivity / rings
├── validation/    # structural checks
├── exports/       # QE + LAMMPS writers, plain XYZ + Blender render bundle
├── relax/         # ASE optimizers + harmonic pre-relaxation
├── viz/           # matplotlib 3D viewer / PNG exporter
├── workflows/     # batch generation + metadata + ML dataset
├── utils/         # constants, geometry, RNG
├── cli/           # command line
├── gui/           # tkinter desktop app (build, preview, export, render)
├── tests/         # pytest suite
└── examples/      # runnable example scripts

blender/           # Blender-side rendering pipeline (run via `blender -b -P ...`)
├── styles.py       # journal-cover style presets (pure Python, no bpy)
├── mesh_builder.py # bpy/bmesh: XYZ+JSON -> coloured ball-and-stick / smooth-surface mesh
└── render_cnt.py   # CLI driver: world/lighting/camera + render to PNG
```

## License

MIT.
