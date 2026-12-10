"""MOF catalogue, CIF import and checks (phases 1 and 2 of the MOF builder).

No real CIF is bundled (CSD licence), so the framework under test is built here: a
cubic Fe-C≡N-Fe lattice, a Prussian-blue-like coordination framework whose geometry
is known in closed form. Every check is then a property of that lattice -- an Fe with
six neighbours, one periodic piece of dimensionality 3 -- not a regression number.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from nanocarbon_lab.mof import (
    CATALOGUE,
    TAGS,
    MOFEntry,
    find,
    get_entry,
    layered,
    mof_quality,
    periodic_components,
    read_mof,
)
from nanocarbon_lab.mof.quality import bonds

FE_C, C_N, N_FE = 1.92, 1.15, 2.00
A = FE_C + C_N + N_FE                         # 5.07 Å: one Fe per cubic cell

CYANIDE = MOFEntry("cyanide-test", ("Fe",), "Fe", "CN", "pcu", 3, 3.0, {"Fe": (6, 6)},
                   "10.0000/test", None, "test")


def cyanide_framework(repeat=(1, 1, 1)) -> Atoms:
    """Fe at the cube corners, C≡N along +x, +y, +z: every Fe six-coordinate."""
    symbols, positions = ["Fe"], [[0, 0, 0]]
    for axis in np.eye(3):
        symbols += ["C", "N"]
        positions += [FE_C * axis, (FE_C + C_N) * axis]
    atoms = Atoms(symbols, positions=positions, cell=[A] * 3, pbc=True)
    return atoms.repeat(repeat)


def with_water(atoms: Atoms) -> Atoms:
    """One water molecule at the centre of the first cell."""
    centre = np.full(3, A / 2)
    water = Atoms("OH2", positions=[centre, centre + [0.76, 0.59, 0],
                                    centre + [-0.76, 0.59, 0]])
    return atoms + water


class TestCatalogue:
    def test_names_are_unique_and_dois_look_like_dois(self):
        names = [e.name for e in CATALOGUE]
        assert len(names) == len(set(names)) == 47
        assert all(e.doi.startswith("10.") for e in CATALOGUE)

    def test_coordination_is_given_for_metals_of_the_entry(self):
        for entry in CATALOGUE:
            assert set(entry.coordination) <= set(entry.metals)
            assert all(lo <= hi for lo, hi in entry.coordination.values())

    def test_lookup_by_alias_ignores_case(self):
        assert get_entry("cu-btc").name == "HKUST-1"
        assert get_entry("IRMOF-1").name == "MOF-5"

    def test_unknown_name_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="HKUST-1"):
            get_entry("MOF-9999")

    def test_layered_ones_are_the_2d_conductors(self):
        assert {e.name for e in layered()} == {
            "Ni3(HITP)2", "Cu3(HHTP)2", "Ni3(HIB)2", "Ni3(BHT)2", "Cu-BHT"}
        assert all("conductive" in e.tags for e in layered())

    def test_unchecked_dois_are_marked_not_hidden(self):
        unchecked = {e.name for e in CATALOGUE if e.doi_checked is None}
        assert unchecked == {"Ni-MOF-74"}

    def test_aliases_do_not_collide_with_names(self):
        keys = [e.name.lower() for e in CATALOGUE]
        keys += [a.lower() for e in CATALOGUE for a in e.aliases]
        assert len(keys) == len(set(keys))

    def test_every_tag_is_declared(self):
        for entry in CATALOGUE:
            assert set(entry.tags) <= set(TAGS), entry.name


class TestFind:
    def test_criteria_combine(self):
        hits = find(tag="co2", max_pore=6.5)
        assert {"CALF-20", "SIFSIX-3-Cu", "NbOFFIVE-1-Ni"} <= {e.name for e in hits}
        assert all("CO2" in e.tags and e.pore_A <= 6.5 for e in hits)

    def test_metal_and_dimensionality(self):
        assert {e.name for e in find(metal="Ca")} == {"UTSA-280"}
        assert find(dimensionality=2) == layered()

    def test_no_criteria_returns_everything(self):
        assert find() == CATALOGUE

    def test_unknown_tag_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="supercapacitor"):
            find(tag="graphene")


class TestPeriodicity:
    def test_framework_is_one_piece_of_dimensionality_three(self):
        atoms = cyanide_framework()
        i, j, s = bonds(atoms)
        pieces = periodic_components(len(atoms), i, j, s)
        assert [(len(m), d) for m, d in pieces] == [(7, 3)]

    def test_supercell_does_not_change_the_answer(self):
        atoms = cyanide_framework((2, 2, 1))
        i, j, s = bonds(atoms)
        pieces = periodic_components(len(atoms), i, j, s)
        assert [d for _, d in pieces] == [3]

    def test_a_molecule_in_a_box_is_dimensionality_zero(self):
        water = Atoms("OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]],
                      cell=[10] * 3, pbc=True)
        i, j, s = bonds(water)
        assert [d for _, d in periodic_components(3, i, j, s)] == [0]

    def test_a_chain_is_one_dimensional(self):
        chain = Atoms("FeO", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[2.0, 10, 10],
                      pbc=True)
        i, j, s = bonds(chain)
        assert [d for _, d in periodic_components(2, i, j, s)] == [1]


class TestQuality:
    def test_clean_framework_passes_with_six_coordinate_iron(self):
        report = mof_quality(cyanide_framework(), CYANIDE)
        assert report.ok and not report.warnings
        assert report.framework_dimensionality == 3
        assert report.metal_coordination == {"Fe": [6]}

    def test_water_in_the_pore_is_a_guest(self):
        report = mof_quality(with_water(cyanide_framework()), CYANIDE)
        assert report.guests == ["H2O"]
        assert report.ok

    def test_a_missing_nitrogen_is_reported(self):
        atoms = cyanide_framework((2, 1, 1))
        del atoms[2]                              # the N of the first +x cyanide
        report = mof_quality(atoms, CYANIDE)
        assert any("hidrógenos" in w for w in report.warnings)
        assert any("coordinación [5]" in w for w in report.warnings)

    def test_overlapping_atoms_are_an_error(self):
        atoms = cyanide_framework() + Atoms("C", positions=[[FE_C + 0.3, 0, 0]])
        assert not mof_quality(atoms).ok

    def test_interpenetration_is_counted(self):
        first = cyanide_framework()
        second = cyanide_framework()
        second.translate([A / 2] * 3)
        report = mof_quality(first + second)
        assert report.n_frameworks == 2


class TestReadMof:
    def test_cif_round_trip_removes_the_water(self, tmp_path):
        path = tmp_path / "fe_cn.cif"
        write(path, with_water(cyanide_framework()))
        atoms, report = read_mof(path, CYANIDE)
        assert report.guests == ["H2O"] and report.ok
        assert atoms.get_chemical_formula(mode="hill") == "C3FeN3"
        assert atoms.info["removed_guests"] == ["H2O"]

    def test_guests_can_be_kept(self, tmp_path):
        path = tmp_path / "fe_cn.cif"
        write(path, with_water(cyanide_framework()))
        atoms, _ = read_mof(path, CYANIDE, remove_guests=False)
        assert len(atoms) == 10

    def test_overlapping_partial_sites_are_refused(self, tmp_path):
        path = tmp_path / "disorder.cif"
        path.write_text(_cif_with_disorder())
        atoms, report = read_mof(path)
        assert any("ocupación parcial" in w for w in report.warnings)
        assert not report.ok
        with pytest.raises(ValueError, match="superpuestos"):
            read_mof(path, strict=True)


def _cif_with_disorder() -> str:
    """The cyanide framework with its +z nitrogen split over two half-occupied sites."""
    f = lambda x: f"{x / A:.6f}"                  # noqa: E731
    rows = [("Fe1", "Fe", 0, 0, 0, 1.0),
            ("C1", "C", FE_C, 0, 0, 1.0), ("N1", "N", FE_C + C_N, 0, 0, 1.0),
            ("C2", "C", 0, FE_C, 0, 1.0), ("N2", "N", 0, FE_C + C_N, 0, 1.0),
            ("C3", "C", 0, 0, FE_C, 1.0), ("N3", "N", 0, 0, FE_C + C_N, 0.5),
            ("N4", "N", 0.3, 0, FE_C + C_N, 0.5)]
    lines = ["data_disorder", f"_cell_length_a {A}", f"_cell_length_b {A}",
             f"_cell_length_c {A}", "_cell_angle_alpha 90", "_cell_angle_beta 90",
             "_cell_angle_gamma 90", "_symmetry_space_group_name_H-M 'P 1'", "loop_",
             "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
             "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    lines += [f"{lab} {el} {f(x)} {f(y)} {f(z)} {occ}" for lab, el, x, y, z, occ in rows]
    return "\n".join(lines) + "\n"


def test_provenance_survives_extxyz(tmp_path):
    """What read_mof records must come back from extxyz as written (a None read as True)."""
    from ase.io import read

    path = tmp_path / "fe_cn.cif"
    write(path, with_water(cyanide_framework()))
    for entry, name in [(CYANIDE, "cyanide-test"), (None, None)]:
        atoms, _ = read_mof(path, entry)
        write(tmp_path / "x.extxyz", atoms)
        back = read(tmp_path / "x.extxyz")
        assert back.info.get("mof_name") == name
        assert back.info["removed_guests"] == ["H2O"]
