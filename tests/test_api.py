"""`api.py`: the public verbs' argument handling and the hand-offs from a source to its result, across the owners."""

import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Geometry import Point3D

import rxembed as rx
from rxembed.engine.atom_mapping import in_reactant_order
from rxembed.perception.changes import signature
from tests.geometry_fixtures import embedded

DIAMMINE_PD = "N->[Pd+2](<-[Cl-])(<-[Cl-])<-N"
DIAMMINE_PT = "N->[Pt+2](<-[Cl-])(<-[Cl-])<-N"
EN_PDCL2 = "Cl[Pd]1(Cl)NCCN1"  # covalent notation for dichloro(ethylenediamine)palladium
SN2 = ("CBr.[Cl-]", "CCl.[Br-]")
# The beta-hydride elimination of a (2-phenylethyl)palladium bis(trimethylphosphine): H3 moves onto Pd4
BETA_HYDRIDE = (
    "C[P:5](C)(C)->[Pd+2:4](<-[CH2-:1][CH:2]([H:3])c1ccccc1)<-[P:6](C)(C)C "
    "|atomProp:1.atomNote.s0:4.atomNote.SPL:5.atomNote.s1:14.atomNote.s3|",
    "C[P:5](C)(C)->[Pd+2:4]1(<-[CH2:1]=[CH:2]->1c1ccccc1)(<-[H-:3])<-[P:6](C)(C)C "
    "|atomProp:1.atomNote.s0:4.atomNote.SPL:5.atomNote.s1+:6.atomNote.s1+:13.atomNote.s2:14.atomNote.s3|",
)
# An aryl C-H activated at a pincer palladium by its own phenoxide, drawn without atom maps
PD_C_H_ACTIVATION = (
    "COC1=C[CH](->[Pd+2]23<-[N]4=C(C5=[N]->2C(CC2=[N]->3C([O-])=CC=C2)=CC=C5)C=CC=C4)=CC(OC)=C1OC",
    "[H]OC1=CC=CC2CC3=CC=CC4C5=[N](->[Pd+2](<-[C-]6=CC(OC)=C(OC)C(OC)=C6)(<-[N]=21)<-[N]=43)C=CC=C5",
)


@pytest.fixture(scope="module")
def beta_hydride():
    """Return the beta-hydride's endpoints, mapped atom for atom with the product in its own order, and their pair
    co-embedded with a short endpoint preparation.
    """
    mols = [Chem.AddHs(rx.parse_smiles(side, remove_hs=False)) for side in BETA_HYDRIDE]
    mols[1] = in_reactant_order(*mols)
    for mol in mols:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(atom.GetIdx() + 1)
    mols[1] = Chem.RenumberAtoms(mols[1], list(range(mols[1].GetNumAtoms()))[::-1])
    sides = tuple(rx.isomers(mol).select() for mol in mols)
    short = rx.CoEmbedParams(seed_relax_iters=50, joint_max_iters=50)
    return sides, rx.coembed(sides, n=1, seed=1, coembed_params=short, threads=1)


def _bonds_by_map(mol):
    """Return the bonds of `mol` as pairs of atom-map numbers."""
    return {
        frozenset(mol.GetAtomWithIdx(i).GetAtomMapNum() for i in (b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in mol.GetBonds()
    }


def test_isomers_refuses_a_choice_its_source_cannot_take():
    for kwargs, error, refusal in (
        ({"observed": True}, ValueError, "observed=True reads a conformer"),
        ({"geometry": "SPL"}, ValueError, "choose a metal arrangement; this species has none"),
        ({"screen": 1}, TypeError, "screen must be a bool"),
    ):
        with pytest.raises(error, match=refusal):
            rx.isomers("CCO", **kwargs)


def test_disconnected_metal_arrangements_survive_identity_and_embedding():
    """Keep the known cis seat while the open Cu fragment and water are independently constructed."""
    cis = rx.isomers(DIAMMINE_PD, geometry="SPL").select(label="cis")
    open_copper_and_water = rx.parse_smiles("N->[Cu+].O")
    mixed = Chem.CombineMols(cis, open_copper_and_water)
    reversed_atoms = Chem.RenumberAtoms(mixed, list(reversed(range(mixed.GetNumAtoms()))))

    assert rx.identity(mixed).name == rx.identity(reversed_atoms).name
    only_written = rx.cxsmiles(mixed)
    assert sorted(
        atom.GetSymbol() for atom in rx.parse_smiles(only_written).GetAtoms() if atom.HasProp("atomNote")
    ) == [
        "Cl",
        "Cl",
        "N",
        "N",
        "Pd",
    ]
    enumerated = rx.isomers(mixed).select()
    made = rx.embed(mixed, n=1, seed=3, threads=1).mol
    assert rx.identity(enumerated).name == rx.identity(made).name
    assert "cis" in rx.identity(made).labels
    assert Chem.GetFormalCharge(mixed) == Chem.GetFormalCharge(enumerated) == Chem.GetFormalCharge(made) == 1
    assert len(Chem.GetMolFrags(made)) == 3


def test_hydrogen_bond_contacts_do_not_join_specified_and_open_complexes():
    """Two contacts to water leave the disconnected coordination graphs independent."""
    cis = rx.isomers(DIAMMINE_PD, geometry="SPL").select(label="cis")
    mixed = Chem.CombineMols(cis, Chem.AddHs(rx.parse_smiles("N->[Cu+].O")))
    water = next(atom.GetIdx() for atom in mixed.GetAtoms() if atom.GetAtomicNum() == 8)
    donor_hydrogens = [
        next(
            neighbour.GetIdx() for neighbour in centre.GetNeighbors()[0].GetNeighbors() if neighbour.GetAtomicNum() == 1
        )
        for centre in mixed.GetAtoms()
        if centre.GetAtomicNum() in {29, 46}
    ]
    linked = Chem.RWMol(mixed)
    for hydrogen in donor_hydrogens:
        linked.AddBond(hydrogen, water, Chem.BondType.ZERO)
    linked.UpdatePropertyCache(strict=False)
    assert len(Chem.GetMolFrags(linked)) == 1
    assert "cis" in rx.identity(linked).labels
    assert "cis" in rx.identity(rx.isomers(linked).select()).labels


def test_a_mapped_open_copy_keeps_its_own_unspecified_arrangement():
    """A graph symmetry between the two platinum fragments leaves their distinct atom labels intact."""
    known = rx.isomers(DIAMMINE_PT, geometry="SPL").select(label="cis")
    opened = rx.parse_smiles(DIAMMINE_PT)
    combined = Chem.CombineMols(Chem.CombineMols(known, opened), rx.parse_smiles("[Na+]"))
    for atom in combined.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    centres = [atom for atom in combined.GetAtoms() if atom.GetAtomicNum() == 78]
    known_map, open_map = [atom.GetAtomMapNum() for atom in centres]
    reversed_atoms = Chem.RenumberAtoms(combined, list(reversed(range(combined.GetNumAtoms()))))
    for variant in (combined, reversed_atoms):
        read = rx.parse_smiles(rx.cxsmiles(variant))
        maps = {atom.GetAtomMapNum(): atom for atom in read.GetAtoms()}
        assert maps[known_map].GetProp("atomNote") == "SPL"
        assert not maps[open_map].HasProp("atomNote")
        assert _bonds_by_map(read) == _bonds_by_map(combined)


def test_connected_partial_metal_seating_still_needs_a_complete_drawing():
    """Two centres in the same graph cannot mix a known seat with an open one."""
    connected = rx.parse_smiles("N(CCN->[Pd])CCN->[Cu+]")
    palladium = next(atom for atom in connected.GetAtoms() if atom.GetAtomicNum() == 46)
    palladium.SetProp("atomNote", "MCO")
    palladium.GetNeighbors()[0].SetProp("atomNote", "s0")
    for use in (rx.identity, rx.isomers, rx.embed):
        with pytest.raises(ValueError, match="give every bound metal in that fragment a geometry note"):
            use(connected)


def test_embed_refuses_a_request_it_cannot_run():
    for source, kwargs, error, refusal in (
        ([], {}, ValueError, "empty sequence"),
        ("water.XYZ", {}, ValueError, r"rx\.read_xyz\(path, charge\)"),
        (Path("water.xyz"), {}, ValueError, r"rx\.read_xyz\(path, charge\)"),
        ("CCO", {"n": 0}, ValueError, "positive conformer count"),
        ("CCO", {"n": 1.5}, ValueError, "positive conformer count"),
        ("CCO", {"trajectory": 1, "n": 1}, TypeError, "trajectory must be True or False"),
        ("CCO", {"trajectory": True, "n": 2}, ValueError, "requires n=1"),
        ("CCO", {"max_iters": 0}, ValueError, "max_iters must be a positive integer"),
        ("CCO", {"max_iters": True}, ValueError, "max_iters must be a positive integer"),
    ):
        with pytest.raises(error, match=refusal):
            rx.embed(source, **kwargs)


def test_minimize_refuses_a_relax_cap_not_a_positive_integer():
    with pytest.raises(ValueError, match="max_iters must be a positive integer"):
        rx.minimize(embedded("CCO"), max_iters=0)


def test_minimize_with_every_atom_held_returns_the_geometry_unchanged():
    """With nothing free there is nothing to optimise: the held conformer comes back as given, with its energy."""
    trans = rx.isomers(DIAMMINE_PD, geometry="SPL").select(label="trans")
    for mol in (embedded("CC(=O)C"), rx.embed(trans, n=1, seed=1, threads=1).mol):
        held = mol.GetConformer().GetPositions()

        out = rx.minimize(mol, fix=list(range(mol.GetNumAtoms())))

        np.testing.assert_array_equal(out.mol.GetConformer(out.ids[0]).GetPositions(), held)
        assert np.isfinite(list(out.energies.values())).all()


def test_coembed_refuses_a_reaction_count_or_selection():
    forms = r"a \(reactant, product\) pair or 'reactant>>product'"
    for sources, kwargs, error, refusal in (
        ((Chem.MolFromSmiles("CCO"),), {}, ValueError, forms),
        ((("CCO",),), {}, ValueError, forms),
        (("CCO>>CC>>C",), {}, ValueError, "without agents or CX extensions"),
        (("CO>>CO |a:0|",), {}, ValueError, "without agents or CX extensions"),
        (SN2, {"n": 0}, ValueError, "positive conformer count"),
        (SN2, {"n": 1.5}, ValueError, "positive conformer count"),
        (SN2, {"constrain": {(0, 100): (2.0, 3.0)}}, ValueError, "outside this molecule.s atoms"),
        (SN2, {"spectator_atoms": []}, ValueError, "spectator_atoms must contain at least one atom"),
        (SN2, {"react_atoms": "[CH3]"}, TypeError, "react_atoms takes reactant atoms"),
    ):
        with pytest.raises(error, match=refusal):
            rx.coembed(*sources, seed=1, **kwargs)


def test_coembed_refuses_a_fixed_endpoint_it_cannot_keep():
    for edit, kwargs, refusal in (
        (None, {"fixed": "both"}, 'fixed must be "reactant" or "product"'),
        (None, {"n": 2}, "use n=1 or omit n"),
        (lambda mol: mol.AddConformer(Chem.Conformer(mol.GetConformer()), assignId=True), {}, "exactly one conformer"),
        (lambda mol: mol.GetConformer().SetAtomPosition(0, (float("nan"), 0, 0)), {}, "finite 3D coordinates"),
        (lambda mol: mol.GetConformer().Set3D(False), {}, "finite 3D coordinates"),
    ):
        acetone = embedded("CC(=O)C")
        if edit:
            edit(acetone)
        with pytest.raises(ValueError, match=refusal):
            rx.coembed(acetone, "C=C(O)C", **{"fixed": "reactant", "n": 1, **kwargs})


def test_embed_needs_xyzgraph_to_check_a_geometrys_hand(monkeypatch):
    geometry = embedded("CCO")
    monkeypatch.setitem(sys.modules, "xyzgraph", None)  # None makes the import raise ImportError

    with pytest.raises(ImportError, match="xyzgraph"):
        rx.embed(geometry, n=1, seed=1)


def test_specified_alkene_source_writes_its_ez():
    """E-but-2-ene built with no bond directions, and E-cyclooctene drawn by its hydrogens' directions."""
    butene = Chem.MolFromSmiles("CC=CC")
    butene.GetBondWithIdx(1).SetStereoAtoms(0, 3)
    butene.GetBondWithIdx(1).SetStereo(Chem.BondStereo.STEREOE)
    sources = (butene, "[H]/C1=C(/[H])CCCCCC1")
    assert [rx.cxsmiles(one) for source in sources for one in rx.isomers(source)] == ["C/C=C/C", "C1=C/CCCCCC/1"]


def test_isomers_seat_water_once_per_vacancy_in_cx_order():
    """cis-Ammine(chloro)palladium has two distinct vacancies, trans to the ammine and trans to the chloride."""
    cis = rx.isomers("N->[Pd+2]<-[Cl-].O", geometry="SPL")[0]  # N0 and Cl2 on adjacent slots

    names = [rx.cxsmiles(one) for one in rx.isomers(cis, coordinate=3)]  # the water O3

    assert names == sorted(set(names))
    assert len(names) == 2


MN_DIAMINE = "[NH2]1CC[NH-]->[Mn+]<-1(<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+].[H][H]"
MN_H2 = "[H][H]->[Mn+]1(<-[C-]#[O+])(<-[C-]#[O+])(<-[C-]#[O+])<-[NH-]CC[NH2]->1"
MN_H2_NOTES = MN_H2 + " |atomProp:1.atomNote.s0:2.atomNote."
CO_AQUA = "[Cl-]->[Co+3]1(<-[Br-])(<-N)(<-[OH2])<-NCC[NH2]->1.[F-]"
CO_FLUORO = "[Cl-]->[Co+3]1(<-[Br-])(<-N)(<-[F-])<-NCC[NH2]->1.[OH2]"


def test_isomers_follow_a_reference_by_least_motion():
    """The species moving least from the reference come first; equal scores are branches it leaves open."""
    for reference, product, first in (
        *(  # the fluoride takes the water's site, and the metal keeps its hand
            (aqua, CO_FLUORO, {rx.cxsmiles(aqua).replace("[F-].", "O.").replace("[OH2]", "[F-]")})
            for aqua in rx.isomers(CO_AQUA, geometry="octahedral")[:2]
        ),
        (  # H2 takes the square pyramid's vacancy, trans to the amine
            rx.isomers(MN_DIAMINE, geometry="square_pyramidal")[0],
            MN_H2,
            {MN_H2_NOTES + "OCT:3.atomNote.s2:5.atomNote.s3:7.atomNote.s4:9.atomNote.s5:12.atomNote.s1|"},
        ),
        (  # an achiral trigonal bipyramid opens any equatorial edge, so both hands and the achiral adduct tie
            rx.isomers(MN_DIAMINE, geometry="trigonal_bipyramidal")[0],
            MN_H2,
            {
                MN_H2_NOTES + "OCT-delta:3.atomNote.s1:5.atomNote.s2:7.atomNote.s4:9.atomNote.s3:12.atomNote.s5|",
                MN_H2_NOTES + "OCT-lambda:3.atomNote.s1:5.atomNote.s2:7.atomNote.s5:9.atomNote.s3:12.atomNote.s4|",
                MN_H2_NOTES + "OCT:3.atomNote.s2:5.atomNote.s3:7.atomNote.s4:9.atomNote.s1:12.atomNote.s5|",
            },
        ),
        ("C[C@@H](O)CCCl.[Br-]", "BrCCC(O)C.[Cl-]", {"C[C@@H](O)CCBr.[Cl-]"}),  # an untouched centre keeps its hand
        (r"F/C=C\CCCl.[Br-]", "BrCCC=CF.[Cl-]", {r"F/C=C\CCBr.[Cl-]"}),  # and an untouched double bond its E/Z
        ("C[C@H](O)Cl.[Br-]", "CC(O)Br.[Cl-]", {"C[C@H](O)Br.[Cl-]", "C[C@@H](O)Br.[Cl-]"}),  # a reacting one is open
        ("C[C@@H]([O-])CC", "CC(=O)CC.[H-]", {"CCC(C)=O.[H-]"}),  # and a carbon losing its hydride keeps no hand
    ):
        found = rx.isomers(product, reference=reference)

        assert list(found.scores) == sorted(found.scores)
        assert {rx.cxsmiles(m) for m, s in zip(found, found.scores, strict=True) if s == found.scores[0]} == first


FE = "[Fe+2:1](<-[Br-:2])(<-[NH3:3])(<-[PH3:4])<-[C-:5]#[O+:6]"
FE_CL = "[Cl-:7]->[Fe+2:1](<-[Br-:2])(<-[NH3:3])(<-[PH3:4])<-[C-:5]#[O+:6]"
ZN = "[Zn+2:1](<-[Br-:2])(<-[NH3:3])<-[PH3:4]"
ZN_CL = "[Cl-:5]->[Zn+2:1](<-[Br-:2])(<-[NH3:3])<-[PH3:4]"
PD = "[Pd+2:11](<-[Cl-:12])(<-[Br-:13])(<-[NH3:14])<-[PH3:15]"
PD2 = "[Cl-:1]->[Pd+2:2]1(<-[NH3:3])<-[Cl-:4]->[Pd+2:5](<-[Br-:6])(<-[PH3:7])<-[Cl-:8]->1"
PD2_N = "[Cl-:1]->[Pd+2:2]1<-[Cl-:4]->[Pd+2:5](<-[Br-:6])(<-[PH3:7])<-[Cl-:8]->1.[NH3:3]"
CO_EN2 = "[Co+3:1]12(<-[Cl-:2])(<-[NH3:3])(<-[NH2:4][CH2:5][CH2:6][NH2:7]->1)<-[NH2:8][CH2:9][CH2:10][NH2:11]->2"
CO_EN = "[Co+3:1]1(<-[Cl-:2])(<-[NH3:3])<-[NH2:4][CH2:5][CH2:6][NH2:7]->1.[NH2:8][CH2:9][CH2:10][NH2:11]"


def _notes(mol):
    """Return each mapped atom's CX note: the metal's arrangement, each donor's slot."""
    return {atom.GetAtomMapNum(): atom.GetProp("atomNote") for atom in mol.GetAtoms() if atom.HasProp("atomNote")}


def _slot_pairs(mol, pairs):
    """Return the mapped donor pairs that fill each pair of slot numbers in `pairs`."""
    slots = {note: number for number, note in _notes(mol).items() if note.startswith("s")}
    return {frozenset(slots[f"s{i}"] for i in pair) for pair in pairs if all(f"s{i}" in slots for i in pair)}


def test_isomers_follow_a_reference_into_another_polyhedron():
    """A new site count takes the polyhedron the kept sites fill unmoved, each in its place by mapped atoms."""
    axis, octahedral = [(0, 1)], [(0, 1), (2, 3), (4, 5)]
    for reference, product, shape, held in (
        *(  # a seesaw is a trigonal bipyramid short of one equatorial site, so its axis stays the axis
            (seesaw, FE_CL, "TBP", axis) for seesaw in rx.isomers(FE + ".[Cl-:7]", geometry="seesaw")[:2]
        ),
        (rx.isomers(ZN + ".[Cl-:5]", geometry="trigonal_pyramidal")[0], ZN_CL, "TET", []),
        *(  # the en whose atoms are mapped as free leaves, and the trans pair it leaves is the seesaw's axis
            (cis, CO_EN, "SEE", octahedral) for cis in rx.isomers(CO_EN2, geometry="octahedral")[1:]
        ),
    ):
        top = rx.isomers(product, reference=reference)[0]
        bound = {number for number, note in _notes(top).items() if note.startswith("s")}

        assert _notes(top)[1].startswith(shape)
        assert _slot_pairs(top, held and axis) == {pair for pair in _slot_pairs(reference, held) if pair <= bound}


def test_isomers_hold_a_metal_whose_bonds_stay():
    """A metal the reaction leaves alone keeps the reference's arrangement, so it adds no branch."""
    zinc = rx.isomers(ZN + ".[Cl-:5]", geometry="trigonal_pyramidal")[0]
    alone = rx.isomers(ZN_CL, reference=zinc)
    for palladium in rx.isomers(PD, geometry="square_planar"):
        found = rx.isomers(ZN_CL + "." + PD, reference=Chem.CombineMols(zinc, palladium))

        assert found.scores == alone.scores
        assert all(_notes(palladium).items() <= _notes(mol).items() for mol in found)
    shaped = rx.isomers(ZN_CL + "." + PD, reference=Chem.CombineMols(zinc, palladium), geometry="tetrahedral")
    assert shaped.scores == rx.isomers(ZN_CL, reference=zinc, geometry="tetrahedral").scores  # Pd is seated already


def test_isomers_tell_bridges_apart_at_a_held_metal():
    """The held metal seats each bridge, so the dissociating one keeps its other sites unmoved, and alone first."""
    for reference in rx.isomers(PD2):
        found = rx.isomers(PD2_N, reference=reference)

        assert found.scores[0][1:] == (0, 0.0)
        assert found.scores[1] > found.scores[0]


def test_isomers_reconsider_a_metal_when_its_donors_regroup():
    dimethyl = "[CH2-:2]([H:6])->[Pt+2:1](<-[CH2-:3][H:7])(<-[PH3:4])<-[PH3:5]"
    ethylene = "[CH2:2]1=[CH2:3]->[Pt:1]<-1(<-[PH3:4])<-[PH3:5].[H:6][H:7]"
    for source, product, geometry, sizes in (
        (dimethyl, ethylene, "square_planar", [1, 1, 2]),
        (ethylene, dimethyl, "trigonal_planar", [1, 1, 1, 1]),
    ):
        reference = rx.isomers(source, geometry=geometry)[0]

        found = rx.isomers(product, reference=reference)

        assert found
        assert all(sorted(len(site.atoms) for site in rx.identity(mol).centres[0].vertices) == sizes for mol in found)


def test_isomers_place_a_gaining_centre_as_the_reference_conformer_shows():
    """A ketone carbon takes the face its hydride sits on in the reference, as the formed alkoxide shows it."""
    ketone = rx.parse_smiles("[CH3:1][C:2](=[O:3])[CH2:4][CH3:5].[H-:6]", remove_hs=False)
    alkoxide = rx.parse_smiles("[CH3:1][C:2]([H:6])([O-:3])[CH2:4][CH3:5]", remove_hs=False)
    rdDistGeom.EmbedMolecule(ketone, randomSeed=1)
    conf = ketone.GetConformer()
    carbon, oxygen, methyl = (np.array(conf.GetAtomPosition(i)) for i in (1, 2, 0))
    normal = np.cross(oxygen - carbon, methyl - carbon)
    normal /= np.linalg.norm(normal)
    hands = []
    for side in (1.0, -1.0):
        conf.SetAtomPosition(5, Point3D(*(carbon + side * 1.6 * normal)))
        found = rx.isomers(alkoxide, reference=Chem.Mol(ketone))
        formed = Chem.Mol(alkoxide)  # the carbon pyramidalised toward its hydride, read by RDKit
        shown = Chem.Conformer(formed.GetNumAtoms())
        for atom, at in zip(range(6), (0, 1, 5, 2, 3, 4), strict=True):
            shown.SetAtomPosition(atom, conf.GetAtomPosition(at))
        shown.SetAtomPosition(1, Point3D(*(carbon + side * 0.4 * normal)))
        formed.AddConformer(shown)
        Chem.AssignStereochemistryFrom3D(formed)

        assert len(found) == 1
        assert found[0].GetAtomWithIdx(1).GetChiralTag() == formed.GetAtomWithIdx(1).GetChiralTag()
        hands.append(formed.GetAtomWithIdx(1).GetChiralTag())

    assert hands[0] != hands[1]


def test_isomers_keep_reference_scores_through_selection():
    found = rx.isomers(MN_H2, reference=rx.isomers(MN_DIAMINE, geometry="square_pyramidal")[0])

    assert found[1:].scores == found.scores[1:]
    assert found.filter(index=2).scores == found.scores[2:3]
    assert rx.isomers(MN_H2).scores is None


VASKA = "[Ir+:1](<-[PH3:2])(<-[PH3:3])(<-[C-:4]#[O+:5])<-[Cl-:6].[H:7][H:8]"
VASKA_H2 = "[Ir+3:1](<-[PH3:2])(<-[PH3:3])(<-[C-:4]#[O+:5])(<-[Cl-:6])(<-[H-:7])<-[H-:8]"
OCTAHEDRAL_TRANS = [(0, 1), (2, 3), (4, 5)]


def test_isomers_add_a_breaking_bond_where_it_stays_in_reach():
    """H2 adds cis to an octahedron, which alone holds the square: the trans dihydride moves no site, but its hydrides
    start bonded and end out of reach."""
    trans_phosphines = rx.isomers(VASKA, geometry="square_planar")[1]
    found = rx.isomers(VASKA_H2, reference=trans_phosphines)
    first = [mol for mol, score in zip(found, found.scores, strict=True) if score == found.scores[0]]

    assert found.filter(geometry="octahedral") == found
    assert frozenset((2, 3)) in _slot_pairs(trans_phosphines, [(0, 2)])
    assert any(frozenset((7, 8)) in _slot_pairs(mol, OCTAHEDRAL_TRANS) for mol in found)
    assert not any(frozenset((7, 8)) in _slot_pairs(mol, OCTAHEDRAL_TRANS) for mol in first)


def test_isomers_offer_no_mirror_image_only_a_reflection_reaches():
    """A handed seesaw opens to a bipyramid of its own hand; its mirror image would turn the sites through a mirror."""
    for seesaw in rx.isomers(FE + ".[Cl-:7]", geometry="seesaw")[:2]:
        found = rx.isomers(FE_CL, reference=seesaw)

        assert rx.cxsmiles(rx.isomers(found[0], stereo="invert")[0]) not in {rx.cxsmiles(mol) for mol in found}


FERROCENE = (
    "[I-:16].[cH:1]12->[Fe+2:15]3456789(<-[cH:2]1[cH:3]->3[cH-:4]->4[cH:5]->52)<-[c:8]1([CH2:7][Cl:6])"
    "[c-:9]->6([CH2:10][{}:11])[cH:12]->7[cH:13]->8[cH:14]->91"
)
PT_ALKENE = "[CH2:1]1=[C:2]([CH2:3][Cl:4])([CH2:5][Br:6])->[Pt+2:7]<-1(<-[Cl-:8])(<-[Cl-:9])<-[NH3:10].[I-:11]"


def _substituted(mol, leaving, entering):
    """Return `mol` with mapped atom `leaving`'s carbon bonded to `entering` instead, coordinates kept, notes not."""
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        atom.ClearProp("atomNote")
    at = {atom.GetAtomMapNum(): atom.GetIdx() for atom in rw.GetAtoms()}
    carbon = rw.GetAtomWithIdx(at[leaving]).GetNeighbors()[0].GetIdx()
    rw.RemoveBond(carbon, at[leaving])
    rw.AddBond(carbon, at[entering], Chem.BondType.SINGLE)
    rw.GetAtomWithIdx(at[leaving]).SetFormalCharge(-1)
    rw.GetAtomWithIdx(at[entering]).SetFormalCharge(0)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def _faces(mol):
    """Return each mapped face atom's side token, which no relabelling of the slots changes."""
    return {number: note[-1] for number, note in _notes(mol).items() if note[-1] in "+-"}


def test_isomers_keep_a_held_face_through_a_remote_edit():
    """A substitution beside a bound face reorders its priorities, not its side: it reads as the edit made in place."""
    for source, leaving, entering, geometry in (
        (FERROCENE.format("Br"), 6, 16, None),  # a planar-chiral Cp ring
        (PT_ALKENE, 4, 11, "square_planar"),  # a prochiral alkene face
    ):
        for reference in rx.isomers(source, geometry=geometry)[:2]:
            in_place = rx.isomers(_substituted(rx.embed(reference, n=1, seed=1).mol, leaving, entering))[0]
            found = rx.isomers(_substituted(rx.parse_smiles(source), leaving, entering), reference=reference)

            assert len(found) == 1
            assert _faces(found[0]) == _faces(in_place)


def test_isomers_open_a_face_an_edit_makes_planar_chiral():
    """Of two like arms, the one substituted names the face; a conformer shows which side that is, notes do not."""
    source = FERROCENE.format("Cl")
    (reference,) = rx.isomers(source)
    shown = rx.embed(reference, n=1, seed=1).mol
    product = _substituted(rx.parse_smiles(source), 6, 16)

    tied = rx.isomers(product, reference=reference)
    assert tied.scores[0] == tied.scores[1]  # neither side moves a site, as the face had no side to keep
    assert len(tied) == 2
    assert tied.scores[0][1] == 0
    found = rx.isomers(product, reference=shown)
    assert len(found) == 1
    assert _faces(found[0]) == _faces(rx.isomers(_substituted(shown, 6, 16))[0])


def test_coembed_aligns_a_metal_whose_faces_a_remote_edit_leaves():
    """The substitution renames the ferrocene face and leaves its side and ring charge, so Fe and the ring align."""
    source = FERROCENE.format("Br")
    reactant = rx.isomers(source)[0]
    product = rx.isomers(_substituted(rx.parse_smiles(source), 6, 16), reference=reactant)[0]
    pair = rx.coembed(reactant, product, n=1, seed=1)

    assert sorted(pair.reactant.mol.GetAtomWithIdx(i).GetAtomMapNum() for i in pair.react_atoms) == [6, 7, 16]


PHOSPHINE = "[CH3:1][P@:2]([CH2:3][CH3:4])[c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1"
PROPYL_IODIDE = "[CH3:14][CH2:13][CH2:11][I:12]"
PHOSPHONIUM = "[CH3:1][P+:2]([CH2:3][CH3:4])([CH2:11][CH2:13][CH3:14])[c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1.[I-:12]"
PROTONATED = "[CH3:1][P@@H+:2]([CH2:3][CH3:4])[c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1.[OH-:11]"


def _cip(mol, mapped):
    """Return the CIP label of mapped atom `mapped`, read without the maps that would rank it."""
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        atom.SetAtomMapNum(mapped if atom.GetAtomMapNum() == mapped else 0)
    Chem.AssignStereochemistry(work, cleanIt=True, force=True)
    return next(atom for atom in work.GetAtoms() if atom.GetAtomMapNum() == mapped).GetProp("_CIPCode")


def test_isomers_keep_a_pyramidal_hand_through_a_lone_pair_trade():
    """P bonds at its lone pair or leaves one there, so its hand stays, in both directions of the edit.

    Each label is the edit read in place: the newcomer set on the lone pair, or the proton's site left to it.
    """
    for reference, product, label in (
        (PHOSPHINE + "." + PROPYL_IODIDE, PHOSPHONIUM, "R"),
        (PHOSPHINE + ".[Cl-:11][Au+:12]", PHOSPHINE.replace("@", "") + "->[Au+:12]<-[Cl-:11]", "S"),
        (PROTONATED, PHOSPHINE.replace("@", "") + ".[OH2:11]", "R"),
    ):
        (found,) = rx.isomers(product, reference=reference)
        (back,) = rx.isomers(reference.replace("@", ""), reference=found)

        assert _cip(found, 2) == label
        assert _cip(back, 2) == _cip(rx.parse_smiles(reference), 2)


def test_isomers_keep_the_hand_a_reference_conformer_shows():
    """An untagged conformer still shows the pyramid at P, which the quaternisation keeps wherever the iodide stands."""
    reference = Chem.AddHs(rx.parse_smiles(PHOSPHINE + "." + PROPYL_IODIDE))
    rdDistGeom.EmbedMolecule(reference, randomSeed=7)
    at = {atom.GetAtomMapNum(): atom.GetIdx() for atom in reference.GetAtoms()}
    pos = reference.GetConformer().GetPositions()
    pyramid = pos[at[2]] - pos[[at[1], at[3], at[5]]].mean(axis=0)
    shift = pos[at[2]] - 3.5 * pyramid / np.linalg.norm(pyramid) - pos[at[11]]  # below P, away from its lone pair
    for fragment in Chem.GetMolFrags(reference):
        if at[11] in fragment:
            for atom in fragment:
                reference.GetConformer().SetAtomPosition(atom, Point3D(*(pos[atom] + shift)))
    reference.GetAtomWithIdx(at[2]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)

    assert [_cip(mol, 2) for mol in rx.isomers(PHOSPHONIUM, reference=reference)] == ["R"]


CO_AMMINE = "[Cl-:2]->[Co+3:1]1(<-[Cl-:3])(<-[NH3:4])(<-[NH2:5][H:11])<-[NH2:6][CH2:7][CH2:8][NH2:9]->1.[OH-:10]"
CO_AMIDO = "[Cl-:2]->[Co+3:1]1(<-[Cl-:3])(<-[NH3:4])(<-[NH2-:5])<-[NH2:6][CH2:7][CH2:8][NH2:9]->1.[OH:10][H:11]"


def test_isomers_rename_the_hand_of_a_kept_seating_whose_donor_changes():
    """An ammine's proton leaving keeps every donor in its slot, but reorders the donors that name the hand."""
    for reference in rx.isomers(CO_AMMINE)[1:3]:  # the two chiral cis arrangements
        (found,) = rx.isomers(CO_AMIDO, reference=reference)
        slots = [{mapped: note for mapped, note in _notes(mol).items() if mapped != 1} for mol in (reference, found)]

        assert slots[0] == slots[1]
        assert _notes(found)[1] == {"OCT-delta": "OCT-lambda", "OCT-lambda": "OCT-delta"}[_notes(reference)[1]]
        assert rx.cxsmiles(rx.parse_smiles(rx.cxsmiles(found))) == rx.cxsmiles(found)


def test_isomers_refuse_a_reference_they_cannot_follow():
    for reference, kwargs, refusal in (
        (MN_DIAMINE, {}, "specifies 3 species"),  # the reference's own arrangement is open
        (rx.isomers(MN_DIAMINE, geometry="square_pyramidal")[0], {"coordinate": 0}, "seat its vacancies first"),
        (rx.isomers(MN_DIAMINE, geometry="square_pyramidal")[0], {"center": "Mn"}, "omit center="),
        (rx.isomers(MN_DIAMINE, geometry="square_pyramidal")[0], {"stereo": "invert"}, "pass the reference inverted"),
    ):
        with pytest.raises(ValueError, match=refusal):
            rx.isomers(MN_H2, reference=reference, **kwargs)


def test_embed_seeds_from_its_seed_through_native_params():
    """A NumPy integer seed and count serve as Python ones."""
    native = rdDistGeom.KDG()
    first, again, other = (
        rx.embed("CCO", n=np.int64(2), seed=np.int64(seed), params=rx.EmbedParams(native=native)) for seed in (5, 5, 7)
    )

    assert first.sampling.seed == 5
    assert first.sampling.params.native is native
    seeded, reseeded = ([ens.mol.GetConformer(cid).GetPositions() for cid in first.ids] for ens in (first, again))
    np.testing.assert_array_equal(seeded, reseeded)
    assert not np.allclose(first.mol.GetConformer().GetPositions(), other.mol.GetConformer().GetPositions())


def test_embed_returns_an_ensemble_for_one_species_else_a_set():
    rows = (
        ("CCO", {}, rx.Ensemble),
        (Chem.MolFromSmiles("CCO"), {}, rx.Ensemble),
        (["CCO"], {}, rx.EnsembleSet),
        ("C.C", {"contacts": "auto"}, rx.EnsembleSet),
    )
    assert [type(rx.embed(source, n=1, seed=1, **kwargs)) for source, kwargs, _ in rows] == [kind for *_, kind in rows]


def test_free_stereo_leaves_an_unassigned_centre_to_the_seed():
    """sec-Butylamine on linear Cu(I): its carbon is unassigned, so only stereo='free' makes the SMILES one species."""
    smiles = "CCC(C)[NH2]->[Cu+]<-[NH3]"

    assert rx.embed(smiles, n=1, seed=1, stereo="free").n == 1
    with pytest.raises(ValueError, match=r"rx\.isomers"):
        rx.embed(smiles, n=1, seed=1)


def test_sequence_keeps_what_embeds_and_names_each_failure(caplog):
    """A member that cannot be read is named as given, a read one by its species, and one no seed builds by the error
    that says so; each failure is one WARNING line.
    """
    for name, sources, fix, named in (
        (
            "unread",
            [DIAMMINE_PT, Chem.MolFromSmiles("CC(O)CC"), "CCO"],
            None,
            [f"species [{DIAMMINE_PT}]: ", "species [CCC(C)O]: "],
        ),
        (
            "E-cyclooctene contradicted",
            rx.isomers("C1CCC=CCCC1"),
            {(2, 5): 2.0},
            ["species [C3=C4:E]: "],
        ),
        (
            "trans-spanning en",
            rx.isomers(EN_PDCL2, geometry="SPL", screen=False),
            None,
            ["Pd1 SPL trans "],
        ),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="rxembed"):
            result = rx.embed(sources, fix=fix, n=1, seed=1)
        errors = [str(err) for err in result.errors]
        assert len(result) == 1, name
        assert len(errors) == len(named), (name, errors)
        assert all(map(str.startswith, errors, named)), (name, errors)
        assert [record.getMessage() for record in caplog.records] == errors, name


def test_embed_raises_when_nothing_embeds_alone_its_own_error(caplog):
    trans = rx.isomers(EN_PDCL2, geometry="SPL", screen=False).select(label="trans")
    with caplog.at_level(logging.WARNING, logger="rxembed"), pytest.raises(rx.EmbeddingError) as lone:
        rx.embed(trans, n=1, seed=1)
    assert not caplog.records
    assert "none of" not in str(lone.value)

    with pytest.raises(rx.EmbeddingError) as every:
        rx.embed([trans, trans], n=1, seed=1)

    assert str(every.value).startswith("none of 2 species")
    assert str(every.value).endswith(str(lone.value))
    assert every.value.failures == lone.value.failures + lone.value.failures


def test_max_iters_caps_the_relax_marking_seeds_unrelaxed():
    ens = rx.embed("OCCCCO", constrain={(0, 5): (2.6, 3.0)}, n=1, seed=1, max_iters=1)

    assert ens.unrelaxed == ens.ids == [0]


def test_nickel_chelate_keeps_its_uff_cleanup_on_its_own_atoms():
    smiles = "C[P]1(C)CC[P](C)(C)->[Ni+2]<-12<-[O-]C(=O)C[N-]->2C"

    ens = rx.embed(rx.isomers(smiles, geometry="SPL")[0], n=1, seed=19, trajectory=True)

    trail = ens.trajectory
    frames = [conformer.GetPositions() for conformer in trail.GetConformers()]
    assert len(frames) > 2
    assert [atom.GetSymbol() for atom in trail.GetAtoms()] == [atom.GetSymbol() for atom in ens.mol.GetAtoms()]
    assert not np.allclose(frames[0], frames[1])
    np.testing.assert_allclose(frames[-1], ens.mol.GetConformer().GetPositions())


def test_copper_macrocycle_embeds_its_tetrahedral_species():
    """Both diagonal bites widen to the relaxed shell, and the bounded bite box keeps them inside the tetrahedron."""
    species = rx.isomers("C1C[N@@H]2->[Cu+]34<-[S](CC2)CC/[C-]->3=[NH+]/CC[S]->4C1", geometry="tetrahedral")[0]

    ensemble = rx.embed(species, n=1, seed=42, threads=1)

    assert (ensemble.n, ensemble.unrelaxed, rx.cxsmiles(ensemble.mol)) == (1, [], rx.cxsmiles(species))


def test_geometry_source_keeps_its_planar_or_helical_hand(tmp_path):
    """No tag states these hands, so they come from the source conformer: a [5]helicene read from an .xyz keeps P and
    an inverted one turns M, each held by a trivial fix that relaxes it into windows; a cyclophane whose point tag is
    inverted keeps its conformer's planar hand through minimize.
    """
    helicene = Chem.AddHs(Chem.MolFromSmiles("c1ccc2c(c1)ccc1ccc3ccc4ccccc4c3c12"))
    assert rdDistGeom.EmbedMolecule(helicene, randomSeed=1, useRandomCoords=True) == 0
    rdForceFieldHelpers.MMFFOptimizeMolecule(helicene, maxIters=5000)
    xyz = helicene.GetConformer().GetPositions()
    fix = {(0, 1): round(float(np.linalg.norm(xyz[0] - xyz[1])), 3)}
    (tmp_path / "helicene.xyz").write_text(Chem.MolToXYZBlock(helicene))
    cyclophane = rx.embed("C1Cc2ccc(cc2)CCc2ccc1c(c2)[C@@H](C)O", n=1, seed=1).mol
    planar = signature(cyclophane)["planar"]
    for atom in cyclophane.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            atom.InvertChirality()

    hands, expected = {}, {}
    for name, ens, kind, hand in (
        (
            "helicene from xyz",
            rx.embed(rx.read_xyz(str(tmp_path / "helicene.xyz")), n=1, seed=3, fix=fix),
            "helical",
            Counter({"P": 1}),
        ),
        ("helicene inverted", rx.embed(helicene, n=1, seed=1, stereo="invert", fix=fix), "helical", Counter({"M": 1})),
        ("cyclophane inverted", rx.embed(cyclophane, n=2, seed=6).minimize(), "planar", planar),
    ):
        hands[name] = (len(ens.ids) > 0, [signature(ens.mol, conf_id=cid)[kind] for cid in ens.ids])
        expected[name] = (True, [hand] * len(ens.ids))
    assert hands == expected


def test_minimize_holds_a_pd_chelate_core_and_its_arrangement():
    species = rx.isomers("Br[Pd]1(Cl)NCCN1", geometry="SPL")[0]
    geometry = rx.embed(species, n=1, seed=1).mol
    palladium = next(atom for atom in geometry.GetAtoms() if atom.GetSymbol() == "Pd")
    sphere = {palladium.GetIdx(), *(donor.GetIdx() for donor in palladium.GetNeighbors())}
    core = [atom.GetIdx() for atom in geometry.GetAtoms() if atom.GetIdx() not in sphere][:3]

    out = rx.minimize(geometry, fix=[rx.Template(geometry, {i: i for i in core[:2]}), core[2]])

    assert out.n == 1
    assert sorted(out.cons.frozen) == core
    assert rx.cxsmiles(out.mol) == rx.cxsmiles(species)


def test_coembed_reads_sources_a_pair_or_a_reaction_smiles():
    written = [rx.smiles(rx.parse_smiles(side)) for side in SN2]
    pairs = [rx.coembed(*form, n=1, seed=1) for form in (SN2, (SN2,), (">>".join(SN2),))]
    assert [[rx.smiles(end.mol) for end in (pair.reactant, pair.product)] for pair in pairs] == [written] * 3


def test_coembed_takes_the_open_product_arrangement_that_follows_the_reactant():
    """A bare [PtCl(Br)(NH3)2] product is cis or trans; each reactant pairs with the one that keeps its ammines."""
    shapes = []
    for reactant in rx.isomers("[NH3:1]->[Pt+2](<-[NH3:2])(<-[Cl-:3])<-[Cl-:4].[Br-:5]"):
        pair = rx.coembed(reactant, "[NH3:1]->[Pt+2](<-[NH3:2])(<-[Cl-:3])<-[Br-:5].[Cl-:4]", n=1, seed=1)
        ends = (pair.reactant, pair.product)
        shapes.append(tuple("cis" if end.measure((0, 1, 2))["mean"] < 135 else "trans" for end in ends))
    assert sorted(shapes) == [("cis", "cis"), ("trans", "trans")]


def test_coembed_pulls_h2_toward_trans_hydride_sites_without_bonding_it():
    """H2 adding trans to Vaska's complex is drawn toward both hydride sites short of bonding it to the Ir, so every
    pair keeps its jointly relaxed geometry."""
    reactant = rx.isomers(VASKA, geometry="square_planar")[1]
    trans = next(
        mol
        for mol in rx.isomers(VASKA_H2, reference=reactant)
        if frozenset((7, 8)) in _slot_pairs(mol, OCTAHEDRAL_TRANS)
    )
    pair = rx.coembed(reactant, trans, n=4, seed=1, threads=1)
    assert {record["stage"] for record in pair.joint_results.values()} == {"joint"}


def test_coembed_keeps_a_fixed_endpoint_and_its_source_unmoved(beta_hydride):
    """The beta-hydride pair is rebuilt around its reactant, and a cis-diamminedichloropalladium around a trans one."""
    pair = beta_hydride[1][0]
    found = rx.isomers(DIAMMINE_PD, geometry="SPL")
    trans = rx.embed(found.select(label="trans"), n=1, seed=1).mol
    for name, sides, fixed in (
        ("beta-H reactant", (pair.reactant.mol, pair.product.mol), "reactant"),
        ("trans Pd product", (found.select(label="cis"), trans), "product"),
    ):
        side = ("reactant", "product").index(fixed)
        supplied = sides[side].GetConformer().GetPositions()

        rebuilt = rx.coembed(*sides, fixed=fixed, n=1, seed=1, threads=1)

        kept, built = (rebuilt.product, rebuilt.reactant) if side else (rebuilt.reactant, rebuilt.product)
        np.testing.assert_array_equal(kept.mol.GetConformer(rebuilt.ids[0]).GetPositions(), supplied, err_msg=name)
        np.testing.assert_array_equal(sides[side].GetConformer().GetPositions(), supplied, err_msg=name)
        assert built.check()[rebuilt.ids[0]].ok, name


def test_coembed_keeps_a_fixed_endpoint_outside_construction_windows():
    """A supplied geometry is judged as a calculator's result, so a bond or M-L distance past its window is kept."""
    found = rx.isomers(DIAMMINE_PD, geometry="SPL")
    trans = rx.embed(found.select(label="trans"), n=1, seed=1).mol  # N0 Pd1 Cl2 Cl3 N4
    for name, mol, partner, fixed, (a, b), length in (
        ("acetone C=O, judged on entry", embedded("CC(=O)C"), "C=C(O)C", "reactant", (1, 2), 1.47),
        ("Pd-Cl, judged after the joint pass", trans, found.select(label="cis"), "product", (1, 2), 2.54),
    ):
        pos = mol.GetConformer().GetPositions()
        pos[b] = pos[a] + length * (pos[b] - pos[a]) / np.linalg.norm(pos[b] - pos[a])
        mol.GetConformer().SetPositions(pos)
        sides = (mol, partner) if fixed == "reactant" else (partner, mol)

        pair = rx.coembed(*sides, fixed=fixed, n=1, seed=42, threads=1)

        kept = pair.reactant if fixed == "reactant" else pair.product
        np.testing.assert_array_equal(kept.mol.GetConformer(pair.ids[0]).GetPositions(), pos, err_msg=name)


def test_coembed_refuses_a_failing_fixed_endpoint_unmoved():
    acetone = embedded("CC(=O)C")
    torn = acetone.GetConformer().GetPositions()
    torn[2] += (5.0, 0.0, 0.0)  # the carbonyl O pulled off its carbon
    acetone.GetConformer().SetPositions(torn)

    with pytest.raises(rx.EmbeddingError, match="fixed reactant fails"):
        rx.coembed(acetone, "C=C(O)C", fixed="reactant", n=1, seed=42)
    np.testing.assert_array_equal(acetone.GetConformer().GetPositions(), torn)


def test_beta_hydride_with_short_preparation_keeps_valid_pairs(beta_hydride):
    _sides, pairs = beta_hydride

    assert len(pairs) == 1
    checks = [
        (all(report.ok for report in end.check().values()), end.unrelaxed) for end in (pairs.reactant, pairs.product)
    ]
    assert checks == [(True, [])] * 2  # a capped preparation starts the joint pass; it is no failure to relax


def test_coembed_keeps_beta_hydride_maps_in_its_product_order(beta_hydride):
    sides, pairs = beta_hydride
    ends = (pairs.reactant.mol, pairs.product.mol)

    maps = [{a.GetAtomMapNum(): a.GetSymbol() for a in mol.GetAtoms()} for mol in (*ends, *sides)]
    assert maps[:2] == maps[2:]
    assert _bonds_by_map(ends[0]) ^ _bonds_by_map(ends[1]) == _bonds_by_map(sides[0]) ^ _bonds_by_map(sides[1])


def test_coembed_overlays_an_unmapped_pd_ch_activation():
    """The aryl C4-H proton moves onto the phenoxide O, and each endpoint holds its own bond to it."""
    result = rx.coembed(*(rx.isomers(side, geometry="SPL").select() for side in PD_C_H_ACTIVATION), n=1, seed=1)

    ends = (result.reactant.mol, result.product.mol)
    (hydrogen,) = [atom for atom in result.react_atoms if ends[0].GetAtomWithIdx(atom).GetAtomicNum() == 1]
    parents = [end.GetAtomWithIdx(hydrogen).GetNeighbors()[0] for end in ends]
    assert (parents[0].GetIdx(), parents[1].GetSymbol()) == (4, "O")
    for end, parent, reach in zip(ends, parents, (1.2, 1.1), strict=True):
        xyz = end.GetConformer(result.ids[0]).GetPositions()
        assert np.linalg.norm(xyz[parent.GetIdx()] - xyz[hydrogen]) < reach


def test_coembed_names_each_endpoint_failure_of_a_pt_insertion():
    hydride = rx.isomers("[Pt+2:1]1(<-[H-:2])(<-[Cl-:3])(<-[PH3:4])<-[CH2:5]=[CH2:6]->1", geometry="SPL")[0]
    ethyl = rx.isomers("[Pt+2:1](<-[Cl-:3])(<-[PH3:4])<-[CH2-:6][CH2:5][H:2]", geometry="SPL")[0]  # H slot vacant
    starved = rx.CoEmbedParams(seed_relax_iters=1, joint_max_iters=1, max_cycles=1)

    with pytest.raises(rx.EmbeddingError) as raised:
        rx.coembed((rx.cxsmiles(hydride), rx.cxsmiles(ethyl)), n=1, seed=1, coembed_params=starved, threads=1)

    assert raised.value.failures
    for failure in raised.value.failures:
        assert failure.atoms, failure
        assert failure.detail.startswith(("reactant:", "product:")), failure


def test_wet_pd_diammine_coembeds_modes_keeping_failed_counts():
    """'auto' and the same modes passed from `rx.contacts` give one pair or one error per mode."""
    found = rx.isomers(DIAMMINE_PD, geometry="SPL")
    wet = [rx.cxsmiles(found.select(label=label)).replace(" |", ".O |") for label in ("cis", "trans")]
    modes = rx.contacts(rx.parse_smiles(wet[0]))

    pairs, chosen = (rx.coembed(*wet, contacts=request, n=1, seed=1, threads=1) for request in ("auto", modes))

    assert (type(pairs), type(chosen)) == (rx.CoembeddedSet, rx.CoembeddedSet)
    assert [pair.reactant.tag for pair in chosen] == [pair.reactant.tag for pair in pairs if pair.reactant.tag]
    assert pairs[-1].reactant.tag == {}
    assert pairs
    assert pairs.errors
    assert len(pairs) + len(pairs.errors) == len(modes) + 1
    assert all(error.failures for error in pairs.errors)
    for pair in pairs:
        assert pair.reactant.tag == pair.product.tag
        if pair.reactant.tag:
            assert pair.reactant.tag["nci"] in modes
        for endpoint in (pair.reactant, pair.product):
            assert all(report.ok for report in endpoint.check().values())


def test_coembed_holds_contacts_unless_the_reaction_bonds_them():
    """Automatic pair modes drop moving-H contacts and end with None; explicit reactant modes still hold."""
    pair_results = rx.coembed("CC(=O)O.CN>>CC(=O)[O-].C[NH3+]", contacts=("HB",), n=1, seed=1)
    assert type(pair_results) is rx.CoembeddedSet
    pair_labels = [result.reactant.tag.get("nci") for result in pair_results]
    assert pair_labels == [result.product.tag.get("nci") for result in pair_results]
    assert pair_labels[-1] is None
    assert not any(label and "O3->N5" in label for label in pair_labels)
    assert any(label and "N5->O2" in label for label in pair_labels)

    reactant_modes = rx.contacts(rx.parse_smiles("CC(=O)O.CN"), kinds=("HB",))
    explicit = rx.coembed("CC(=O)O.CN>>CC(=O)[O-].C[NH3+]", contacts=reactant_modes, n=1, seed=1)
    labels = [result.reactant.tag["nci"] for result in explicit]
    assert any("O3->N5" in label for label in labels)
    for result in explicit:
        ends = (result.reactant.mol, result.product.mol)
        held = [set(end.cons.contacts.distances) for end in (result.reactant, result.product)]
        for i, j in held[0]:
            formed = ends[0].GetBondBetweenAtoms(i, j) is None and ends[1].GetBondBetweenAtoms(i, j) is not None
            assert ((i, j) in held[1]) is not formed, (labels, i, j)
