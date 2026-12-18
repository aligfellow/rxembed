"""`perception/contacts.py`: the `KINDS` registry, the contacts a structure offers, binding modes and their holds."""

from collections import Counter

import numpy as np
import pytest
from rdkit import Chem

import rxembed as rx
from rxembed.geometry.bounds import probe_conformer
from rxembed.perception import contacts
from rxembed.perception.contacts import Contact
from tests.geometry_fixtures import placed
from tests.metal_fixtures import FERROCENE_ONE_FACE

_ALL_PROPS = Chem.PropertyPickleOptions.AllProps
_X, _Y, _Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def _mol(smiles):
    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def _hexagon(centre, u, v, radius, phase=0.0):
    angles = phase + np.arange(6) * np.pi / 3
    return [np.add(centre, radius * (np.cos(t) * np.array(u) + np.sin(t) * np.array(v))) for t in angles]


def _benzenes(centre, u, v, phase=0.0):
    """Return two benzenes: one flat at the origin, one centred at `centre` in the plane of `u` and `v`."""
    rings = [((0, 0, 0), _X, _Y, 0.0), (centre, u, v, phase)]
    carbons = [p for c, a, b, t in rings for p in _hexagon(c, a, b, 1.39, t)]
    return placed(_mol("c1ccccc1.c1ccccc1"), carbons + [p for c, a, b, t in rings for p in _hexagon(c, a, b, 2.48, t)])


def _butadiene(z):
    """Return s-trans butadiene's carbons and hydrogens in the plane at height `z`, centred on the z axis."""
    carbons = [(-1.40, 1.16, z), (-0.73, 0.0, z), (0.73, 0.0, z), (1.40, -1.16, z)]
    hydrogens = [(-2.48, 1.16, z), (-0.86, 2.10, z), (-1.27, -0.94, z), (1.27, 0.94, z), (2.48, -1.16, z)]
    return carbons, [*hydrogens, (0.86, -2.10, z)]


def _over_butadiene(smiles):
    """Return a benzene or a butadiene, flat at the origin, under a butadiene 3.6 A above it."""
    top_c, top_h = _butadiene(3.6)
    if smiles.startswith("c1"):
        ring = _hexagon((0, 0, 0), _X, _Y, 1.39)
        return placed(_mol(smiles), [*ring, *top_c, *_hexagon((0, 0, 0), _X, _Y, 2.48), *top_h])
    low_c, low_h = _butadiene(0.0)
    return placed(_mol(smiles), [*low_c, *top_c, *low_h, *top_h])


# Per kind with candidates, a pair it fires on and a near miss it must not fire on (None where none is pinned); a kind
# only a geometry makes has its geometry in OBSERVED. A new kind adds its row to one of them.
PARTNERS = {
    "HB": ("CO.n1ccccc1", None),
    "XB": ("CI.n1ccccc1", None),
    "ChB": ("CSC.n1ccccc1", "COC.n1ccccc1"),  # an ether O has no usable sigma hole; its S congener does
    "PnB": ("C[As](C)C.n1ccccc1", None),
    "IONIC": ("[Na+].[Cl-]", None),
    "CATLP": ("[Na+].O", None),
    "CHPI": ("c1ccccc1.C", None),
    "HBPI": ("c1ccccc1.O", None),
    "CATPI": ("c1ccccc1.[NH4+]", "C1CCCCC1.[NH4+]"),  # a saturated ring has no pi face
    "ANPI": ("c1ccccc1.[Cl-]", None),
    "HALPI": ("c1ccccc1.CI", None),
}
OBSERVED = {
    "PIPI": lambda: _benzenes((0, 0, 3.6), _X, _Y),
    "PIPIT": lambda: _benzenes((0, 0, 4.9), _X, _Z, phase=np.pi / 6),  # an edge H points at the lower face
    "PIPIRD": lambda: _over_butadiene("c1ccccc1.C=CC=C"),
    "PIPIDD": lambda: _over_butadiene("C=CC=C.C=CC=C"),
}


def _windows(terms, arity):
    return {key: window for key, window in terms.items() if len(key) == arity}


def test_each_contact_kind_is_found_and_held_by_its_row():
    """An atom contact holds its row's window, its top clipped to xyzgraph's cutoff but for HB, and its orientation; a
    ring contact holds its height over the centroid, within the cutoff; a kind with no hold is refused naming the kinds
    that can be held. A silent partner forms none."""
    from xyzgraph.nci import NCICandidate

    read, expected = {}, {}
    for kind in contacts.KINDS.values():
        audible, silent = PARTNERS.get(kind.name, (None, None))
        if audible:
            mol = probe_conformer(Chem.AddHs(rx.parse_smiles(audible)), 0xC0FFEE)
            found = rx.contacts(mol, modes=False, kinds=(kind.name,))
        else:
            mol = OBSERVED[kind.name]()
            found = rx.contacts(mol, observed=True, kinds=(kind.name,))
        held, holds = [], []
        for (contact,) in found.values():
            if not (kind.window or kind.height):
                with pytest.raises(ValueError, match="cannot hold"):
                    rx.embed(mol, contacts=contact, n=1)
                continue
            cutoff = contacts.analyzer(mol).cutoff(
                NCICandidate(kind=kind.name, site_a=contact.site_a, site_b=contact.site_b)
            )
            terms = contacts.contact_terms([contact], mol)
            spans = _windows(terms, 2)
            if kind.height is not None:
                pos = mol.GetConformer().GetPositions()
                centre = pos[list(contact.site_b)].mean(0)
                radius = {
                    key: np.linalg.norm(pos[next(a for a in key if a in contact.site_b)] - centre) for key in spans
                }
                height = min(kind.height, cutoff)
                held.append(
                    (
                        all(0 < lo < hi for lo, hi in spans.values()),
                        all((lo + hi) / 2 >= height for lo, hi in spans.values()),
                        all(hi <= np.hypot(cutoff, radius[key]) + 1e-9 for key, (_lo, hi) in spans.items()),
                    )
                )
                holds.append((True, True, True))
            elif kind.window is not None:
                held.append((set(spans.values()), set(_windows(terms, 3).values())))
                lo, hi = kind.window
                top = hi if kind.name == "HB" else min(hi, cutoff)
                holds.append(({(lo, top)}, {kind.orient} if kind.orient else set()))
        labels = {label.split(":")[0] for label in found}
        heard = silent is not None and bool(rx.contacts(_mol(silent), modes=False, kinds=(kind.name,)))
        read[kind.name] = (labels, heard, held)
        expected[kind.name] = ({kind.name}, False, holds)
    assert read == expected


def test_each_detector_type_is_read_by_exactly_one_kind():
    from xyzgraph.nci import NCI_TYPES

    assert Counter(read for kind in contacts.KINDS.values() for read in kind.reads) == Counter(NCI_TYPES)


_WATER_DIMER = [(0, 0, 0), (2.8, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0), (3.45, 0.72, 0), (3.45, -0.72, 0)]
_AMMONIUM_CHLORIDE = [(0, 0, 0), (2.9, 0, 0), (1.03, 0, 0), (-0.34, 0.97, 0), (-0.34, -0.49, 0.84)]
_AMMONIUM_CHLORIDE += [(-0.34, -0.49, -0.84)]  # H2 points at the chloride
_PD_AMMINE_WATER = "[Cl-]->[Pd+2](<-[NH3])(<-[NH3])<-[NH3].O"  # Cl0 Pd1 N2 N3 N4, then water O5


def _water_dimer():
    """Return the water dimer O0-H2...O1, its second conformer pulled 10 A apart."""
    mol = placed(_mol("O.O"), _WATER_DIMER)
    separated = Chem.Conformer(mol.GetConformer())
    separated.SetPositions(separated.GetPositions() + [(10 * (i in (1, 4, 5)), 0, 0) for i in range(6)])
    mol.AddConformer(separated, assignId=True)
    return mol


def _sulfide_ammonia():
    """Return dimethyl sulfide's S1 3.6 A from ammonia's N3, its C2 straight opposite N3 and C0 bent off, off-origin."""
    mol = Chem.MolFromSmiles("CSC.N")
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.SetPositions(np.add([(-1.41, 0.51, 0), (0, 0, 0), (-1.5, 0, 0), (2.9, 0, 0)], (1.0, -2.0, 3.0)))
    mol.AddConformer(conformer)
    return Chem.AddHs(mol, addCoords=True)


def _benzene_iodomethane():
    """Return iodomethane's I7 4 A over a benzene centroid with its C6 behind it, an X-pi contact."""
    ring_h = _hexagon((0, 0, 0), _X, _Y, 2.48)
    return placed(
        _mol("c1ccccc1.CI"),
        [*_hexagon((0, 0, 0), _X, _Y, 1.4), (0, 0, 4), (0, 0, 3), *ring_h, (1, 0, 4), (-0.5, 0.8, 4), (-0.5, -0.8, 4)],
    )


def _propanediol():
    """Return propane-1,3-diol with O0-H5 aimed at O4 of the same molecule."""
    points = [(0, 0, 0), (-1, 1, 0), (-1, 2, 1), (2, 1, 1), (2.8, 0, 0), (0.96, 0, 0)]
    return placed(_mol("OCCCO"), [*points, *((i, 5, 0) for i in range(6)), (3.5, 0.7, 0)])


def _platinum_hydride():
    """Return ammonia 2.9 A from a platinum hydride's H1, its H3 aimed at H1."""
    mol = Chem.AddHs(rx.parse_smiles("N.[H-]->[Pt+2]", remove_hs=False))
    return placed(mol, [(0, 0, 0), (2.9, 0, 0), (4.4, 0, 0), (1.02, 0, 0), (-0.34, 0.96, 0), (-0.34, -0.48, 0.84)])


def _protected_h_contacts(fragment):
    """Return `fragment`, water and benzene placed so the fragment's H1 (deuterium, map 7) can reach both."""
    mol = Chem.AddHs(rx.parse_smiles(fragment + ".O.c1ccccc1", remove_hs=False))
    ring = mol.GetRingInfo().AtomRings()[0]
    oxygen = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "O")
    points = np.array([(-1, 0.2 * i, 1) for i in range(mol.GetNumAtoms())], float)
    points[[0, 1, oxygen]] = [(0, 0, 0), (1, 0, 0), (2.6, 0, 0)]
    for i, atom in enumerate(mol.GetAtomWithIdx(oxygen).GetNeighbors()):
        points[atom.GetIdx()] = (2.9, (-1) ** i * 0.9, 0)
    points[list(ring)] = _hexagon((0, 0, -3), _X, _Y, 1.39)
    mol = placed(mol, points)
    mol.GetAtomWithIdx(1).SetIsotope(2)
    mol.GetAtomWithIdx(1).SetAtomMapNum(7)
    return mol


def _implicit_ammonia_water():
    """Return ammonia and water with implicit H, the water O 2.8 A out along the N-H that observation places."""
    mol = Chem.MolFromSmiles("N.O")
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(True)
    conformer.SetAtomPosition(1, (4, 0, 0))
    mol.AddConformer(conformer)
    h = Chem.AddHs(mol, addCoords=True).GetConformer().GetPositions()[2]
    mol.GetConformer().SetAtomPosition(1, tuple(2.8 * h / np.linalg.norm(h)))
    return mol


def _reads_unchanged(mol, **options):
    """Return the labels `rx.contacts` gives for `mol`, checking that it returns Contacts and leaves `mol` as it was."""
    before = mol.ToBinary(_ALL_PROPS)
    found = rx.contacts(mol, **options)
    assert all(isinstance(group, tuple) and all(isinstance(c, Contact) for c in group) for group in found.values())
    assert mol.ToBinary(_ALL_PROPS) == before
    return found


def test_contacts_observed_reads_a_conformer_as_xyzgraph_does():
    """Each contact names its references: an H anchor, a sigma-hole apex in brackets, an H placed on a copy by index."""
    rows = (
        ("water dimer", _water_dimer(), {"conf_id": 0}, {"HB:O0H2->O1"}),
        ("dimer apart", _water_dimer(), {"conf_id": 1}, set()),
        ("implicit H", _implicit_ammonia_water(), {}, {"HB:N0H2->O1"}),
        ("propanediol", _propanediol(), {"kinds": ("HB",)}, {"HB:O0H5->O4"}),
        ("Me2S ammonia", _sulfide_ammonia(), {"kinds": ("ChB",)}, {"ChB:S1[C0]->N3"}),
        ("T benzenes", OBSERVED["PIPIT"](), {"kinds": ("PIPIT",)}, {"PIPIT:pi(6,7,8,9,10,11)[H22]->pi(0,1,2,3,4,5)"}),
    )
    read = {name: set(_reads_unchanged(mol, observed=True, **options)) for name, mol, options, _labels in rows}
    assert read == {name: labels for name, *_, labels in rows}


def test_contact_candidates_keep_native_sites_in_kind_order():
    """A metal-bound chloride or hydride still accepts an H-bond, and a chloride bound only to Pd has no sigma hole."""
    pd_ammine = {f"HB:N{n}H{h}->{a}" for n in (2, 3, 4) for h in range(3 * n, 3 * n + 3) for a in ("Cl0", "O5")}
    thiol_hb, thiol_chb = (
        ["HB:S1H6->N2", "HB:N2H7->S1", "HB:N2H8->S1", "HB:N2H9->S1"],
        ["ChB:S1[C0]->N2", "ChB:S1[H6]->N2"],
    )
    rows = (
        ("water dimer", _water_dimer(), ("HB",), {"HB:O0H2->O1", "HB:O0H3->O1", "HB:O1H4->O0", "HB:O1H5->O0"}),
        ("Me2S ammonia", _sulfide_ammonia(), ("ChB",), {"ChB:S1[C0]->N3", "ChB:S1[C2]->N3"}),
        ("MeSH ammonia", _mol("CS.N"), ("HB", "ChB"), thiol_hb + thiol_chb),
        ("sigma first", _mol("CS.N"), ("ChB", "HB"), thiol_chb + thiol_hb),
        ("NH3 on Pt-H", _platinum_hydride(), ("HB",), {"HB:N0H3->H1", "HB:N0H4->H1", "HB:N0H5->H1"}),
        ("water on Pd ammines", _mol(_PD_AMMINE_WATER), ("HB",), pd_ammine | {"HB:O5H15->Cl0", "HB:O5H16->Cl0"}),
        ("Pd chloride", _mol(_PD_AMMINE_WATER), ("XB",), set()),
    )
    read = {name: type(labels)(_reads_unchanged(mol, modes=False, kinds=kinds)) for name, mol, kinds, labels in rows}
    assert read == {name: labels for name, *_, labels in rows}


def test_contact_modes_rank_the_inter_fragment_grips_offered():
    """Each mode holds one direction of a reciprocal pair, the stronger style on a site pair, up to two bent contacts on
    one acceptor and the most opposite sigma-hole reference; modes rank by count, strength, then acceptor charge and
    basicity. An ordinary H is allocated later (None); a molecular or bridging H keeps its index."""
    ammonium_chloride = placed(_mol("[NH4+].[Cl-]"), _AMMONIUM_CHLORIDE)
    for name, mol, kinds, modes in (
        ("water dimer, one mode by symmetry", _water_dimer(), ("HB",), [("HB:O0->O1", (None,))]),
        ("NH4Cl", ammonium_chloride, ("IONIC",), [("IONIC:N0->Cl1", (None,))]),
        ("NH4Cl prefers HB", ammonium_chloride, ("IONIC", "HB"), [("HB:N0->Cl1", (None,))]),
        ("Me2S ammonia", _sulfide_ammonia(), ("ChB",), [("ChB:S1->N3", (2,))]),
        ("MeSH ammonia", _mol("CS.N"), ("ChB", "HB"), [("HB:S1->N2", (None,)), ("HB:N2->S1", (None,))]),
        ("imine N first", _mol("CO.CC(=NC)CCC(C)=O"), None, [("HB:O1->N4", (None,)), ("HB:O1->O10", (None,))]),
        ("pyrrole-type N spent", _mol("CO.Cn1ccnc1"), None, [("HB:O1->N6", (None,))]),
        ("anionic O first", _mol("CO.C[O-].CC(C)=O"), None, [("HB:O1->O3", (None,)), ("HB:O1->O7", (None,))]),
        ("water over benzene", _mol("c1ccccc1.O"), ("HBPI",), [("HBPI:O6->pi(0,1,2,3,4,5)", (None,))]),
        (
            "three NH donors on anionic Cl-",
            _mol("C[NH3+].C[NH2+]C.C[NH+](C)C.[Cl-]"),
            ("HB",),
            [("HB:N3,N1,N6->Cl9", (None, None, None))],
        ),
        (
            "three NH donors on neutral carbonyl O stay capped at two",
            _mol("C[NH3+].C[NH2+]C.C[NH+](C)C.CC(C)=O"),
            ("HB",),
            [("HB:N3,N1->O12", (None, None)), ("HB:N3,N6->O12", (None, None)), ("HB:N1,N6->O12", (None, None))],
        ),
        (
            "acid amine",
            rx.parse_smiles("CC(=O)O.CN"),
            None,
            [("HB:N5->O2 + HB:O3->N5", (None, None)), ("HB:O3->N5", (None,)), ("HB:N5->O3", (None,))],
        ),
        (
            "thiourea ranks bifurcated H-bond ahead of standalone chalcogen bond",
            _mol("NC(=S)N.CC(C)=O"),
            None,
            [("HB:N0,N3->O7", (None, None)), ("ChB:S2->O7", (1,))],
        ),
        ("either acetate O alike", _mol("CCC[NH3+].CC(=O)[O-]"), ("HB",), [("HB:N3->O7", (None,))]),
        ("H2", _protected_h_contacts("[H][H]"), ("HB",), [("HB:H0H1,H1H0->O2", (1, 0))]),
        ("bridging B-H", _protected_h_contacts("[BH3-][H]->[Fe+]"), ("HB",), [("HB:B0H1->O3", (1,))]),
    ):
        found = _reads_unchanged(mol, kinds=kinds)
        assert [(label, tuple(c.via for c in mode)) for label, mode in found.items()] == modes, name


def test_contacts_refuses_a_request_it_cannot_read():
    assert rx.contacts(_mol("O.O"), kinds="HB") == rx.contacts(_mol("O.O"), kinds=("HB",))
    for options, error in (
        ({"observed": True}, "has no conformer"),
        ({"kinds": ("HX",)}, r"unknown contact kind\(s\) \['HX'\]"),
        ({"kinds": "HX"}, r"unknown contact kind\(s\) \['HX'\]"),
    ):
        with pytest.raises(ValueError, match=error):
            rx.contacts(_mol("O.O"), **options)


def test_observed_contacts_yield_one_tuple_per_conformer():
    """A dative bond joins a diammine palladium dichloride into one fragment, which has no inter-fragment contact."""
    diammine = placed(
        rx.parse_smiles("N->[Pd+2](<-[Cl-])(<-[Cl-])<-N"), [(2, 0, 0), (0, 0, 0), (-2.3, 0, 0), (0, 2.3, 0), (0, -2, 0)]
    )
    water = (Contact(kind="HB", site_a=(0,), site_b=(1,), via=2),)
    rows = (
        ("water dimer", _water_dimer(), [0, 1], [water, ()]),
        ("Pd diammine", diammine, [0, 0], [(), ()]),
        ("no conformer", _water_dimer(), [], []),
    )
    read = {name: list(contacts.observed_contacts(mol, ids, interfragment=True)) for name, mol, ids, _found in rows}
    assert read == {name: found for name, *_, found in rows}


def test_contact_modes_combine_explicit_kinds_and_keep_pure_fallbacks():
    """Explicit mixed kinds produce cooperative modes ahead of pure single-kind fallbacks, respecting donor H counts."""
    mol = _mol("[NH4+].O.O." + ".".join(["c1ccccc1"] * 4))

    modes = rx.contacts(mol, kinds=("HB", "CATPI", "HBPI"), max_modes=None)

    assert modes
    top = next(iter(modes.values()))
    ammonium = [contact for contact in top if contact.site_a == (0,)]
    assert Counter(contact.kind for contact in ammonium) == {"HB": 1, "CATPI": 1}
    assert any({c.kind for c in mode} == {"HB"} for mode in modes.values())
    assert any({c.kind for c in mode} == {"CATPI"} for mode in modes.values())
    for mode in modes.values():
        assert contacts.contact_terms(mode, mol)
    # Explicit mixed mode with water spending one H for HB and one for HBPI.
    mixed = (
        Contact(kind="HB", site_a=(0,), site_b=(1,)),
        Contact(kind="CATPI", site_a=(0,), site_b=(3, 4, 5, 6, 7, 8)),
        Contact(kind="HB", site_a=(1,), site_b=(2,)),
        Contact(kind="HBPI", site_a=(1,), site_b=(9, 10, 11, 12, 13, 14)),
    )
    assert contacts.contact_terms(mixed, mol)


def test_sigma_hole_capacity_and_cooperative_catalysts():
    """Lone-pair capacity scales sigma holes, strong directional kinds cooperate, and BIMP triple-HB outranks ChB."""
    huber = _reads_unchanged(rx.parse_smiles("Cn1cc[n+](-c2cccc(-[n+]3ccn(C)c3I)c2)c1I.[Cl-]"))
    assert list(huber) == ["XB:I16,I19->Cl20", "IONIC:N4,N10->Cl20"]

    selenocyanate = _reads_unchanged(rx.parse_smiles("N#C[Se]c1ccccc1[Se]C#N.[Cl-]"))
    assert next(iter(selenocyanate)) == "ChB:Se2,Se9->Cl12"

    tris_iodo = _reads_unchanged(rx.parse_smiles("Ic1cc(I)cc(I)c1.[Cl-]"))
    assert list(tris_iodo) == ["XB:I0,I4,I7->Cl9"]

    carbonyl = _reads_unchanged(rx.parse_smiles("IC#C.IC#C.CC(=O)C"))
    assert "XB:I0,I3->O8" in carbonyl

    amine = _reads_unchanged(rx.parse_smiles("IC#C.IC#C.CN(C)C"))
    assert not any(sum(c.site_b == (7,) for c in mode) > 1 for mode in amine.values())

    bifunctional = _reads_unchanged(rx.parse_smiles("Ic1cccc(NC(=S)N)c1.[Cl-]"))
    assert list(bifunctional) == ["HB/XB:N6,N9,I0->Cl11", "HB:N6,N9->Cl11", "XB:I0->Cl11", "ChB:S8->Cl11"]

    bimp = _reads_unchanged(
        rx.parse_smiles("CP(=[NH+]C[C@@H](NC(=S)Nc1ccccc1)C)(C)C.[CH2-][CH]=[O].[CH2]=[CH][CH]=[O]")
    )
    top_six = list(bimp.values())[:6]
    assert all(len(mode) == 3 and all(c.kind == "HB" for c in mode) for mode in top_six)


def test_auto_or_chosen_modes_embed_one_member_each():
    """'auto' embeds every mode `rx.contacts` lists; a chosen subset of them gives a set of just those."""
    species = rx.isomers("[H-]->[Pt+2](<-[Cl-])(<-[Cl-])<-[Cl-].N", geometry="SPL")[0]
    modes = rx.contacts(species)
    label, mode = next(iter(modes.items()))

    embedded = rx.embed(species, contacts="auto", n=1, seed=1)
    chosen = rx.embed(species, contacts={label: mode}, n=1, seed=1)

    assert type(chosen) is rx.EnsembleSet
    assert ([ens.tag["nci"] for ens in embedded], [ens.tag["nci"] for ens in chosen]) == (list(modes), [label])


_WATER_CONTACT = Contact(kind="HB", site_a=(0,), site_b=(1,), via=2)
_HALOGEN_PI = Contact(kind="HALPI", site_a=(7,), site_b=(0, 1, 2, 3, 4, 5), via=6)
_HALOGEN_PI_UNREFERENCED = Contact(kind="HALPI", site_a=(7,), site_b=(0, 1, 2, 3, 4, 5))


def test_parse_contacts_reads_each_accepted_form_once():
    """One Contact, or a sequence such as a binding mode, is held together, and labelled modes each apart; halogen-pi
    may drop its reference."""
    rows = (
        (None, None),
        ("auto", "auto"),
        ("HB", ("HB",)),
        (("HB",), ("HB",)),
        (["HB", "XB"], ("HB", "XB")),
        ("input", "input"),
        ({"HB:O0H2->O1": [_WATER_CONTACT]}, {"HB:O0H2->O1": (_WATER_CONTACT,)}),
        (_WATER_CONTACT, (_WATER_CONTACT,)),
        ([_WATER_CONTACT], (_WATER_CONTACT,)),
        ((_HALOGEN_PI, _HALOGEN_PI_UNREFERENCED), (_HALOGEN_PI, _HALOGEN_PI_UNREFERENCED)),
    )
    assert [contacts.parse_contacts(given) for given, _parsed in rows] == [parsed for _given, parsed in rows]


def test_parse_contacts_refuses_a_form_naming_what_it_takes():
    for given, error, message in (
        ({(0, 1): (2.5, 3.0)}, TypeError, "goes to constrain="),
        ([1, 2], TypeError, "rx.contacts' modes"),
        ("Auto", TypeError, "rx.contacts' modes"),
        ("PIPI", ValueError, "cannot hold"),
        (("HB", "hbond"), ValueError, r"unknown contact kind\(s\) \['hbond'\]"),
        (("PIPI",), ValueError, "cannot hold"),
        (Contact(kind="hbond", site_a=(0,), site_b=(1,), via=2), ValueError, "cannot hold"),  # a detector type
        (Contact(kind="IONIC", site_a=(0,), site_b=(1,), via=2), ValueError, "cannot hold"),  # an ion has no H
        (Contact(kind="PIPI", site_a=(0, 1, 2, 3, 4, 5), site_b=(6, 7, 8, 9, 10, 11)), ValueError, "cannot hold"),
    ):
        with pytest.raises(error, match=message):
            contacts.parse_contacts(given)


def test_contact_modes_give_the_modes_each_request_form_holds():
    """'input' holds the inter-fragment contacts the first conformer makes, every H the detector names; given modes
    keep their labels, given Contacts are one mode named by its contacts, and no modes or 'auto' with no inter-fragment
    contact none."""
    held = {(1, 2): (1.6, 2.2), (0, 2, 1): (140.0, 180.0)}
    bifurcated = placed(
        _mol("O.O"), [(0, 0, 0), (2.8, 0, 0), (0.8, 0.4, 0), (0.8, -0.4, 0), (3.7, 0.4, 0), (3.7, -0.4, 0)]
    )
    rows = (
        ("dimer input", _water_dimer(), "input", {"HB:O0H2->O1": held}),
        (
            "bifurcated input",
            bifurcated,
            "input",
            {"HB:O0H2,O0H3->O1": held | {(1, 3): (1.6, 2.2), (0, 3, 1): (140.0, 180.0)}},
        ),
        ("propanediol input", _propanediol(), "input", {None: None}),
        ("modes", _water_dimer(), {"HB:O0H2->O1": (_WATER_CONTACT,)}, {"HB:O0H2->O1": held}),
        ("no modes", _water_dimer(), {}, {None: None}),
        ("contacts", _water_dimer(), (_WATER_CONTACT,), {"HB:O0H2->O1": held}),
        ("methanes auto", _mol("C.C"), "auto", {None: None}),
        ("methanes by kind", _mol("C.C"), ("HB",), {None: None}),
    )
    read = {name: contacts.contact_modes(mol, request) for name, mol, request, _modes in rows}
    assert read == {name: modes for name, *_, modes in rows}


def test_contacts_keep_at_most_max_modes_best_first():
    mol = _mol("C[NH3+].C[NH2+]C.C[NH+](C)C.CC(C)=O")
    every = rx.contacts(mol, kinds=("HB",))

    assert len(every) == 3
    assert list(rx.contacts(mol, kinds=("HB",), max_modes=1)) == list(every)[:1]
    with pytest.raises(ValueError, match="max_modes=0"):
        rx.contacts(mol, max_modes=0)


def test_contact_modes_judge_a_pairs_symmetry_and_anionic_moving_h_capacity():
    """Pair symmetry distinguishes reacting sides, closes with None, and lets anionic O hold moving H + 2 HBs."""
    mol = _mol("O.CC(C)=O.CC(C)=O")
    product = Chem.RWMol(mol)
    product.RemoveBond(1, 2)

    alone = contacts.contact_modes(mol, ("HB",))
    pair = contacts.contact_modes(mol, ("HB",), product=product)

    assert (len(alone), set(pair)) == (1, {"HB:O0->O4", "HB:O0->O8", None})
    assert list(pair)[-1] is None

    # Proton transfer to base beside bifurcated thiourea on anionic [O-]: moving H + 2 HBs fit on 3-lp [O-].
    reactant = Chem.AddHs(
        rx.parse_smiles(
            "[N:1]([CH3:2])([CH3:3])[CH3:4].[O:5]([H:6])[CH3:7].[NH:8]([CH3:9])[C:10](=[S:11])[NH:12][CH3:13]"
        )
    )
    # Align product with H6 moved from O5 onto N1 -> [NH+]Me3 . [O-]Me . thiourea
    prod = Chem.RWMol(reactant)
    n1 = next(a.GetIdx() for a in prod.GetAtoms() if a.GetAtomMapNum() == 1)
    o5 = next(a.GetIdx() for a in prod.GetAtoms() if a.GetAtomMapNum() == 5)
    h6 = next(a.GetIdx() for a in prod.GetAtoms() if a.GetAtomMapNum() == 6)
    prod.RemoveBond(o5, h6)
    prod.AddBond(n1, h6, Chem.BondType.SINGLE)
    prod.GetAtomWithIdx(n1).SetFormalCharge(1)
    prod.GetAtomWithIdx(o5).SetFormalCharge(-1)
    prod_mol = prod.GetMol()
    Chem.SanitizeMol(prod_mol)
    # Test reverse direction where reactant starts with anionic [O-] (3 lp) + moving H6 on [NH+]Me3
    rev_modes = contacts.contact_modes(prod_mol, ("HB",), product=reactant)
    assert any(label and "N" in label and "," in label and f"O{o5}" in label for label in rev_modes)


def test_contacts_input_refuses_a_structure_with_no_geometry():
    with pytest.raises(ValueError, match="contacts='input' holds the contacts an input geometry makes"):
        contacts.contact_modes(_mol("O.O"), "input")


def _deuterated_water_on_ammonias():
    mol = _mol("O.N.N.N")
    mol.GetAtomWithIdx(4).SetIsotope(2)
    mol.GetAtomWithIdx(4).SetAtomMapNum(7)
    return mol


def test_contact_terms_hold_each_contact_spending_one_h_each():
    """An explicit H is reserved before a deferred request takes its donor's first free ordinary H; an explicit H may
    bifurcate, and a sigma hole keeps its chosen reference with no geometry."""
    deferred = Contact(kind="HB", site_a=(0,), site_b=(1,))
    over = np.hypot(3.31, 1.4)  # I held at xyzgraph's 3.31 A cutoff over the centroid, below the row's 3.5 A
    halogen_pi = {(i, 7): (pytest.approx(over - 0.3, abs=0.01), pytest.approx(over, abs=0.01)) for i in range(6)}
    for name, mol, held, terms in (
        (
            "NH4Cl ion pair",
            placed(_mol("[NH4+].[Cl-]"), _AMMONIUM_CHLORIDE),
            (Contact(kind="IONIC", site_a=(0,), site_b=(1,)),),
            {(0, 1): (2.6, pytest.approx(3.40, abs=0.01))},  # xyzgraph never reports this pair past 3.40 A
        ),
        (
            "Me2S pyridine",
            _mol("CSC.n1ccccc1"),
            (Contact(kind="ChB", site_a=(1,), site_b=(3,), via=2),),
            {(1, 3): (3.0, pytest.approx(3.48, abs=0.01)), (2, 1, 3): (155.0, 180.0)},  # S...N cut at 3.48 A
        ),
        (
            "D2O on ammonias",
            _deuterated_water_on_ammonias(),
            (deferred, *(Contact(kind="HB", site_a=(0,), site_b=(a,), via=4) for a in (2, 3)), deferred),
            {(1, 5): (1.6, 2.2), (0, 5, 1): (140.0, 180.0)}
            | {(a, 4): (1.6, 2.2) for a in (2, 3)}
            | {(0, 4, a): (140.0, 180.0) for a in (2, 3)},
        ),
        (
            "H2 named H",
            _protected_h_contacts("[H][H]"),
            (Contact(kind="HB", site_a=(0,), site_b=(2,), via=1),),
            {(1, 2): (1.6, 2.2), (0, 1, 2): (140.0, 180.0)},
        ),
        (
            "borane terminal H",
            _protected_h_contacts("[BH3-][H]->[Fe+]"),
            (Contact(kind="HB", site_a=(0,), site_b=(3,)),),
            {(3, 10): (1.6, 2.2), (0, 10, 3): (140.0, 180.0)},
        ),
        ("MeI over benzene", _benzene_iodomethane(), (_HALOGEN_PI, _HALOGEN_PI_UNREFERENCED), halogen_pi),
    ):
        before = mol.ToBinary(_ALL_PROPS)
        assert contacts.contact_terms(held, mol) == terms, name
        assert mol.ToBinary(_ALL_PROPS) == before, name


def test_contact_terms_refuse_a_donor_with_no_free_ordinary_h():
    reserved = tuple(Contact(kind="HB", site_a=(0,), site_b=(3,), via=h) for h in (10, 11, 12))
    for mol, held, message in (
        (
            _mol("CO.N.N"),
            tuple(Contact(kind="HB", site_a=(1,), site_b=(a,)) for a in (2, 3)),
            r"no free ordinary H on O1.*fewer contacts",
        ),
        (_protected_h_contacts("[H][H]"), (Contact(kind="HB", site_a=(0,), site_b=(2,)),), "explicit via H"),
        (
            _protected_h_contacts("[BH3-][H]->[Fe+]"),
            (*reserved, Contact(kind="HB", site_a=(0,), site_b=(3,))),
            r"no free ordinary H on B0.*explicit via H",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            contacts.contact_terms(held, mol)


def test_cation_pi_windows_end_at_the_detector_distance():
    """An ammonium over a pyridine stretched off its regular hexagon."""
    mol = Chem.MolFromSmiles("n1ccccc1.[NH4+]")
    ring = np.array(_hexagon((0, 0, 0), _X, _Y, 1.39))
    ring[0] *= 1.08
    centroid = ring.mean(0)
    mol = placed(mol, [*ring, np.add(centroid, (0.2, 0.1, 3.0))])

    terms = contacts.contact_terms((Contact(kind="CATPI", site_a=(6,), site_b=tuple(range(6))),), mol)

    upper_sq = np.array([terms[(i, 6)][1] ** 2 for i in range(6)])
    # sum |x - r_i|^2 = n |x - centroid|^2 + sum |r_i - centroid|^2, so this height meets the mean upper bound
    height = float(np.sqrt(np.mean(upper_sq - np.sum((ring - centroid) ** 2, axis=1))))
    conformer = mol.GetConformer()
    conformer.SetAtomPosition(6, tuple(np.add(centroid, (0, 0, height - 1e-8))))
    ((detected,),) = rx.contacts(mol, observed=True, kinds=("CATPI",)).values()
    assert (detected.kind, detected.site_a, set(detected.site_b)) == ("CATPI", (6,), set(range(6)))
    assert all(
        lo < hi and np.linalg.norm(conformer.GetPositions()[6] - ring[i]) <= hi for (i, _), (lo, hi) in terms.items()
    )
    conformer.SetAtomPosition(6, tuple(np.add(centroid, (0, 0, height + 1e-4))))
    assert not rx.contacts(mol, observed=True, kinds=("CATPI",))


def test_contacts_probe_a_haptic_metal_without_moving_or_relabeling_it():
    """Use a haptic spectator, coordinate-free, while discovering an organic hydrogen bond."""
    metal = rx.isomers(FERROCENE_ONE_FACE)[0]
    partners = _mol("CO.CC(=O)C")
    mol = Chem.CombineMols(metal, partners)
    mol.RemoveAllConformers()
    count = metal.GetNumAtoms()
    for i, atom in enumerate(mol.GetAtoms(), 1):
        atom.SetAtomMapNum(i)
    before = mol.ToBinary(_ALL_PROPS)
    offered = rx.contacts(mol, kinds=["HB"])
    (donor, acceptor) = (count + 1, count + 4)
    (contact,) = {c for mode in offered.values() for c in mode if c.site_a == (donor,) and c.site_b == (acceptor,)}
    pair = rx.coembed(mol, mol, contacts=(contact,), n=1, seed=17, threads=1)
    assert pair.ids
    assert [atom.GetAtomMapNum() for atom in pair.reactant.mol.GetAtoms()] == list(range(1, mol.GetNumAtoms() + 1))
    assert mol.GetNumConformers() == 0
    assert mol.ToBinary(_ALL_PROPS) == before


def test_contacts_probe_handles_unenumerated_multi_isomer_haptic_complex():
    mol = rx.parse_smiles(f"{FERROCENE_ONE_FACE}.O")
    for atom in mol.GetAtoms():
        if atom.HasProp("atomNote"):
            atom.ClearProp("atomNote")
    mol.RemoveAllConformers()
    offered = rx.contacts(mol, kinds=("HB",))
    assert offered or not offered  # probe embeds cleanly without raising read_species ambiguity
    alkene = rx.parse_smiles("C1=C->[Pt+2]<-1(<-[Cl-])(<-[Br-])<-N.O")
    assert rx.contacts(alkene, kinds=("HB",))


def test_intramolecular_5_and_6_ring_locks_and_metal_nci_single_path():
    """Feasible 5-/6-ring intramolecular locks pass bounds gating, combine with HB, and share one path with metals."""
    btm = rx.parse_smiles("C=C([O-])N1CC[n+]2c1sc1ccccc12")
    btm_modes = rx.contacts(btm)
    assert list(btm_modes) == ["ChB:S8->O2"]
    assert btm_modes["ChB:S8->O2"][0].via == 9  # real C9-S8...O2 apex; wrong C7 apex and IONIC rejected
    btm_emb = rx.embed(btm, contacts="auto", n=1, seed=1, threads=1)
    assert len(btm_emb) == 1
    assert not btm_emb[0].unrelaxed

    # BTM enolate + morpholine: intramolecular 5-ring O...S lock combines with intermolecular morpholine N-H...O at #1.
    btm_morph = rx.parse_smiles("C=C([O-])N1CC[n+]2c1sc1ccccc12.C1COCCN1")
    bm_modes = rx.contacts(btm_morph)
    top_label = next(iter(bm_modes))
    assert "ChB" in top_label
    assert "HB" in top_label
    assert "->O2" in top_label
    assert "HB:N20->O2" in bm_modes  # pure intermolecular fallback retained cleanly inside max_modes
    assert "ChB:S8->O2" in bm_modes
    bm_emb = rx.embed(btm_morph, contacts={top_label: bm_modes[top_label]}, n=1, seed=1, threads=1)
    assert len(bm_emb) == 1
    assert not bm_emb[0].unrelaxed

    # Same small covalent ring (morpholine) produces no intramolecular boat-flip mode.
    assert rx.contacts(rx.parse_smiles("C1COCCN1")) == {}

    # Classic 5-/6-ring intramolecular H-bonds embed cleanly; 4-ring imidazole N-H...N is excluded.
    for smi in ("[NH3+]CCc1c[nH]cn1", "O=Cc1ccccc1O", "c1ccc([nH+]c1)-c1ccccn1"):
        mol = rx.parse_smiles(smi)
        found = rx.contacts(mol)
        assert len(found) == 1, smi
        ens = rx.embed(mol, contacts="auto", n=1, seed=1, threads=1)
        assert len(ens) == 1, smi
        assert not ens[0].unrelaxed, smi

    # Neutral BIMP resting catalyst finds 6-ring internal NH...N=P; with enone, pure intermolecular clamp stays present.
    bimp_neutral = rx.parse_smiles("CP(=NC[C@@H](NC(=S)Nc1ccccc1)C)(C)C")
    assert any(c.kind == "HB" for mode in rx.contacts(bimp_neutral).values() for c in mode)
    bimp_enone = rx.parse_smiles("CP(=NC[C@@H](NC(=S)Nc1ccccc1)C)(C)C.O=CC=Cc1ccccc1")
    enone_modes = rx.contacts(bimp_enone)
    o_idx = next(a.GetIdx() for a in bimp_enone.GetAtoms() if a.GetSymbol() == "O")
    assert any(f"->O{o_idx}" in lbl and "," in lbl for lbl in enone_modes)

    # Single path for metal isomers + NCI: rx.embed(rx.isomers(...), contacts="auto") handles both together.
    pd_isomers = rx.isomers("[NH2](c1ccccc1C=O)->[Pd+2](<-[Cl-])(<-[Cl-])<-[NH3]", geometry="SPL")
    pd_emb = rx.embed(pd_isomers, contacts="auto", n=1, seed=1, threads=1)
    assert len(pd_emb) == 2
    assert not pd_emb.errors
    assert all(not ens.unrelaxed and ens.tag == {"nci": "HB:N0->O8"} for ens in pd_emb)


def test_intramolecular_geometry_and_pair_aware_contacts():
    """Reject para-aromatic/interior sigma holes and metal CATLP/PnB; keep steering HBs with product=."""
    # Para-methoxy phenylphosphine has no feasible intra PnB; thiourea-phosphazene rejects interior C=S...N ChB.
    assert rx.contacts(rx.parse_smiles("COc1ccc(P(C)(C)=NC)cc1"), kinds=("PnB",)) == {}
    assert rx.contacts(rx.parse_smiles("CP(=NC[C@@H](NC(=S)Nc1ccccc1)C)(C)C"), kinds=("ChB",)) == {}

    # Metal-bound phosphines are not PnB donors, and haptic metallocenes are not CATLP donors; unbound [Na+] keeps it.
    pd_pme3 = rx.parse_smiles("C[P](C)(C)->[Pd+2](<-[Cl-])(<-[Cl-])<-[P](C)(C)C.O=C1CCc2ccccc21")
    assert rx.contacts(pd_pme3, kinds=("PnB",)) == {}
    ferrocene = rx.parse_smiles(f"{FERROCENE_ONE_FACE}.O=C1CCc2ccccc21")
    assert rx.contacts(ferrocene, kinds=("CATLP", "IONIC")) == {}
    na_modes = rx.contacts(rx.parse_smiles("[Na+].O=C1CCc2ccccc21"))
    assert any(c.kind == "CATLP" for mode in na_modes.values() for c in mode)

    # Pair-aware rx.contacts(..., product=): keeps intra ChB:S...O across aldol while dropping CATLP,
    # and keeps a steering inter->7-ring intra HB across morpholine addition to a spiro beta-lactone.
    enolate = "CC(C)[C@H]1C[n+]2c(sc3ccccc32)N(/C([O-])=C/c2ccccc2)[C@H]1c1ccccc1"
    dione = "CC1=NN(c2ccccc2)C(=O)C1=O"
    aldolate = "CC1=NN(c2ccccc2)C(=O)[C@@]1([O-])[C@H](C(=O)N1c2sc3ccccc3[n+]2C[C@H](C(C)C)[C@@H]1c1ccccc1)c1ccccc1"
    aldol_modes = rx.contacts(rx.parse_smiles(f"{enolate}.{dione}"), product=rx.parse_smiles(aldolate))
    assert list(aldol_modes) == ["ChB:S7->O16"]

    lactone = "CC1=NN(c2ccccc2)C(=O)[C@]12OC(=O)[C@@H]2c1ccccc1"
    adduct = "CC1=NN(c2ccccc2)C(=O)[C@]12O[C@@]([O-])([NH+]1CCOCC1)[C@@H]2c1ccccc1"
    add_modes = rx.contacts(rx.parse_smiles(f"C1COCCN1.{lactone}"), product=rx.parse_smiles(adduct))
    assert "HB:N5->O17" in add_modes

    with pytest.raises(ValueError, match="product="):
        rx.contacts(rx.parse_smiles("CO.N"), product=rx.parse_smiles("C[O-].[NH4+]"), modes=False)
