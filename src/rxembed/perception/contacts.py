"""Adapt xyzgraph candidates and observations, choose construction modes and compile their geometry restraints."""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from rxembed.engine.atom_mapping import in_reactant_order
from rxembed.engine.seeding import prepare, seed_conformers
from rxembed.geometry.bounds import Sampling, probe_conformer
from rxembed.geometry.constraints import canonical_key, is_index, resolve_core
from rxembed.graph import bound_metals, frag_map, haptic_sites
from rxembed.identity.arrangements import enumerate_isomers
from rxembed.identity.reading import IsomerRequest, requested_centre
from rxembed.identity.stereoisomers import StereoRequest
from rxembed.metal.centres import canonical_metal_graph
from rxembed.utils import atom_label, flat_graph, require_mol, with_conformers

if TYPE_CHECKING:
    from xyzgraph.nci import NCIAnalyzer

logger = logging.getLogger("rxembed")


def analyzer(mol: Chem.Mol) -> NCIAnalyzer:
    """Build an xyzgraph ``NCIAnalyzer`` from ``mol``, with bonds from its graph and positions from its conformer."""
    from xyzgraph.data_loader import DATA
    from xyzgraph.nci import NCIAnalyzer

    conf = mol.GetConformer()
    g = nx.Graph()
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        g.add_node(
            a.GetIdx(),
            symbol=a.GetSymbol(),
            position=(p.x, p.y, p.z),
            formal_charge=a.GetFormalCharge(),
        )
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        attributes = {
            "bond_order": 1.5 if b.GetIsAromatic() else b.GetBondTypeAsDouble(),
            "metal_coord": g.nodes[i]["symbol"] in DATA.metals or g.nodes[j]["symbol"] in DATA.metals,
        }
        if b.GetBondType() == Chem.BondType.DATIVE:
            attributes["dative_donor"] = i
        g.add_edge(i, j, **attributes)
    for i in g.nodes:
        g.nodes[i]["valence"] = sum(
            g[i][j]["bond_order"] for j in g.neighbors(i) if g.nodes[j]["symbol"] not in DATA.metals
        )
    # xyzgraph takes this list as the pi rings, so it holds aromatic rings only; SymmSSSR rewrites RingInfo, so a copy.
    rings = Chem.Mol(mol)
    g.graph["aromatic_rings"] = [
        tuple(map(int, r)) for r in Chem.GetSymmSSSR(rings) if all(rings.GetAtomWithIdx(i).GetIsAromatic() for i in r)
    ]
    return NCIAnalyzer(g)


@dataclass(frozen=True, slots=True, kw_only=True)
class ContactKind:
    """Define one contact kind: the xyzgraph detector types it reads and how an embed holds it.

    An atom row holds the anchor-acceptor distance `window` in Å, a ring row the anchor's `height` in Å over the ring
    centroid, and a row with neither has no hold. `via` names an H anchor, an R apex opposite a sigma hole, or none, and
    `orient` the preferred donor-H...acceptor or R-X...acceptor angle in degrees. These are seed biases, not detection
    criteria.
    """

    name: str
    reads: tuple[str, ...] = ()
    window: tuple[float, float] | None = None
    height: float | None = None
    orient: tuple[float, float] | None = None
    via: str | None = None


_CHB = ContactKind(
    name="ChB",
    reads=("chalcogen_bond",),
    window=(3.0, 3.6),
    orient=(155.0, 180.0),
    via="apex",
)

# one row per kind; each window or height is a seed bias, not a fit, and a pi stack is unholdable
KINDS = {
    k.name: k
    for k in [
        ContactKind(
            name="HB",
            reads=("hbond", "hbond_bifurcated", "salt_bridge"),
            window=(1.6, 2.2),
            orient=(140.0, 180.0),
            via="anchor",
        ),
        replace(_CHB, name="XB", reads=("halogen_bond",), window=(2.5, 3.1), orient=(160.0, 180.0)),
        _CHB,
        replace(_CHB, name="PnB", reads=("pnictogen_bond",)),
        ContactKind(name="IONIC", reads=("ionic",), window=(2.6, 3.8)),
        ContactKind(name="CATLP", reads=("cation_lp",), window=(2.6, 3.4)),
        ContactKind(name="CHPI", reads=("ch_pi",), height=3.0, via="anchor"),
        ContactKind(name="HBPI", reads=("hb_pi",), height=3.0, via="anchor"),
        ContactKind(name="CATPI", reads=("cation_pi",), height=3.5),
        ContactKind(name="ANPI", reads=("anion_pi",), height=3.5),
        ContactKind(name="HALPI", reads=("halogen_pi",), height=3.5),
        ContactKind(name="PIPI", reads=("pi_pi_parallel",)),
        ContactKind(name="PIPIT", reads=("pi_pi_t_shaped",)),
        ContactKind(name="PIPIRD", reads=("pi_pi_ring_domain",)),
        ContactKind(name="PIPIDD", reads=("pi_pi_domain_domain",)),
    ]
}
_ROW_OF = {read: kind.name for kind in KINDS.values() for read in kind.reads}  # detector type -> KINDS row


@dataclass(frozen=True, slots=True, kw_only=True)
class Contact:
    """Name one candidate, request or observed contact in the Mol's atom order.

    `kind` selects a `KINDS` row; `site_a` and `site_b` keep the native donor and acceptor roles. `via` names an H or R
    reference, None for none or an ordinary H still to be allocated. Measured geometry stays on xyzgraph's NCIData.
    """

    kind: str
    site_a: tuple[int, ...]
    site_b: tuple[int, ...]
    via: int | None = None


def _anchor(contact):
    """Return the contact's H when chosen, otherwise its donor atom."""
    return contact.via if KINDS[contact.kind].via == "anchor" and contact.via is not None else contact.site_a[0]


def _donor_key(contact):
    """Distinguish deferred donor-H capacity from concrete atom resources, including shared HB/HBPI hydrogens."""
    return (
        ("hydrogen", contact.site_a[0])
        if KINDS[contact.kind].via == "anchor" and contact.via is None
        else ("atom", _anchor(contact))
    )


def _label(mol, contact):
    """Name a contact by its kind, sites and optional reference: ``'HB:O3H9->N5'`` or ``'XB:Cl1[C0]->N2'``.

    References appended beyond the input Mol are H placed for observation.
    """
    a, b = (_site_label(mol, site) for site in (contact.site_a, contact.site_b))
    reference = ""
    if contact.via is not None:
        reference = atom_label(mol, contact.via) if contact.via < mol.GetNumAtoms() else f"H{contact.via}"
        if KINDS[contact.kind].via != "anchor":
            reference = f"[{reference}]"
    return f"{contact.kind}:{a}{reference}->{b}"


def _site_label(mol, site):
    """Name a site as every contact label does: its atom, ``'N7'``, or a ring's sorted atoms, ``'pi(5,6,7,8,9,10)'``."""
    return atom_label(mol, site[0]) if len(site) == 1 else f"pi({','.join(map(str, sorted(site)))})"


def _ordinary_hydrogens(mol, donor):
    """Return the neutral terminal hydrogens on a non-H nonmetal donor, in neighbour order.

    Metal, molecular, charged and bridging hydrogens are left out, and a reference a caller or detector named is never
    reassigned.
    """
    from xyzgraph.data_loader import DATA

    atom = mol.GetAtomWithIdx(donor)
    if atom.GetAtomicNum() == 1 or atom.GetSymbol() in DATA.metals:
        return ()
    return tuple(
        h.GetIdx()
        for h in atom.GetNeighbors()
        if h.GetAtomicNum() == 1 and h.GetDegree() == 1 and h.GetFormalCharge() == 0
    )


def _opposite_reference(contact, positions):
    """Rank native eligible references by how nearly opposite the acceptor they lie for a seed."""
    donor, acceptor = contact.site_a[0], contact.site_b[0]
    vr = positions[contact.via] - positions[donor]
    va = positions[acceptor] - positions[donor]
    return -float(vr @ va / (np.linalg.norm(vr) * np.linalg.norm(va) + 1e-9))


def _atom_over_ring(pos, atom, ring, d_centroid, max_centroid):
    """Return the distance windows to each ring atom that hold `atom` ``d_centroid`` above the ring centroid.

    The height becomes sqrt(d^2 + r^2), r the ring atom's distance from the centroid, with no centroid dummy.
    """
    c = pos[list(ring)].mean(0)
    d_centroid = min(d_centroid, max_centroid)
    out = {}
    for k in ring:
        radius_sq = float(np.linalg.norm(pos[k] - c)) ** 2
        dk = (d_centroid**2 + radius_sq) ** 0.5
        upper = min(round(dk + 0.3, 2), (max_centroid**2 + radius_sq) ** 0.5)
        out[canonical_key((atom, k))] = (round(dk - 0.3, 2), upper)
    return out


# One probe seed for every reader, never the embed's: `rx.contacts` lists the modes `contacts='auto'` embeds.
_PROBE_SEED = 0xC0FFEE


def _rough(mol):
    """Return `mol` with the one conformer contact discovery reads: its first, else a probe at `_PROBE_SEED`.

    The geometry decides the sigma-hole apex, the rings xyzgraph reads and the ring radii.
    A haptic face needs the embedding engine's centroid restraints, since its atomwise bonds overfill raw RDKit bounds.
    """
    if mol.GetNumConformers():
        return Chem.Mol(mol, False, mol.GetConformer().GetId())
    metals = bound_metals(mol)
    graph = Chem.Mol(mol) if metals else mol
    if metals:
        Chem.GetSymmSSSR(graph)
    haptic = any(
        len(site) > 1
        for metal in metals
        for site in haptic_sites(graph, (atom.GetIdx() for atom in graph.GetAtomWithIdx(metal).GetNeighbors()))
    )
    if haptic:
        sampling = Sampling(seed=_PROBE_SEED, threads=1)
        normalised = canonical_metal_graph(graph)
        stereo = StereoRequest.parse("free", one_species=True).on(normalised)
        request = IsomerRequest(stereo=stereo, center=requested_centre(normalised, None), pins=resolve_core(normalised))
        try:
            species = enumerate_isomers(normalised, request)[0]
            prepared = prepare(species, request.pins, params=sampling.params)
            seeds = seed_conformers(prepared.mol, prepared.cons, species, 1, sampling)
            work = with_conformers(mol, seeds.mol, seeds.ids) if seeds.ids else None
        except (IndexError, ValueError):
            work = probe_conformer(graph, _PROBE_SEED)
    else:
        work = probe_conformer(graph, _PROBE_SEED)
    if work is None:
        raise ValueError("could not embed a probe conformer to read contacts on; pass a Mol with a conformer")
    return work


def candidate_contacts(work, kinds):
    """Return native candidates in requested kind order, retaining every site and reference."""
    found = [
        Contact(kind=c.kind, site_a=c.site_a, site_b=c.site_b, via=c.aux_atoms[0] if c.aux_atoms else None)
        for c in analyzer(work).candidates()
    ]
    return tuple(c for name in kinds for c in found if c.kind == name)


_INTRA_RING_MIN = 5
_INTRA_RING_MAX = 6
_INTRA_HB_MAX = 7
_SMALL_COVALENT_RING = 6
_AROMATIC_SPAN = 3


def _intra_context(work):
    """Build bond graph, small rings, aromatic rings, metals and RDKit bounds matrix for intramolecular checks."""
    bonds = nx.Graph(
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in work.GetBonds() if b.GetBondType() != Chem.BondType.ZERO
    )
    copy = Chem.RWMol(work)
    metals = frozenset(bound_metals(copy))
    # Detach haptic metal bonds on the bounds copy so RDKit computes ligand bounds without haptic C++ failures.
    for metal in metals:
        neighbours = [atom.GetIdx() for atom in copy.GetAtomWithIdx(metal).GetNeighbors()]
        if any(len(site) > 1 for site in haptic_sites(copy, neighbours)):
            for nb in neighbours:
                copy.RemoveBond(metal, nb)
    bounds_mol = copy.GetMol()
    small_rings = tuple(frozenset(ring) for ring in Chem.GetSymmSSSR(bounds_mol) if len(ring) <= _SMALL_COVALENT_RING)
    aromatic_rings = tuple(ring for ring in small_rings if all(work.GetAtomWithIdx(i).GetIsAromatic() for i in ring))
    try:
        bm = rdDistGeom.GetMoleculeBoundsMatrix(bounds_mol)
    except RuntimeError:
        bm = None
    return bonds, small_rings, aromatic_rings, metals, bm


def _intramolecular_feasible(contact, row, ctx):
    """Return whether an intramolecular candidate forms a geometrically feasible directional pseudo-ring.

    Allows 5- to 7-membered organic hydrogen-bond rings and 5- to 6-membered sigma-hole rings, rejects pairs sharing
    a small covalent ring, paths routed through a metal centre, interior sigma-hole apexes, meta/para spans across
    one aromatic ring, and pairs failing RDKit's distance/angle bounds before mode enumeration.
    """
    bonds, small_rings, aromatic_rings, metals, bm = ctx
    if bm is None or not row.window or row.orient is None or len(contact.site_a) != 1 or len(contact.site_b) != 1:
        return False
    a, b = contact.site_a[0], contact.site_b[0]
    if any(a in ring and b in ring for ring in small_rings) or not nx.has_path(bonds, a, b):
        return False
    path = nx.shortest_path(bonds, a, b)
    ring_size = len(path) - 1 + (2 if row.via == "anchor" else 1)
    ring_max = _INTRA_HB_MAX if contact.kind == "HB" else _INTRA_RING_MAX
    if (
        not (_INTRA_RING_MIN <= ring_size <= ring_max)
        or metals.intersection(path)
        or (row.via == "apex" and contact.via in path)
        or any(len(ring.intersection(path)) >= _AROMATIC_SPAN for ring in aromatic_rings)
    ):
        return False
    lo, hi = row.window
    anchor = contact.via if row.via == "anchor" and contact.via is not None else a
    lb_ab, ub_ab = float(bm[max(anchor, b), min(anchor, b)]), float(bm[min(anchor, b), max(anchor, b)])
    if ub_ab < lo or (row.via != "anchor" and lb_ab > hi):
        return False
    if contact.via is None:
        return True
    other = a if row.via == "anchor" else contact.via
    d_oa = float(bm[max(other, anchor), min(other, anchor)])
    lb_ob, ub_ob = float(bm[max(other, b), min(other, b)]), float(bm[min(other, b), max(other, b)])
    r_ab = lo if row.via == "anchor" else max(lo, lb_ab)
    d_ob_min = math.sqrt(d_oa**2 + r_ab**2 - 2.0 * d_oa * r_ab * math.cos(math.radians(row.orient[0])))
    return ub_ob >= d_ob_min and (row.via != "anchor" or lb_ob <= d_oa + hi)


def _construction_contacts(work, kinds):
    """Choose inter-fragment and feasible directional intramolecular holds, hydrogen budgets and seed references.

    Haptic metal centres (e.g., metallocenes) are excluded from undirected CATLP/IONIC modes, and metal-bound
    ligands are not treated as sigma-hole donors. Automatic requests take the first native H-bond reference, with
    ordinary hydrogens allocated later and protected ones kept, and the most opposite feasible sigma-hole reference.
    The strongest style wins on each site pair, ties keeping the requested kind order.
    """
    pos, frag, metals = work.GetConformer().GetPositions(), frag_map(work), frozenset(bound_metals(work))
    haptic_metals = frozenset(
        m
        for m in metals
        if any(
            len(site) > 1 for site in haptic_sites(work, [nb.GetIdx() for nb in work.GetAtomWithIdx(m).GetNeighbors()])
        )
    )
    metal_donors = frozenset(nb.GetIdx() for m in metals for nb in work.GetAtomWithIdx(m).GetNeighbors())
    intra_ctx = None
    found = {}
    for candidate in candidate_contacts(work, kinds):
        contact = candidate
        row = KINDS[contact.kind]
        if not (row.window or row.height):
            continue
        if contact.kind in ("CATLP", "IONIC") and haptic_metals.intersection((*contact.site_a, *contact.site_b)):
            continue
        if row.via == "apex" and contact.site_a[0] in metal_donors:
            continue
        if len({frag[i] for i in (*contact.site_a, *contact.site_b)}) < 2:  # noqa: PLR2004
            if intra_ctx is None:
                intra_ctx = _intra_context(work)
            if not _intramolecular_feasible(contact, row, intra_ctx):
                continue
        ordinary = _ordinary_hydrogens(work, contact.site_a[0]) if row.via == "anchor" else ()
        if contact.via in ordinary:
            contact = replace(contact, via=None)
        donor = contact.site_a if contact.kind == "HB" else _donor_key(contact)
        key = (contact.kind, donor, contact.site_b)
        if key not in found or (
            row.via == "apex" and _opposite_reference(contact, pos) > _opposite_reference(found[key], pos)
        ):
            found[key] = contact
    pair = {c: frozenset((frozenset(c.site_a), frozenset(c.site_b))) for c in found.values()}  # in either direction
    preferred = {}
    for contact in sorted(found.values(), key=lambda c: -_STRENGTH.get(c.kind, 0)):
        preferred.setdefault(pair[contact], contact.kind)
    return tuple(c for c in found.values() if c.kind == preferred[pair[c]])


def observed_contacts(mol, conf_ids, *, interfragment=False):
    """Yield the native contacts each conformer makes, optionally only between fragments.

    xyzgraph reads each conformer against topology built once from the first, and nothing moves. Implicit hydrogens are
    placed on a copy. A dative bond joins its atoms into one fragment.
    """
    conf_ids = tuple(conf_ids)
    if not conf_ids:
        return
    mol = Chem.AddHs(mol, addCoords=True)
    frag = frag_map(mol)
    if interfragment and len(set(frag.values())) < 2:  # noqa: PLR2004 - two fragments make an inter-fragment contact
        yield from (() for _ in conf_ids)
        return
    an = analyzer(mol)
    for cid in conf_ids:
        found = {}
        for n in an.detect(mol.GetConformer(int(cid)).GetPositions()):
            contact = Contact(
                kind=_ROW_OF[n.type],
                site_a=n.site_a,
                site_b=n.site_b,
                via=int(n.aux_atoms[0]) if n.aux_atoms else None,
            )
            if not interfragment or len({frag[a] for a in (*contact.site_a, *contact.site_b)}) > 1:
                found[contact] = contact
        yield tuple(found.values())


# modes read atom kinds by default: ring contacts are soft, and a rough conformer shows spurious ones
_AUTO_KINDS = ("HB", "XB", "ChB", "PnB", "IONIC", "CATLP")
# a directional H-bond defines a structure; a bare ion pair (R4N+...Cl-) is strong but undirected
_STRENGTH = {"CATLP": 4, "HB": 4, "IONIC": 3, "XB": 3, "ChB": 2, "PnB": 2}
_COOPERATIVE_KINDS = frozenset({"HB", "XB"})  # directional intermolecular kinds that combine cleanly
# Bent contacts share an acceptor up to its bent cap; linear sigma holes aim along distinct free lone pairs.
_BIFURCATING = {"HB", "IONIC", "CATLP"}
_ACCEPTOR_CAP = 2  # bent contacts a neutral acceptor takes in a binding mode
_ANIONIC_CAP = 3  # bent contacts a 3+ lone-pair anion ([O-], [Cl-], [S-]) takes (e.g., moving H + bifurcated clamp)
MAX_MODES = 8  # binding modes kept by default, best first (`max_modes=`)
_HOLDABLE_KINDS = tuple(name for name, row in KINDS.items() if row.window or row.height)


def validate_max_modes(max_modes):
    """Refuse a `max_modes=` argument that is neither None nor a positive integer."""
    if max_modes is not None and (not is_index(max_modes) or max_modes < 1):
        raise ValueError(f"max_modes={max_modes!r}: give a positive integer or None")


def _resolve_reciprocal(sk):
    """Return `sk` once per choice of one direction of each reciprocal pair it grips.

    A-H...B with B-H...A cannot both hold in one pose, so each direction is its own binding mode; a larger H-bond ring
    passes unchanged.
    """
    reciprocal = [(c, o) for i, c in enumerate(sk) for o in sk[i + 1 :]]
    pairs = [(c, o) for c, o in reciprocal if (c.site_a, c.site_b) == (o.site_b, o.site_a)]
    if not pairs:
        return [sk]
    variants = [list(sk)]
    for c, o in pairs:
        nxt = []
        for v in variants:
            if c in v and o in v:
                nxt.append([x for x in v if x != o])
                nxt.append([x for x in v if x != c])
            else:
                nxt.append(v)
        variants = nxt
    return variants


def _acc_key(c):
    return ("atom", c.site_b[0]) if len(c.site_b) == 1 else ("ring", *c.site_b)


def _free_lone_pairs(mol, idx):
    """Return an atom's free lone-pair count derived from valence electrons, charge, radicals and bonds."""
    atom = mol.GetAtomWithIdx(idx)
    outer = Chem.GetPeriodicTable().GetNOuterElecs(atom.GetAtomicNum())
    valence = atom.GetTotalNumHs()
    for bond in atom.GetBonds():
        if bond.GetBondType() == Chem.BondType.DATIVE:
            if bond.GetBeginAtomIdx() == idx:
                valence += 2
        else:
            valence += bond.GetBondTypeAsDouble()
    return (outer - atom.GetFormalCharge() - atom.GetNumRadicalElectrons() - round(valence)) // 2


def _acceptor_caps(mol, key):
    """Return ``(bent_cap, sigma_cap)`` for acceptor `key`: lone-pair count for sigma holes, 3 on 3+ lp anions."""
    if key[0] != "atom":
        return (_ACCEPTOR_CAP, 1)
    pairs = _free_lone_pairs(mol, key[1])
    anionic = mol.GetAtomWithIdx(key[1]).GetFormalCharge() < 0
    bent_cap = min(_ANIONIC_CAP, max(_ACCEPTOR_CAP, pairs)) if anionic else _ACCEPTOR_CAP
    return (bent_cap, max(1, pairs))


def _accepts(c, count, caps):
    """Return whether the acceptor of `c` can take it: bent up to `bent_cap`, sigma holes up to free lone pairs.

    `count[acc]` is ``[#bent, #linear]`` already seated there. A sigma hole aims along a free lone pair, so
    bent contacts already seated (such as a reaction relay's H-bonds) reduce the remaining lone pairs.
    """
    key = _acc_key(c)
    bent, lin = count[key]
    bent_cap, sigma_cap = caps[key]
    return bent < bent_cap if c.kind in _BIFURCATING else bent + lin < sigma_cap


def _seat(c, count, delta):
    cls = 0 if c.kind in _BIFURCATING else 1
    count[_acc_key(c)][cls] += delta


_MAX_ASSIGNMENTS = 256  # a count bound on the enumeration, not a score bound: hitting it warns


def _can_saturate(contact, count, remaining, caps):
    """Return whether remaining donor groups could fill `contact`'s acceptor, counting each group once."""
    if not _accepts(contact, count, caps):
        return True
    key = _acc_key(contact)
    bent = contact.kind in _BIFURCATING
    possible = {key: list(count[key])}
    for _donor, options in remaining:
        if any(_acc_key(c) == key and (c.kind in _BIFURCATING) == bent for c in options):
            _seat(contact, possible, +1)
    return not _accepts(contact, possible, caps)


def _counts(seated=None):
    """Return a fresh ``{acceptor: [#bent, #linear]}`` count, starting from `seated`."""
    count = defaultdict(lambda: [0, 0])
    for key, value in (seated or {}).items():
        count[key] = list(value)
    return count


def _maximal_assignments(by_near, caps, seated=None):
    """Return every maximal donor-to-acceptor assignment of `by_near`, up to `_MAX_ASSIGNMENTS`.

    `by_near` is ``[(anchor, [contacts]), ...]``, each donor's mutually exclusive contacts. A donor is skipped only when
    every option is blocked, and a branch is pruned when the remaining donors cannot fill an acceptor. `seated` counts
    what each acceptor already takes, as `_accepts` reads it.
    """
    out = []
    truncated = False

    def bt(i, chosen, count, skipped):
        nonlocal truncated
        if len(out) >= _MAX_ASSIGNMENTS:
            truncated = True
            return
        if any(not _can_saturate(c, count, by_near[i:], caps) for c in skipped):
            return
        if i == len(by_near):
            out.append(list(chosen))
            return
        placeable = [c for c in by_near[i][1] if _accepts(c, count, caps)]
        if not placeable:
            bt(i + 1, chosen, count, skipped)
            return
        for c in placeable:
            _seat(c, count, +1)
            chosen.append(c)
            bt(i + 1, chosen, count, skipped)
            chosen.pop()
            _seat(c, count, -1)
        bt(i + 1, chosen, count, (*skipped, *placeable))

    bt(0, [], _counts(seated), ())
    if truncated:  # depth-first, so the kept assignments favour the first donors' first acceptors
        logger.warning(
            "contacts: stopped at %d assignments and may miss the best grip; see rx.contacts(mol, modes=False)",
            _MAX_ASSIGNMENTS,
        )
    return out


def _mode_score(mol, contacts):
    """Return a binding mode's sort key: strength, count, acceptor basicity and bifurcated clamps.

    Strong directional grips outrank weak incidental ones, and an anionic acceptor outranks a neutral one. xyzgraph
    offers no N whose lone pair a pi system spends (amide, aniline, pyrrole), so among neutral acceptors an N keeps its
    pair and outranks O, S and halides.
    """
    accs = defaultdict(int)
    for c in contacts:
        accs[_acc_key(c)] += 1
    return (
        sum(_STRENGTH.get(c.kind, 0) for c in contacts),  # strongest overall grip first
        len(contacts),  # then contact count
        sum(len(c.site_b) == 1 and mol.GetAtomWithIdx(c.site_b[0]).GetFormalCharge() < 0 for c in contacts),
        sum(len(c.site_b) == 1 and mol.GetAtomWithIdx(c.site_b[0]).GetAtomicNum() == 7 for c in contacts),  # noqa: PLR2004  nitrogen
        sum(1 for v in accs.values() if v > 1),  # then bifurcated clamps
    )


def _mode_label(mol, contacts):
    """Name a binding mode by its contacts, grouped by acceptor, as ``kinds:anchors->acceptor`` parts."""
    groups = defaultdict(list)
    for c in contacts:
        groups[_acc_key(c)].append(c)
    parts = []
    for ak, gs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        ks = "/".join(sorted({c.kind for c in gs}))
        donors = ",".join(
            atom_label(mol, c.site_a[0]) + (atom_label(mol, c.via) if c.via is not None and _anchor(c) == c.via else "")
            for c in gs
        )  # the donor atom, then its H once chosen, as one contact's label names it
        parts.append(f"{ks}:{donors}->{_site_label(mol, ak[1:])}")
    return " + ".join(parts)


@dataclass(frozen=True, slots=True)
class _Pair:
    """Hold what a reaction's pair fixes for the contacts around it, in the reactant's atom order.

    `moving` hydrogens change their heavy partner; `bonded` atom pairs are bonded in either endpoint or joined by a
    moving H's H-bond; `reactant_fragment` and `fragment` give each atom's fragment on reactant and product; `seated`
    counts the acceptor lone pairs a moving H's H-bond takes, the larger endpoint's; `changed` bonds, ``(i, j, side)``,
    are those only the reactant (0) or the product (1) has.
    """

    moving: frozenset
    bonded: frozenset
    product_bonds: frozenset
    reactant_fragment: dict
    fragment: dict
    seated: dict
    changed: tuple
    kept: frozenset | None = None


def _pair(mol, product):
    """Return the `_Pair` of `mol` and its `product`, which shares its atom order.

    At each end a moving H is H-bonded to the heavy atom it is bonded to at the other: the reactant's relay H...Y, and
    in the product the H...X it left, so each such acceptor has one lone pair less for a contact around it.
    """
    bonds = [
        {
            frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
            for b in m.GetBonds()
            if b.GetBondType() != Chem.BondType.ZERO
        }
        for m in (mol, product)
    ]
    partners = [defaultdict(set), defaultdict(set)]
    for side, found in enumerate(bonds):
        for i, j in map(tuple, found):
            partners[side][i].add(j)
            partners[side][j].add(i)
    hydrogens = (a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1)
    moving = frozenset(h for h in hydrogens if partners[0][h] != partners[1][h])
    usage = [Counter(), Counter()]
    relay = set()
    for h in moving:
        for side in (0, 1):
            for acceptor in partners[1 - side][h] - partners[side][h]:
                usage[side][acceptor] += 1
                relay |= {frozenset((acceptor, donor)) for donor in partners[side][h]}
    seated = {("atom", site): [max(usage[0][site], usage[1][site]), 0] for site in usage[0].keys() | usage[1].keys()}
    changed = tuple((*sorted(b), side) for side in (0, 1) for b in sorted(bonds[side] - bonds[1 - side], key=sorted))
    bonded = frozenset(bonds[0] | bonds[1] | relay)
    return _Pair(
        moving=moving,
        bonded=bonded,
        product_bonds=frozenset(bonds[1]),
        reactant_fragment=frag_map(mol),
        fragment=frag_map(product),
        seated=seated,
        changed=changed,
    )


def _kept_on_both(contact, pair, mol):
    """Return whether both endpoints of `pair` can hold `contact`: its H stays, its sites stay valid on both sides.

    An H the reaction moves is no contact's; a donor needs an ordinary H that stays; no contact repeats a bond of
    either endpoint or a moving H's own H-bond, or crosses fragments on one side only; any sigma-hole apex bond stays
    in the product; and the product keeps the contact as a valid candidate when `pair.kept` is supplied.
    """
    reference = () if contact.via is None else (contact.via,)
    same_r = pair.reactant_fragment[contact.site_a[0]] == pair.reactant_fragment[contact.site_b[0]]
    same_p = pair.fragment[contact.site_a[0]] == pair.fragment[contact.site_b[0]]
    blocked = (
        bool(pair.moving.intersection((*contact.site_a, *contact.site_b, *reference)))
        or (same_r != same_p and KINDS[contact.kind].orient is None)
        or any(frozenset((x, y)) in pair.bonded for x in (*contact.site_a, *reference) for y in contact.site_b)
        or (contact.via is not None and frozenset((contact.site_a[0], contact.via)) not in pair.product_bonds)
        or (pair.kept is not None and (contact.kind, contact.site_a, contact.site_b) not in pair.kept)
    )
    if blocked:
        return False
    if KINDS[contact.kind].via == "anchor" and contact.via is None:
        return bool(set(_ordinary_hydrogens(mol, contact.site_a[0])) - pair.moving)
    return True


_PAIR_MARK = 3 * len(KINDS) + 1  # isotopes past every contact role, one per endpoint that alone has a bond


def _symmetry_key(mol, contacts, changed=()):
    """Return the canonical SMILES of `mol`'s `flat_graph` with each contact drawn in as dummy atoms.

    Modes a graph symmetry maps onto each other share it, the drawn Lewis form aside: an H-bond to either O of a
    carboxylate is one mode. `changed` bonds, ``(i, j, side)``, the bonds of a reaction's pair that only the reactant
    (side 0) or only the product (side 1) has, are drawn in too, so atoms alike in `mol` but not in the pair differ.
    """
    rw = Chem.RWMol(flat_graph(mol))
    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(0)
    for i, j, side in changed:
        dummy = rw.AddAtom(Chem.Atom(0))
        rw.GetAtomWithIdx(dummy).SetIsotope(_PAIR_MARK + side)
        rw.AddBond(dummy, i, Chem.BondType.SINGLE)
        rw.AddBond(dummy, j, Chem.BondType.SINGLE)
    for c in contacts:
        role = 3 * list(KINDS).index(c.kind) + 1  # an isotope per kind and end: donor, acceptor, reference
        ends = []
        for offset, atoms in enumerate((c.site_a, c.site_b, () if c.via is None else (c.via,))):
            dummy = rw.AddAtom(Chem.Atom(0))
            rw.GetAtomWithIdx(dummy).SetIsotope(role + offset)
            for atom in atoms:
                rw.AddBond(dummy, atom, Chem.BondType.SINGLE)
            ends.append(dummy)
        rw.AddBond(ends[0], ends[1], Chem.BondType.SINGLE)
        rw.AddBond(ends[0], ends[2], Chem.BondType.SINGLE)
    rw.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(rw)
    return Chem.MolToSmiles(rw)


def _collect_pool(pool, caps, seated, work, changed, unique):
    """Enumerate maximal grips from `pool`, resolve reciprocals, and record symmetry-distinct modes into `unique`."""
    by_near = {}
    for c in pool:
        by_near.setdefault(_donor_key(c), []).append(c)
    for skeleton in _maximal_assignments(list(by_near.items()), caps, seated) if by_near else ():
        for choice in _resolve_reciprocal(skeleton):
            if choice:
                unique.setdefault(_symmetry_key(work, choice, changed), choice)


def _cooperative_pool(cands, frag, *, explicit_kinds=False):
    """Return contacts that combine cleanly: HB+XB (or explicit non-IONIC kinds) plus 5-/6-ring intra locks."""
    allowed = {c.kind for c in cands} - {"IONIC"} if explicit_kinds else _COOPERATIVE_KINDS
    return [c for c in cands if c.kind in allowed or (frag[c.site_a[0]] == frag[c.site_b[0]] and c.kind != "IONIC")]


def auto_binding_modes(work, kinds=_AUTO_KINDS, *, pair=None, max_modes=MAX_MODES, explicit_kinds=False):
    """Return up to `max_modes` binding modes on `work` (all when None), best first, as ``{label: mode}``.

    Builds pure single-kind grips (inter- and intra-fragment apart so an internal lock never starves substrate binding)
    and one cooperative mixed-kind grip combining HB+XB (or explicitly requested non-IONIC kinds) with feasible
    5-/6-ring intramolecular locks. Modes deduplicate by symmetry and rank strictly by `_mode_score`. For a reaction's
    `pair` every contact stays valid on both endpoints (`_kept_on_both`), relay lone pairs are reserved, and symmetry
    marks changed bonds.
    """
    validate_max_modes(max_modes)
    cands = [c for c in _construction_contacts(work, kinds) if pair is None or _kept_on_both(c, pair, work)]
    caps = {acc: _acceptor_caps(work, acc) for acc in {_acc_key(c) for c in cands}}
    seated, changed = (None, ()) if pair is None else (pair.seated, pair.changed)
    frag = frag_map(work)
    inter = [c for c in cands if frag[c.site_a[0]] != frag[c.site_b[0]]]
    intra = [c for c in cands if frag[c.site_a[0]] == frag[c.site_b[0]]]
    unique: dict[str, list[Contact]] = {}
    for group in (inter, intra):
        for kind in dict.fromkeys(kinds):
            if subset := [c for c in group if c.kind == kind]:
                _collect_pool(subset, caps, seated, work, changed, unique)
    joint = _cooperative_pool(cands, frag, explicit_kinds=explicit_kinds)
    if len({c.kind for c in joint}) > 1 or (inter and intra):
        _collect_pool(joint, caps, seated, work, changed, unique)
    ranked = sorted(unique.values(), key=partial(_mode_score, work), reverse=True)
    kept = ranked if max_modes is None else ranked[:max_modes]
    return {_mode_label(work, mode): tuple(mode) for mode in kept}


def _pair_with_kept(mol, product, kinds):
    """Build `_Pair` for `mol` and `product` (in `mol`'s atom order), recording contacts valid on `product`."""
    pair = _pair(mol, product)
    product_work = _rough(product)
    kept = frozenset((c.kind, c.site_a, c.site_b) for c in _construction_contacts(product_work, kinds))
    return replace(pair, kept=kept)


def contacts(mol, *, modes=True, kinds=None, observed=False, conf_id=-1, max_modes=MAX_MODES, product=None):
    """Return labelled tuples of non-covalent contacts of `mol`, to pass to ``embed(contacts=)``.

    ``observed=True`` reads conformer `conf_id` without moving it, and ``modes=False`` lists the candidates; both give
    one-contact tuples. Otherwise the result is the binding modes (inter-fragment and feasible directional
    intramolecular), read on the first conformer or a probe, at most `max_modes` (all when None), best first. When
    `product` is given, modes keep only contacts valid on both endpoints, reserving moving-hydrogen acceptors and
    blocking moving hydrogens. `kinds` selects `KINDS` rows: directional and ionic kinds for modes by default, every
    row otherwise. Hydrogens are added on a copy, heavy-atom indices kept. Pass the whole result to embed every mode,
    or one value.
    """
    mol = require_mol(mol, "rx.contacts", geometry=observed)
    validate_max_modes(max_modes)
    if product is not None and (observed or not modes):
        raise ValueError("product= applies to binding modes; omit observed=True and modes=False")
    chosen = tuple(KINDS) if kinds is None else (kinds,) if isinstance(kinds, str) else tuple(kinds)
    if unknown := [name for name in chosen if name not in KINDS]:
        raise ValueError(f"unknown contact kind(s) {unknown}; choose from {list(KINDS)}")
    if observed:
        return {_label(mol, c): (c,) for c in next(observed_contacts(mol, [conf_id])) if c.kind in chosen}
    mol = Chem.AddHs(mol, addCoords=bool(mol.GetNumConformers()))
    work = _rough(mol)
    if modes:
        mode_kinds = _AUTO_KINDS if kinds is None else chosen
        pair = None
        if product is not None:
            partner = Chem.AddHs(require_mol(product, "rx.contacts"), addCoords=bool(product.GetNumConformers()))
            pair = _pair_with_kept(mol, in_reactant_order(mol, partner), mode_kinds)
        return auto_binding_modes(
            work,
            kinds=mode_kinds,
            pair=pair,
            max_modes=max_modes,
            explicit_kinds=kinds is not None,
        )
    return {_label(work, contact): (contact,) for contact in candidate_contacts(work, chosen)}


def parse_contacts(contacts):
    """Return a ``contacts=`` request parsed once: None, 'auto', kind names, 'input', one mode, or ``{label: mode}``.

    A mode is one `Contact` or a sequence of them, held together; each must be of a kind with a hold. The labelled
    modes `rx.contacts` returns, or any subset of them, give one result per mode, as 'auto' does. A `KINDS` name
    (``"HB"``) or sequence of them (``["HB", "ChB"]``) asks for 'auto' built from those kinds only.
    """
    if contacts is None or (isinstance(contacts, str) and contacts in ("auto", "input")):
        return contacts
    if isinstance(contacts, str) and contacts in KINDS:
        contacts = (contacts,)
    if isinstance(contacts, (tuple, list)) and contacts and all(isinstance(name, str) for name in contacts):
        if unknown := [name for name in contacts if name not in KINDS]:
            raise ValueError(f"contacts= names unknown contact kind(s) {unknown}; choose from {list(KINDS)}")
        if unheld := [name for name in contacts if name not in _HOLDABLE_KINDS]:
            raise ValueError(f"contacts= cannot hold kind(s) {unheld}; choose from {list(_HOLDABLE_KINDS)}")
        return tuple(contacts)
    if isinstance(contacts, dict):
        if not all(isinstance(label, str) for label in contacts):
            raise TypeError(
                "contacts= takes modes labelled as rx.contacts labels them; a {(i, j): (lo, hi)} window goes to "
                "constrain="
            )
        return {label: _held_mode(mode) for label, mode in contacts.items()}
    return _held_mode(contacts) or None


def _held_mode(mode):
    """Return one ``contacts=`` mode as a tuple of Contacts, refusing anything else or a kind with no hold."""
    held = (mode,) if isinstance(mode, (Contact, dict, str)) else tuple(mode)
    if not all(isinstance(c, Contact) for c in held):
        raise TypeError("contacts= takes 'auto', 'input', kind names, or rx.contacts' modes or one of them")
    rows = [(c, KINDS.get(c.kind)) for c in held]
    if unheld := sorted(
        {
            c.kind
            for c, row in rows
            if not (
                row
                and (row.window or row.height)
                and ((c.via is None) == (row.via is None) or row.via == "anchor" or row.name == "HALPI")
            )
        }
    ):
        raise ValueError(
            f"contacts= cannot hold this {'/'.join(unheld)} contact; it holds a Contact as rx.contacts gives it, of "
            f"a kind in {list(_HOLDABLE_KINDS)}"
        )
    return held


def automatic(contacts):
    """Return the kinds a parsed ``contacts=`` builds its modes from, 'auto' or kind names, else None."""
    if contacts == "auto":
        return _AUTO_KINDS
    if isinstance(contacts, tuple) and contacts and all(isinstance(name, str) for name in contacts):
        return contacts
    return None


def contact_modes(disc, contacts, *, product=None, max_modes=MAX_MODES):
    """Return ``{mode label: terms}`` for `disc` under a parsed ``contacts=``.

    'input' gives the one mode of the directional and ionic contacts (`_AUTO_KINDS`) between fragments that the first
    conformer makes, and names the pi contacts it leaves; 'auto' or kind names give up to `max_modes`
    `auto_binding_modes` modes, given modes each under its label, one given mode under the label its contacts write,
    and none one mode labelled None. With a reaction's `product`, in `disc`'s atom order, the automatic modes are the
    pair's (`_pair`): contacts both endpoints keep beside the reaction, its moving hydrogens never allocated, then the
    pair with no contact as the last mode, labelled None.
    """
    validate_max_modes(max_modes)
    if contacts == "input":
        if not disc.GetNumConformers():
            raise ValueError("contacts='input' holds the contacts an input geometry makes; pass an .xyz or use 'auto'")
        observed = next(observed_contacts(disc, [-1], interfragment=True))
        mode = tuple(c for c in observed if c.kind in _AUTO_KINDS)
        if left := sorted({_label(disc, c) for c in observed if c.kind not in _AUTO_KINDS}):
            hint = "pass one from rx.contacts(observed=True) to hold it"
            logger.info("contacts='input' leaves %s; %s", ", ".join(left), hint)
        if not mode:
            logger.info("contacts='input': the input geometry makes no NCI contact -> plain embed")
        return {_mode_label(disc, mode): contact_terms(mode, disc)} if mode else {None: None}
    if isinstance(contacts, dict):
        return {label: contact_terms(mode, disc) for label, mode in contacts.items()} or {None: None}
    if (kinds := automatic(contacts)) is None:
        return {None: None} if contacts is None else {_mode_label(disc, contacts): contact_terms(contacts, disc)}
    try:
        work = _rough(disc)
        pair = None if product is None else _pair_with_kept(disc, product, kinds)
        modes = auto_binding_modes(work, kinds, pair=pair, max_modes=max_modes, explicit_kinds=contacts != "auto")
    except (RuntimeError, ValueError, nx.NetworkXException) as err:  # RDKit's probe embed and the contact reading
        raise ValueError(
            f"contacts='auto' found no binding modes ({type(err).__name__}: {err}); give a geometry or contacts= "
            "explicitly"
        ) from err
    if not modes:
        logger.info("contacts='auto': no NCI binding mode detected -> plain embed")
        return {None: None}
    logger.info("contacts='auto': %d binding modes", len(modes))
    blocked = frozenset() if pair is None else pair.moving
    found = {label: contact_terms(mode, work, blocked) for label, mode in modes.items()}
    return found if pair is None else {**found, None: None}


def contact_terms(contacts, mol, blocked=frozenset()):
    """Return the windows that hold `contacts` on `mol` as one ``{key: window}`` dict, or None.

    Explicit H references and `blocked` hydrogens are reserved first; each other request takes its donor's first free
    ordinary H, identical requests spending one. An atom contact is held as the anchor-acceptor `window` plus, for a
    directional row, the `orient` angle; a ring contact as one distance per ring atom that holds the anchor at its
    `height` over the centroid, with radii from the conformer or a probe. Each height, and each window but HB's, ends
    at xyzgraph's cutoff for that candidate, past which it is never detected (an HB window holds H...A, and xyzgraph
    screens D...A); relaxation can still move a contact out of detection.
    """
    from xyzgraph.nci import NCICandidate

    contacts = tuple(dict.fromkeys(contacts))
    reserved = set(blocked) | {c.via for c in contacts if KINDS[c.kind].via == "anchor" and c.via is not None}
    work = _rough(mol)
    nci, pos = analyzer(work), work.GetConformer().GetPositions()
    terms = {}
    for contact in contacts:
        kind, anchor = KINDS[contact.kind], _anchor(contact)
        if kind.via == "anchor" and contact.via is None:
            ordinary = _ordinary_hydrogens(mol, contact.site_a[0])
            anchor = next((h for h in ordinary if h not in reserved), None)
            if anchor is None or anchor in reserved:
                raise ValueError(
                    f"contacts= has no free ordinary H on {atom_label(mol, contact.site_a[0])}; "
                    "request fewer contacts or name an explicit via H to share it"
                )
            reserved.add(anchor)
        cutoff = nci.cutoff(NCICandidate(kind=contact.kind, site_a=contact.site_a, site_b=contact.site_b))
        if kind.window is None:  # a ring row
            terms.update(_atom_over_ring(pos, anchor, contact.site_b, kind.height, cutoff))
            continue
        (lo, hi), acceptor = kind.window, contact.site_b[0]
        terms[canonical_key((anchor, acceptor))] = (lo, hi if kind.name == "HB" else min(hi, cutoff))
        if kind.orient:  # hold it linear
            terms[(contact.via if kind.via == "apex" else contact.site_a[0], anchor, acceptor)] = kind.orient
    return terms or None
