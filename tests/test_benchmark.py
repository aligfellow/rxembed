"""Check benchmark cohort selection, symmetry matching and coordination-core membership."""

import csv

import numpy as np
import pytest
from benchmark import run
from benchmark.run import core_rmsd
from rdkit import Chem


def test_explicit_tmqmg_ids_replay_outside_the_automatic_sampling_scope(tmp_path, monkeypatch):
    (tmp_path / "xyz").mkdir()
    (tmp_path / "tmQMg_properties_and_targets.csv").write_text("id,charge,smiles\nEXPLICIT,0,\nIRRELEVANT,,\n")
    monkeypatch.setenv("RXEMBED_TMQMG_DIR", str(tmp_path))
    monkeypatch.setattr(run, "_run_one", lambda *_args: {"status": "pass", "stage": "", "metal": ""})
    out = tmp_path / "replay.csv"

    assert run.main(["tmqmg", "--only", "EXPLICIT", "--out", str(out)]) == 0
    with out.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    assert [row["id"] for row in rows] == ["EXPLICIT"]


def test_failed_round_trips_retain_the_input_ligand_classes(tmp_path, monkeypatch):
    (tmp_path / "xyz").mkdir()
    (tmp_path / "tmQMg_properties_and_targets.csv").write_text("id,charge,smiles\nEXPLICIT,0,\n")
    monkeypatch.setenv("RXEMBED_TMQMG_DIR", str(tmp_path))
    mol = _positioned("N->[Pd+2](<-[Cl-])(<-[Cl-])<-N")
    monkeypatch.setattr(run.rx, "read_xyz", lambda *_args, **_kwargs: mol)
    monkeypatch.setattr(run.rx, "cxsmiles", lambda *_args: "unused")

    def refuse(*_args, **_kwargs):
        raise ValueError("test refusal")

    monkeypatch.setattr(run.rx, "embed", refuse)
    out = tmp_path / "failed.csv"
    assert run.main(["tmqmg", "--only", "EXPLICIT", "--out", str(out)]) == 0
    with out.open() as stream:
        (row,) = csv.DictReader(line for line in stream if not line.startswith("#"))
    assert (row["status"], row["stage"], row["kappa"], row["eta"]) == ("fail", "embed", "1", "")


def _positioned(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetPositions(np.random.default_rng(2).normal(size=(mol.GetNumAtoms(), 3)))
    mol.AddConformer(conf)
    return mol


def test_core_rmsd_ignores_routine_hydrogen_permutations():
    """Keep the core RMSD zero when exchanging equivalent Cl donors."""
    ref = _positioned("CC(C)(C)N->[Pd+2](<-[Cl-])(<-[Cl-])<-NC(C)(C)C")
    mol = Chem.Mol(ref)
    a, b = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "Cl"]
    conf = mol.GetConformer()
    left, right = conf.GetAtomPosition(a), conf.GetAtomPosition(b)
    conf.SetAtomPosition(a, right)
    conf.SetAtomPosition(b, left)

    assert core_rmsd(ref, mol) == pytest.approx(0, abs=1e-6)


def test_core_rmsd_reports_unknown_when_peripheral_symmetry_exhausts_the_search():
    """Avoid a precise nonzero score when the mapping search ends inside peripheral methyl permutations."""
    ref = _positioned("CC(C)(C)N->[Pd+2](<-[Cl-])(<-[Cl-])<-N(C(C)(C)C)C(C)(C)C")
    mol = Chem.Mol(ref)
    metal = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "Pd")
    conf = mol.GetConformer()
    position = conf.GetAtomPosition(metal)
    position.x += 0.5
    conf.SetAtomPosition(metal, position)

    assert np.isnan(core_rmsd(ref, mol))


@pytest.mark.parametrize("donor", ["[H-]", "[H]C"])
def test_core_rmsd_measures_a_coordinating_hydrogen(donor):
    """Include hydride and agostic H positions in the measured core."""
    ref = _positioned(f"N->[Pd+2](<-[Cl-])(<-[Cl-])<-{donor}")
    mol = Chem.Mol(ref)
    h = next(
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 1 and any(n.GetSymbol() == "Pd" for n in atom.GetNeighbors())
    )
    conf = mol.GetConformer()
    position = conf.GetAtomPosition(h)
    position.x += 2
    conf.SetAtomPosition(h, position)

    measured = core_rmsd(ref, mol)
    assert np.isfinite(measured)
    assert measured != pytest.approx(0, abs=1e-6)
