# Metal round-trip benchmark

Read each structure's XYZ, write it as a CX SMILES, and embed that CX string fresh; it passes when the
freshly embedded structure's own CX matches the input's. Each results CSV row also carries timing, core
RMSD, the metal, and kappa/eta denticity; see `run.py`'s `FIELDS` for the exact columns.
Blank core RMSDs are unavailable measurements, including searches that exhaust the symmetry cap.
Ligand-class plots count rows whose input descriptors can be read, including failed round trips; unavailable
descriptors stay blank.

## Commands

```sh
just bench                   # the 100 shipped fixtures, compared against baseline.csv
just bench tmqmg --size N    # a MaxMin-diverse sample of a local tmQMg clone (RXEMBED_TMQMG_DIR)
just bench tmqmg --only ID1 ID2  # replay explicit IDs, including rows outside the automatic sampling scope
just bench-plot              # regenerate benchmark/figures/*.png from a results CSV
just test                   # library and benchmark scorer tests
```

To accept a measured change, copy the new results CSV over `benchmark/baseline.csv`.

## tmQMg sample

`_in_scope` keeps a row only when its SMILES parses and it carries no carborane-like cage (>=5 B, any
C). The sample itself is RDKit's MaxMin diversity picker over a metal/donor/ligand fingerprint, at a
fixed seed, seeded by one typical structure per metal; it never selects on pass/fail.
Explicit `--only` IDs use the full property table, so missing SMILES metadata does not prevent replaying an XYZ.

The 2026-11-30 run used rxembed 0.2.1 with the stereo-preservation fix (`c9abd0b`), RDKit 2026.09.1 and
xyzgraph 1.7.3, against tmQMg revision `e1dc988`:

| cohort | pass | fail | timeout |
|---|---:|---:|---:|
| shipped fixtures (100) | 100 | 0 | 0 |
| MaxMin-diverse tmQMg sample (1,000 of 73,122 in scope) | 972 | 27 | 1 |

The sample failures were 18 at embedding, five at final CX matching, three at CX writing and one at input perception.
The separate timeout exhausted all three attempts. Each row tries seeds 42, 7 and 1234 in order, stopping at the
first pass, with one thread and a 10-second limit per attempt. Inputs use xyzgraph connectivity and xyz2mol bond
orders. The tmQMg XYZ files are already GFN2-optimized; this benchmark runs no xTB calculations. It measures CX
round trips from those geometries, so comparison with MeCoBi's CSD references requires the same input geometries.

Regenerate the measurements and figures with:

```sh
just bench --out benchmark/results/fixtures-current.csv
just bench tmqmg --size 1000 --out benchmark/results/tmqmg-diverse-1000.csv
uv run python benchmark/plot.py benchmark/results/fixtures-current.csv
uv run python benchmark/plot.py benchmark/results/tmqmg-diverse-1000.csv
```

## Figures

Each pair is the fixtures result then the tmQMg sample:

Every figure stacks fail (maroon) on top of pass (teal); fail covers a failure at any stage, and a
timeout.

![fixtures time](figures/fixtures_time.png) ![tmQMg sample time](figures/tmqmg_time.png)
Seconds per structure.

![fixtures by metal](figures/fixtures_by_metal.png) ![tmQMg sample by metal](figures/tmqmg_by_metal.png)
Counts per metal.

![fixtures core RMSD](figures/fixtures_core_rmsd.png) ![tmQMg sample core RMSD](figures/tmqmg_core_rmsd.png)
Metal-core RMSD between the input and the fresh embed.

![fixtures by class](figures/fixtures_by_class.png) ![tmQMg sample by class](figures/tmqmg_by_class.png)
Pass rate by stereo kind, denticity (kappa) and hapticity (eta) class.

![tmQMg sample coverage](figures/tmqmg_coverage.png)
The sample's fingerprint coverage against the full in-scope tmQMg population (grey, counts only); the
sample bar beside it stacks fail on pass by the same category.

## Fixtures and licences

`fixtures.csv` + `fixtures/*.xyz` are the local, tracked cohort:

| origin | fixtures | source | licence |
|---|---|---|---|
| tmQMg | 65 | github.com/hkneiding/tmQMg | MIT, (c) 2024 Hannes Kneiding |
| OIN | 34 | github.com/tjmustard/OIN-SMILES | MIT, (c) 2025 Thomas J. L. Mustard |
| rxembed | 1 | Mn/Fe hydride example (MnH) | Project MIT licence in `LICENSE` |

The COD stereo roundtrip in `tests/identity/test_smiles_io.py` uses tmQMg refcode CIKCUY under the tmQMg MIT
licence in `LICENSES.md`. The mirror-equivalent eta2 face regression there uses tmQMg refcode MEWCIA.
The resonance-stereo graph in `tests/metal/test_centres.py` uses tmQMg refcode JAYGAU under the same licence.
The C3-TACN cobalt graph in `tests/metal_fixtures.py` and `examples/07_metal.ipynb` is a hand-built regression.
