# PyFACS 0.3.1

PyFACS is a local Streamlit app for exploring prepared flow cytometry files. It
uses FlowKit to read FCS and Scanpy for PCA, neighbours, Leiden and UMAP.
Verify compensation, spectral unmixing, gating and upstream QC before import.
The app reads the stored event values and applies an arcsinh transform.

## Installation

Use Python 3.10–3.12 and this source checkout. The first install needs an
internet connection. Run `RUN_pyfacs.bat` on Windows, `RUN_pyfacs.command`
on macOS or `./run_pyfacs.sh` on Linux. The launcher installs into `.venv`
and refreshes an older PyFACS environment on the first 0.3.1 launch.
For a new environment the launcher tries the supported Python on PATH
first (`python` on Windows, `python3` on macOS and Linux), then versioned
interpreters from 3.12 down to 3.10.

For manual setup, run these commands from the repository root. On Windows
activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or
`.venv\Scripts\activate.bat` in cmd.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS or Linux
python -m pip install --upgrade pip
python -m pip install -c constraints.txt -e .
pyfacs --version
pyfacs
```

Open http://localhost:8501. Use `pyfacs --server.port 8502` for another port
and Ctrl+C to stop. The launcher sets BLAS, OpenMP and Numba to one thread.
Keep the installed versions with each analysis. The constraints file pins the
main scientific stack, and the run log captures the full environment.

## Load files and check the experiment

1. Choose a local data folder or upload FCS files. Files must have distinct
   names and consistent detector panels. Use the metadata folder field to
   select the directory containing optional CSVs.
2. Check `sample.details.csv`. Match each `FileName` with or without the FCS
   extension. Supply `SampleID`, `DonorID`, `Group`, `Batch` and optionally
   `ExpectedCellCount`. The aliases `Sample`, `Donor` and `Cells per sample`
   are accepted. Review unmatched rows and count discrepancies. Missing
   identities stay empty. Supply missing values in the editable table.
3. Review the detector table. An optional `*MARKERS*.csv` with `Channel` and
   `Marker` overrides embedded labels. The app checks the metadata folder
   first, then the data folder. For uploads, use **Marker CSV folder** to
   specify a separate map folder when needed. This explicit choice takes
   precedence over the metadata folder. Only the `Comp-` and `FJComp-` prefixes
   are ignored for matching. Resolve duplicate labels, conflicting detector
   maps or inconsistent panels before running. The initial selection omits
   FSC, SSC, Time and Event Length. Select at least two finite markers.

## Choose settings and run

- **Cofactor**. Enter a positive value or explicitly accept a suggestion.
  Compare the transformed distributions with your protocol. The suggestion
  maximizes a two-group separation score across markers on up to 20,000
  events with seed 42. Even a single peak can split. This score cannot
  establish a biological threshold or choose the most valid clustering.
- **Fast**. A seeded preview reserves one event per file then allocates
  the remaining capacity proportionally. The default cap is 100,000 events.
  Both modes load the full input in memory.
- **Solid**. Analyze every event. Record the seed (default 42), marker order,
  cofactor and Leiden resolution (default 0.3). The app uses up to 20 PCs
  and 15 neighbours. Repeatability depends on the software and platform.
- **Clusters**. Size merging defaults to 0%. If enabled, small clusters
  join the nearest sufficiently large cluster by marker medians. Original
  IDs remain available. A signature lists up to three markers with median
  z-score above 1 across clusters. “High” describes relative expression.
  Matching signatures leave cluster IDs distinct.
- **Correction**. Start with `None`. Review batch and group counts. A single
  batch skips correction. Incomplete or rank-deficient designs block
  self-alignment. An imbalance warning calls for review even at full rank.
  Harmony changes PCs only. Experimental QuantileCytoNorm uses MiniBatchKMeans
  and piecewise linear quantile mapping. It differs from R CytoNorm.
  Designate shared controls in every batch to freeze mappings on those files
  (up to 200,000 training events). Otherwise training uses analyzed events
  subject to the same cap and assumes comparable population composition.
  Reference alignment cannot resolve confounding in the study design.

Choose **Run analysis**. Inspect same-batch neighbour fractions against the
random mixing expectation on the same sample of up to 6,000 events. Marker
EMD uses up to 20,000 events. Only marker correction produces post-EMD.
Better mixing alone cannot show whether group differences were preserved.

## Save and interpret the results

Select **Save full bundle to folder** and choose a new directory. Treat
exports as sensitive because they include sample identities and file names.

| Location | Contents |
|---|---|
| `0_Project/` | Input sizes and SHA-256 hashes, edited metadata, detector mapping, software versions |
| `1_Prep/` | Input and analyzed counts per file, cofactor scores, distributions, available pre-EMD |
| `2_Alignment/` | Batch QC, UMAPs and applicable mapping audit and post-EMD |
| `3_Clustering/` | Event assignments, crosswalk, counts, proportions, medians, signatures, donor coverage and PNGs |
| `analysis_log.json` | Settings and hash, requested and applied correction, design status and QC. Written last |

Join `Cell_assignments.csv.gz` to the original events using `FileName` and
zero-based `EventIndex`. File percentages use analyzed events within each file.
Cluster frequencies use all analyzed events. Largest donor share uses the
cluster total. Unknown donors suppress donor summaries. Reference files
remain in the analysis and have a `Reference` flag. UMAP plots display at
most 50,000 events. Use independent biological units for downstream inference.

## Compare saved analyses

Choose **Compare analyses** in the sidebar and enter two or more distinct
local result folders, one per line. Each must contain a complete PyFACS
0.2 or 0.3 export with the same original FCS names and SHA-256 digests.
Choose **Load and verify**. Changing paths requires another load. If files
change at an existing path, reload before exporting.

- **Overview** shows settings and all pairs. Solid runs must match every
  event. Fast runs use their intersection, with both original totals shown.
  Version 0.3 writes an additional digest of the saved assignment file.
  Legacy exports are checked against counts and the original metadata.
- **Cluster correspondence** shows shared counts, retention (source
  denominator), purity (target denominator) and a flow plot. Both panels of
  the common embedding use source coordinates. Select the source, target
  and cluster at the top of the page.
- **Sensitivity** displays an optional completed sweep. Changes in the
  random seed include all stochastic parts of fitting. The QC sample seed
  stays at 42. PCA uses the Scanpy default random state.
- **Donor robustness** excludes references. Multiple study samples or
  different group/batch strata per donor disable pooled donor effects.
  Two groups are compared in sorted order, second minus first. Estimates
  use equal donor weights and an additive batch adjustment. The diagnostic
  shows how much the estimated contrast changes when each donor is removed.
- **Batch assessment** separates changes in cluster proportions from
  changes in markers at fixed membership. The latter use uncorrected
  clusters at the same cofactor. The within-batch rank correlation requires
  at least three donors. MAD is the median absolute deviation of donor
  medians. A change in variation can have several causes.
- **Population explorer** highlights the selected event IDs in every
  embedding. Check both retention and purity when a population disappears
  into a larger cluster. The optional FCS folder enables raw distributions
  and marker-profile rank correlations on the common arcsinh scale of 7,000.
- **Export** writes an offline HTML report, figures, CSVs and settings in
  a new directory. Document the selected analysis and rationale or leave
  the decision open. Reports may contain sensitive identifiers.

### Run a sensitivity sweep

Select one **Solid** study-only bundle with no size merging, its original
FCS directory and a new output directory under **Run sweep**. The sweep
uses the saved panel and metadata. Choose eligible corrections or clear
both for a study without complete group/batch information. Quantile
correction uses self-alignment. This grid excludes reference designs.

The standard grid uses cofactors 50, 150, 500, 1,500, 3,000, 6,000 and
7,000 at seed 42 and resolution 0.3. At 50 and 7,000 it adds seeds 7, 21,
84 and 2026 and resolutions 0.2 and 0.5 independently. Each method uses
15 graphs for 19 conditions. Enabling both corrections gives 57 conditions.
Deep validation adds two uncorrected reclusterings per donor, scoring only
the retained events. These sensitivity runs are dependent observations.

For a local checkout, the same grid can run outside the UI with the
following example. Choose a worker count that fits memory. Each worker
loads the full study. Omit `--deep` for the standard grid.

```bash
python tests/run_sweep.py saved_run data working/sweep --workers 2 --deep
```

To review results, include the source bundle in **Compare analyses** and
supply the original FCS directory and completed sweep directory. Use
**Load and verify** to recompute summaries without reclustering. The sweep
omits UMAP and individual plots. Each graph has a compact NumPy archive
and a completion record. Keep the full output directory together.

Version 0.3.1 records selected methods and the donor exclusion option in
`plan.json`. Each result stores the SHA-256 of that file. Loading a sweep
checks the full job list against the source donors, the saved plan digest
and the expected resolutions. Restore the original files or rerun the
sweep if the check fails. Keep the plan unchanged, including whitespace.

For 0.3.0 sweeps the reader infers methods and donor exclusions from the
remaining jobs. If an entire method or all donor exclusions were removed
along with their plan entries, the original choices cannot be recovered
from those files alone.

The 80% bidirectional overlap and 20% split/merge flags are exploratory.
The best Jaccard match can change with granularity. See all edges, ties,
sample denominators and seed stability before interpreting a population.
The app performs no hypothesis tests or automatic optimization by group
separation. See the [Sprint 2 validation notes](docs/SPRINT2_VALIDATION_REPORT.md).

## Tests

```bash
python -m pip install -c constraints.txt -e ".[dev]"
python -m pytest -q
python tests/smoke_app.py
python tests/smoke_launcher.py
```

The CI matrix exercises synthetic inputs on Linux, macOS and Windows for
each supported Python version. The smoke check uses loopback port 8799.
The launcher check creates a temporary copy in a path with spaces, installs
with the platform's launch script and checks the Streamlit HTTP response.
It then disables the pip index and restarts using the same environment.
This check does not exercise desktop prompts or OS trust dialogs.

Both primary and alternate Leiden fits explicitly use `leidenalg`. PyFACS
filters only Scanpy's warning about the future default backend at this call.

Local regression scripts require the matching private experiment under
`../Spectre/`. Run each configuration twice into new directories.

```bash
for code in A B C D E F; do
  for repeat in 1 2; do
    python tests/e2e_real_data.py "$code" "working/runs/$code$repeat"
  done
done
python tests/verify_repeats.py working/runs working/repeats
python tests/compare_methods.py working/spectre-comparison
```

Pairs A/B, C/D and E/F use cofactors 50 and 7,000 with no correction,
QuantileCytoNorm and Harmony respectively. The archive comparison uses
all events, standardized markers and 10 PCs. Keep it separate from app QC.

## Releasing (maintainers)
Publishing uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
(OIDC — no stored API token). One-time setup:

1. Create accounts (with 2FA) on [pypi.org](https://pypi.org/account/register/)
   and optionally [test.pypi.org](https://test.pypi.org/account/register/).
2. On each index, register a **pending publisher** for project `pyfacs`:
   owner `Juneil-Jang`, repository `pyfacs`, workflow `publish.yml`,
   environment `pypi` (resp. `testpypi`).
3. In GitHub repo **Settings → Environments**, create environments
   `pypi` and `testpypi` (optionally require reviewer approval).

Then:
- **Dry run**: Actions → *Publish to PyPI* → Run workflow → target
  `testpypi`. Verify in a clean venv:
  `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple pyfacs`
- **Release**: bump `version` in `pyproject.toml`, commit, create a
  GitHub Release with tag `vX.Y.Z` — the workflow tests, builds, and
  publishes to PyPI automatically. PyPI uploads are immutable
  (yank-only), so never reuse a version number.
