# PyFACS — minimal-dependency FACS analysis

Local-only Streamlit app. No data leaves the machine. No FlowJo needed.

## Stack (no wheel reinvention)
- FCS parse/transform: `FlowKit` (+ `flowio/flowutils`)
- Analysis: `scanpy` / `anndata` (PCA, neighbors, Leiden, UMAP)
- Batch correction: `QuantileCytoNorm` (in-house, default) or `harmonypy` (Harmony)
- UI: `Streamlit` (local `streamlit run app.py`)

---

## Installation

### From PyPI (recommended once published)
```bash
pipx install pyfacs     # isolated app install, no venv management
pyfacs                  # launches the app; extra args go to `streamlit run`

# or, inside an activated virtual environment:
pip install pyfacs
pyfacs                  # equivalently: python -m pyfacs
```
> Note: the PyPI package is published from `v0.1.0` onward; until the
> first release is live, use the one-click launcher / source install below.

### Easiest from source: one-click launcher (no terminal commands to memorize)
Clone or download this repo, then double-click the launcher for your OS:

| OS | Double-click | First run |
|---|---|---|
| Windows | `RUN_pyfacs.bat` | Finds Python 3.10–3.12, creates `.venv`, installs, opens the app |
| macOS | `RUN_pyfacs.command` | Same (right-click → Open if Gatekeeper blocks it once) |
| Linux | `./run_pyfacs.sh` | Same, from a terminal in this folder |

Subsequent double-clicks skip installation and start the app directly
(browser opens at http://localhost:8501). Close the launcher window to
stop. The manual steps below do exactly what the launcher automates.

### Prerequisites
- **Python 3.10 – 3.12** (3.13+ is not supported yet: some wheels in the
  scanpy stack are not published for it). Check with `python --version`
  (Windows: `py -3.11 --version` if `python` points elsewhere).
- Internet access for the first `pip install` (downloads the scanpy stack,
  a few hundred MB). Everything runs locally afterwards.
- Memory: Fast mode (default) subsamples to 100k cells and runs on a
  typical laptop. Solid mode uses **all** cells, so RAM scales with your
  cell count.

### Steps (Windows / macOS / Linux)

```bash
git clone https://github.com/Juneil-Jang/pyfacs.git
cd pyfacs

# 1) Create and activate a virtual environment
python -m venv .venv

#    macOS / Linux:
source .venv/bin/activate
#    Windows (PowerShell):
.venv\Scripts\Activate.ps1
#    Windows (cmd.exe):
.venv\Scripts\activate.bat

# 2) Install PyFACS in editable mode
pip install -e .
#    (add `python -m pip install --upgrade pip` first if pip is old)

# 3) Sanity-check the install
python -c "import pyfacs, streamlit, scanpy; print('ok')"
streamlit --version
```

Notes:
- Always re-activate `.venv` in a new terminal before running the app.
- On Windows, if `pip install` fails while *building* a package, install
  the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  once (keep the default C++ workload) and retry. Most packages install
  from prebuilt wheels, so this is rarely needed.
- `harmonypy` is pinned to `>=0.1.0,<0.2` on purpose: harmonypy 2.x ships
  no Windows wheels. The 0.1.0 pure-Python wheel works on all three OSes.
- Dev/test extras: `pip install -e ".[dev]"` (adds pytest).

### Updating
```bash
git pull
pip install -e .
```

---

## Usage

### 1. Run the app
Installed from PyPI: just run `pyfacs` (or `python -m pyfacs`) anywhere.

From a source checkout (with `.venv` activated):
```bash
pyfacs                  # installed console command, preferred
# equivalents:
streamlit run app.py    # repo-root shim -> src/pyfacs/app.py
./run_pyfacs.sh         # Linux one-click launcher (see Installation)
```

Your browser opens http://localhost:8501 (if port 8501 is busy:
`streamlit run app.py --server.port 8502`). Stop with `Ctrl+C`.
All computation and file access happen on **this machine only**.

### 2. Prepare experiment data
```
<experiment>/
├── data/      <- *.fcs files (.FCS also works)
└── metadata/  <- optional CSVs (see below)
```

- `data/` — your FCS files. `ORIGINAL MARKERS.csv` may also live here.
- `metadata/sample.details.csv` (optional) — preloaded if present.
  Required columns: `FileName`, `Group`, `Batch`. `FileName` must match
  the `.fcs` file name (extension included; stem-only also matches).
  Unknown files default to Group `A` / Batch `1`.
- `metadata/*MARKERS*.csv` (optional) — channel→marker renaming.
  Required columns: `Channel` (or `Channel name`) and `Marker`
  (or `markers`), case-insensitive. Searched in `metadata/` first, then
  `data/`. Without it, marker names embedded in the FCS files are used.

If the CSVs are missing or wrong you can still proceed: edit
Group/Batch directly in the in-app table (`FileName` cannot be renamed).

### 3. Configure (left sidebar)
- **Mode**
  - *Fast (quick look)* — default. Random subsample capped at
    **100,000 cells** (adjustable), quick exploratory look.
  - *Solid (reproducible)* — all cells, seed locked (default 42),
    single-threaded. Same input + params → same clusters/UMAP, and
    `analysis_log.json` records a parameter hash.
- **Auto cofactor** (on by default) — data-driven arcsinh cofactor from
  peak separation. Uncheck to set manually (default 150).
- **Leiden resolution** — 0.2–2.0, default 0.3 (lower = fewer clusters).
- **Merge clusters smaller than (%)** — clusters below this fraction are
  absorbed into same-signature neighbours (default 1%).
- **Batch correction** — on by default.
  - Method: *QuantileCytoNorm* (default) or *Harmony*.
  - *Reference FileNames* (optional, comma-separated): train the
    correction on specific control files (`FileName` must match exactly).
    Leave empty for self-alignment on all cells.

### 4. Load data
- **Data folder** — type the path to your experiment's `data/` folder
  (relative to where you launched Streamlit, or absolute; `~` works),
  e.g. in this workspace layout `../Spectre/data`.
- **Upload files** — drag & drop `.fcs` files in the browser instead.

Then set the optional `metadata/` folder path (default `metadata`).
Parsing uses FlowKit and is cached, so changing parameters does not
re-read the files. There is **no Run button**: once inputs are valid the
pipeline computes automatically — just wait for the spinner to finish.

### 5. Batch guardrails
- 1 batch → correction is skipped automatically.
- Batch fully confounded with Group → correction is **BLOCKED** with an
  explanation (it would erase the biology). Fix the metadata or uncheck
  *Run batch correction*.
- Otherwise correction runs; a pre-correction per-marker EMD table
  (higher = bigger batch shift) and a kNN same-batch mixing metric
  (before → after) are shown for QC.

### 6. Results and saving
The page shows, in order: pre-correction QC (EMD), marker distributions
(1_Prep), pre/post-correction UMAPs (2_Alignment), cluster identities,
z-score heatmap, marker UMAPs and per-sample proportions (3_Clustering).

**Save full bundle to folder** writes `Output_pyfacs_YYYY-MM-DD_HH-MM/`
(adjustable path) containing `1_Prep/`, `2_Alignment/`, `3_Clustering/`
PNGs/CSVs plus `analysis_log.json`. Individual CSV/log downloads are
also available at the bottom.

---

## Tests
```bash
pip install -e ".[dev]"   # once, inside .venv
python -m pytest -q      # 22 tests, synthetic data only (no FCS needed)
```
CI runs the same suite on GitHub Actions for
Windows/macOS/Linux × Python 3.10/3.11/3.12.

Headless end-to-end (this workspace layout only, real data):
`tests/e2e_real_data.py` reads `../Spectre/data` + `../Spectre/metadata`.

---

## Troubleshooting
| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'pyfacs'` | Activate `.venv` and run `pip install -e .` inside the `pyfacs` folder |
| `requires-python` / no matching distribution | Use Python 3.10–3.12; recreate `.venv` with that interpreter |
| "Folder not found" / "No .fcs files in …" | Path is relative to where `streamlit run` was launched — use an absolute path or the *Upload files* mode |
| "Reference files not found" | Names must match `FileName` exactly (comma-separated) |
| "Batch correction BLOCKED" | Batch is fully confounded with Group — fix metadata or uncheck correction |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Windows: pip fails building a package | Install Microsoft C++ Build Tools once, then retry |

---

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
