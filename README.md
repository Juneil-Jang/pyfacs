# PyFACS — minimal-dependency FACS analysis

Local-only Streamlit app. No data leaves the machine. No FlowJo needed.

## Stack (no wheel reinvention)
- FCS parse/transform: `FlowKit` (+ `flowio/flowutils`)
- Analysis: `scanpy` / `anndata` (PCA, neighbors, Leiden, UMAP)
- No-reference batch correction: `harmonypy`
- UI: `Streamlit` (local `streamlit run app.py`)

## Run
Requires Python 3.10–3.12. Works on Windows / macOS / Linux.

```bash
pip install -e .
streamlit run app.py
# then enter the data/ folder path of your experiment
# (in this workspace layout: ../Spectre/data)
# + optional metadata/ folder (e.g. ../Spectre/metadata)
```

On Windows, if `pip install` fails building a package, install the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
once. On macOS/Linux any recent Python 3.10–3.12 with prebuilt wheels works.

## Input layout (same as before)
```
<experiment>/
├── data/      <- *.fcs (ORIGINAL MARKERS.csv may also live here)
└── metadata/  <- sample.details.csv, *MARKERS*.csv (both optional)
```
Missing CSVs fall back to in-app table editing — no file editing required.

## Modes
- **Fast**: subsample cap (default 100k), quick look.
- **Solid**: all cells, seed locked, single-thread, `analysis_log.json` with param hash.

## Batch guardrail
- 1 batch → skip correction.
- Batch fully confounded with Group → correction BLOCKED with message.
- Otherwise Harmony on PCA; pre-correction marker EMD table shown for QC.
