# Environment — authoritative specification

> Single source of truth for the NHAMCS-TriageML runtime environment
> (Issue #23). When another document records a different environment, the
> record there is *provenance for results produced at that time*; this file
> defines what to install to work on the project now.

## Supported Python

| Item | Value |
|---|---|
| Supported version | **CPython 3.13.x** |
| Reference / tested | **CPython 3.13.5**, Windows 11 x64 |
| Check | `python -V` → `Python 3.13.x` |

3.13.5 is the patch release every committed result was verified on — it is the
**tested reference**, not the only accepted patch release. Other 3.13.x patch
releases should work; re-run the verification commands below after changing one.

Earlier results carry their own historical environments, kept as provenance:
`reports/decision_tree_gini.md` (CPython 3.12.10) and
`docs/gaussian_nb_experiment.md` (Python 3.14.2). Those are records of what ran
then, not setup instructions.

## Dependency manifests

| File | Scope |
|---|---|
| `requirements.txt` | **Core** — data loading, preprocessing, evaluation framework, PCA / K-means / sklearn-native interpretability, notebook execution, tests. Everyone installs this. |
| `requirements-xgboost.txt` | Optional — XGBoost (Issue #13). |
| `requirements-torch-cpu.txt` | Optional — PyTorch, CPU-only wheels from the official PyTorch index (Issue #16). |

Rules:

- `requirements.txt` is the only core manifest; optional model libraries never
  belong in it (Issue #23).
- `scikit-learn==1.9.1` is **exactly pinned** in the core manifest. Fold
  assignments from `StratifiedGroupKFold` can differ between scikit-learn
  versions even with fixed seeds, so Part 2/3 results are only comparable under
  the pin — see `docs/decision_tree_results.md` §10.
- The PyTorch package index is declared **only** inside
  `requirements-torch-cpu.txt`; it must never appear in the core or XGBoost
  manifests.
- Interpretability uses seeded, raw-source-grouped permutation scoring so
  engineered columns derived from one NHAMCS source (such as the PULSE value
  and method flag) are permuted together. XGBoost TreeSHAP uses its native
  `pred_contribs` implementation. Neither adds a SHAP or LIME dependency.

## Installation

Windows PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt          # core — everyone
```

Optional model work, on top of the core:

```powershell
python -m pip install -r requirements-xgboost.txt  # XGBoost (Issue #13)
python -m pip install -r requirements-torch-cpu.txt # PyTorch CPU-only (Issue #16)
```

Install an optional manifest only when you need that model — not by default.
On Linux, activate with `source .venv/bin/activate`; the core commands are
otherwise the same, though Linux is unverified here (see limitations). On
**macOS** the core manifest is unaffected, but `requirements-torch-cpu.txt`
does not apply — see "Portability limitations" below.

## Dataset path precedence

The raw `ed2022-stata.dta` is **not** in this repository (see
`data/README.md`). `src/config.resolve_dataset_path()` searches, in order:

1. an **explicit argument** — checked first; if given but missing, the call
   raises instead of falling back;
2. the **`NHAMCS_DATA_PATH`** environment variable;
3. **`data/local/ed2022-stata.dta`** — the git-ignored drop location (the
   usual place to put the file);
4. an optional sibling forensic-audit workspace directory next to this
   repository (`../ML_Dataset_Audit/NHAMCS_2022/raw/nhamcs_ed_2022/ed2022-stata.dta`),
   addressed relative to this repository's parent.

On failure it raises `FileNotFoundError` listing every path tried. Nothing
hard-codes an absolute path.

## Verification commands

Run from the repository root:

```bash
python -V                          # Python 3.13.x
python -m pip check                # -> No broken requirements found.
python -m pytest -q                # full suite, including dataset-backed tests
python -m pytest -m "not integration" -q   # dataset-independent tests
python -m pytest -m integration -q         # dataset-backed tests
```

- **Without the raw dataset** the full suite still runs: the 5 integration
  tests skip themselves (`tests/test_integration_real_data.py`); run the
  non-integration selector to check dataset-independent behavior without
  executing real-data evaluations.
- **With the dataset discoverable**, the integration selector executes the
  real-data checks, including `test_part2_baseline_metrics_and_figure_unchanged`,
  which asserts the Part 2 headline metrics and the SHA-256 of
  `reports/figures/fig05_part2_macro_f1_comparison.png`.
- Optional smoke checks:

```bash
python -c "import xgboost; print(xgboost.__version__)"   # 3.4.1
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"  # 2.15.0+cpu False
```

## Reference environment record

Verified in a clean `py -3.13` virtual environment during Issue #23:

| Package | Version |
|---|---|
| Python | 3.13.5 |
| pandas | 2.3.3 (floor `>=2.3.3`) |
| numpy | 2.5.5 (floor `>=2.5.4`) |
| scikit-learn | **1.9.1 (pinned)** |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| jupyterlab | 4.6.6 |
| ipykernel | 7.4.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| pytest | 9.2.0 (floor `>=9.1.1`) |
| xgboost (optional) | 3.4.1 |
| torch (optional, CPU) | 2.15.0+cpu |

The environment that produced the committed results recorded numpy 2.5.4,
jupyterlab 4.6.4 and pytest 9.1.1 (see the header of `requirements.txt`); the
clean install above resolved slightly newer versions *inside the same ranges*,
which is exactly what ranges without a lock file do.

`pip check` reports no broken requirements in the core, XGBoost and PyTorch
environments. XGBoost fits a synthetic 5-class task alongside scikit-learn
1.9.1; the CPU wheel of PyTorch trains a minimal classifier with
`torch.cuda.is_available() == False`.

## Portability limitations

- **No lock file and no CI** — by decision (Issue #23): ranges plus the exact
  `scikit-learn` pin are the reproducibility contract; CI will be added only if
  the team can maintain it.
- **Exact pins only for scikit-learn.** Other packages resolve within their
  ranges, so a later install may pick a newer in-range version than the record
  above.
- **Torch wheels are platform-specific, and this pin is not universal.**
  `torch==2.15.0+cpu` resolves on **Windows x64** (verified here —
  `torch-2.15.0+cpu-cp313-cp313-win_amd64.whl`) and on **Linux x86_64 /
  aarch64** (the CPU index publishes `...+cpu-cp313-cp313-manylinux_2_28_x86_64.whl`;
  not runtime-verified from this Windows machine). It does **not** resolve on
  **macOS**, where the same index ships builds *without* the `+cpu` segment
  (`torch-2.15.0-cp313-cp313-macosx_14_0_arm64.whl`), so `==2.15.0+cpu` matches
  no macOS wheel. **`requirements-torch-cpu.txt` does not support macOS.**
  macOS users must install PyTorch outside this manifest (PyPI publishes the
  matching `torch-2.15.0-cp313-cp313-macosx_14_0_arm64.whl`, so
  `python -m pip install torch` is the separate route) — that route is
  **documented here but not verified** in this repository.
- **Windows 11 x64 is the only runtime-tested platform.** The Linux and macOS
  statements above are wheel-availability facts read from the package indexes,
  not runtime verification.
