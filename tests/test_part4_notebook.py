"""Regression checks for the canonical notebook's integrated Part 4 sections."""

import json
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "nhamcs_ed_triage_ml_project.ipynb"
)


def test_part4_notebook_preserves_interpretability_and_pca_content():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    cell_ids = [cell["id"] for cell in cells]
    assert len(cell_ids) == len(set(cell_ids))

    overview = "".join(cells[0]["source"])
    interpretability = "".join(
        next(cell for cell in cells if cell["id"] == "part-4-placeholder")["source"]
    )
    pca = "".join(
        next(cell for cell in cells if cell["id"] == "part-4-pca-kmeans")["source"]
    )

    assert "**NOT CLINICAL DECISION SUPPORT.**" in overview
    assert "Permutation importance is calculated" in interpretability
    assert "XGBoost TreeSHAP" in interpretability
    assert "responsible-use scope" in interpretability
    assert "permutation_importance.png" in interpretability
    assert "xgboost_treeshap.png" in interpretability
    assert "independently transformed space" in pca
    assert "K=4" in pca and "0.180977" in pca
    assert "−0.018703" in pca
    assert "kmeans_complete_case_k_search.png" in pca

    for text in (overview, interpretability, pca):
        assert "?" not in text
        assert "\ufffd" not in text
