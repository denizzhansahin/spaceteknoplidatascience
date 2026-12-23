"""Audit regressions for the CLI, plots and PDF: no training-data scores, no substituted targets, no false labels."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from st_ds.api.analyzer import STSoilAnalyzer
from st_ds.cli.main import main
from st_ds.domain.quality import QualityMetadata
from st_ds.io.dataset import SoilDataset, save_dataset_json
from st_ds.io.synthetic import SyntheticConfig, SyntheticGeneratorV2
from st_ds.reporting.pdf_report import _format_pdf_provenance_badge
from st_ds.validation.release_checks import _train_and_export_bundle
from st_ds.visualization import suite as suite_mod
from st_ds.visualization.base import VisualizationConfig, extract_dataset_arrays, select_display_values


@pytest.fixture(scope="module")
def dataset() -> SoilDataset:
    return SyntheticGeneratorV2(SyntheticConfig(n_samples=60, n_sites=5, seed=7)).generate_dataset()


@pytest.fixture(scope="module")
def forest_dir(dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("viz") / "rf"
    _train_and_export_bundle(dataset, out, model_key="random_forest")
    return out


def _capture_context(monkeypatch, dataset, out_dir, **kwargs):
    """Run the suite but stop once the evaluation context is built (plots are covered elsewhere)."""
    seen = {}

    class _Stop(Exception):
        pass

    def fake_model_plots(ctx, *_args, **_kwargs):
        seen["ctx"] = ctx
        raise _Stop

    monkeypatch.setattr(suite_mod, "generate_model_plots", fake_model_plots)
    monkeypatch.setattr(suite_mod, "generate_spectral_plots", lambda *a, **k: [])
    cfg = kwargs.pop("config", VisualizationConfig(target_name="soc_pct", n_folds=3))
    with pytest.raises(_Stop):
        suite_mod.generate_full_visualization_suite(dataset, out_dir, config=cfg, **kwargs)
    return seen["ctx"]


def test_artifact_scores_on_its_training_data_use_out_of_fold_predictions(monkeypatch, dataset, forest_dir, tmp_path):
    ctx = _capture_context(monkeypatch, dataset, tmp_path, artifact_path=forest_dir)
    in_sample = np.array([r.carbon_metrics["soc_pct"] for r in ctx.reports])
    assert ctx.evaluation_basis == "oof"
    rmse = lambda p: float(np.sqrt(np.mean((p - ctx.y_true) ** 2)))  # noqa: E731
    assert rmse(ctx.y_pred) > 1.3 * rmse(in_sample)


def test_subset_of_training_data_is_not_called_external(monkeypatch, dataset, forest_dir, tmp_path):
    subset = SoilDataset("subset", dataset.records[:6], "synthetic")
    ctx = _capture_context(monkeypatch, subset, tmp_path, artifact_path=forest_dir)
    assert ctx.evaluation_basis == "in_sample"
    assert np.all(np.isnan(ctx.ci_lower)) and ctx.headline_metrics()[1] is None


def test_unseen_dataset_is_an_external_evaluation(monkeypatch, forest_dir, tmp_path):
    other = SyntheticGeneratorV2(SyntheticConfig(n_samples=30, n_sites=3, seed=99)).generate_dataset()
    ctx = _capture_context(monkeypatch, other, tmp_path, artifact_path=forest_dir)
    assert ctx.evaluation_basis == "external"


def test_in_memory_model_without_cv_gets_no_training_residual_intervals(dataset):
    cfg = VisualizationConfig(target_name="soc_pct", model_name="random_forest")
    analyzer = suite_mod._build_in_memory_analyzer(dataset, benchmark=None, config=cfg)
    assert analyzer._artifact.conformal_calibrator is None


def test_soc_model_never_stands_in_for_sic(dataset, forest_dir):
    batch = STSoilAnalyzer.from_artifact(forest_dir).predict_batch(dataset.records)
    _, y_pred, std, lo, hi = suite_mod._extract_predictions_from_batch(batch, extract_dataset_arrays(dataset), "sic_pct")
    for arr in (y_pred, std, lo, hi):
        assert np.all(np.isnan(arr))


def test_laboratory_and_predicted_values_are_not_mixed():
    y_true = np.array([1.0, np.nan, 3.0, 4.0])
    values, source = select_display_values(y_true, np.full(4, 9.0), "en")
    assert source == "laboratory" and np.isnan(values[1])
    values, source = select_display_values(np.array([1.0, np.nan, np.nan, np.nan]), np.full(4, 9.0), "en")
    assert source == "model prediction" and np.all(values == 9.0)


@pytest.mark.parametrize(
    ("case", "basis"), [("missing_target", "unavailable"), ("training_subset", "in_sample")]
)
def test_full_suite_renders_when_there_is_nothing_honest_to_score(dataset, forest_dir, tmp_path, case, basis):
    ds = dataset if case == "missing_target" else SoilDataset("subset", dataset.records[:7], "synthetic")
    target = "sic_pct" if case == "missing_target" else "soc_pct"
    cfg = VisualizationConfig(target_name=target, n_folds=2, formats=("png",), dpi=72, include_interactive_3d=False)
    report = suite_mod.generate_full_visualization_suite(ds, tmp_path, artifact_path=forest_dir, config=cfg)
    manifest = json.loads((tmp_path / "viz_manifest.json").read_text(encoding="utf-8"))
    assert report.n_plots == 26 and manifest["evaluation_basis"] == basis
    if case == "training_subset":
        assert any("benchmark" in s for s in manifest["skipped_steps"])
        assert "EĞİTİM VERİSİ" in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_train_reports_source_methods_and_dropped_targets(dataset, tmp_path, capsys):
    records = []
    for i, r in enumerate(dataset.records):
        ref = replace(r.reference, soc_method="walkley_black", sic_method=None, tc_method=None)
        if i % 7 == 0:
            ref = replace(ref, sic_pct=None, tc_pct=None)
        records.append(replace(r, dataset_source="real_lab", quality=QualityMetadata(), reference=ref))
    path = save_dataset_json(SoilDataset("real_x", records, "real_lab"), tmp_path / "real.json")
    args = ["train", "--input", str(path), "--output", str(tmp_path / "out"), "--model", "plsr", "--folds", "3"]
    with pytest.warns(UserWarning, match="sic_pct"):
        assert main([*args, "--multi-target"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset_source"] == "real_lab"
    assert set(payload["dropped_targets"]) == {"sic_pct", "tc_pct"}
    card = json.loads((tmp_path / "out" / "model_card.json").read_text(encoding="utf-8"))
    assert card["reference_methods"]["soc_pct"] == "walkley_black"


def test_pdf_badge_does_not_guess_the_source():
    assert "BİLİNMİYOR" in _format_pdf_provenance_badge("unknown", None, "tr")[0]
    assert "GERÇEK" in _format_pdf_provenance_badge("real_lab", "real_lab", "tr")[0]
    assert "SENTETİK" in _format_pdf_provenance_badge("real_lab", "synthetic", "tr")[0]


def test_scripts_honour_an_absolute_runs_directory(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    runs = tmp_path / "runs_abs"
    env = {**os.environ, "STDS_RUNS_DIR": str(runs), "PYTHON_BIN": sys.executable, "N_SAMPLES": "12", "N_SITES": "3", "N_PAIRS": "4"}
    done = subprocess.run(
        ["bash", str(repo / "scripts" / "01_generate_synthetic_data.sh")], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert len(list(runs.glob("*_synthetic_data/dataset.json"))) == 1
