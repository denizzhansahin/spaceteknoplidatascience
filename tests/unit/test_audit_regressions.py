"""Regression tests for the 2026-12 audit: silently wrong or invented results must not come back."""

from __future__ import annotations

import copy
import json
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from st_ds.api.analyzer import STSoilAnalyzer
from st_ds.artifact.bundle import _FrozenDecisionTree, load_artifact, save_artifact, verify_artifact_integrity
from st_ds.carbon.fractions import classify_soil_provisional
from st_ds.carbon.stock import compute_layer_stock, compute_profile_stock
from st_ds.chemometrics.pipeline import ChemometricPipeline, PreprocessConfig
from st_ds.domain.errors import ReportSerializationError, SchemaError, SpectralQualityError, UnitError
from st_ds.domain.quality import QualityFlag, QualityMetadata, QualityStatus
from st_ds.domain.schemas import SpectralSignalMode
from st_ds.domain.units import UnitRegistry
from st_ds.io.dataset import SoilDataset, load_dataset_csv, load_dataset_json, save_dataset_csv, save_dataset_json
from st_ds.io.reference_store import ReferenceLabelStore
from st_ds.io.synthetic import SyntheticConfig, SyntheticGeneratorV2
from st_ds.models.baselines import RandomForestSoilRegressor
from st_ds.models.hybrid_net import STSoilHybridNetRegressor
from st_ds.models.loss import STSoilMultiTaskLoss
from st_ds.reporting.pdf_report import _format_pdf_provenance_badge
from st_ds.signal.qc import evaluate_signal_qc
from st_ds.training.trainer import TrainerConfig, _fit_fold_chemometrics
from st_ds.uncertainty.conformal import ConformalConfig, ConformalUncertaintyCalibrator
from st_ds.validation.release_checks import _train_and_export_bundle
from st_ds.xai.sensitivity import local_sensitivity


@pytest.fixture(scope="module")
def dataset() -> SoilDataset:
    return SyntheticGeneratorV2(SyntheticConfig(n_samples=60, n_sites=5, seed=7)).generate_dataset()


@pytest.fixture(scope="module")
def bundle_dir(dataset, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("audit") / "plsr"
    _train_and_export_bundle(dataset, out, model_key="plsr")
    return out


@pytest.fixture(scope="module")
def forest_dir(dataset, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("audit") / "rf"
    _train_and_export_bundle(dataset, out, model_key="random_forest")
    return out


@pytest.fixture(scope="module")
def analyzer(bundle_dir) -> STSoilAnalyzer:
    return STSoilAnalyzer.from_artifact(bundle_dir)


@pytest.fixture()
def clean(dataset):
    """A real-lab measurement without any quality remark of its own."""
    return replace(dataset.records[3], dataset_source="real_lab", quality=QualityMetadata())


def _soc(report) -> float:
    return report.carbon_metrics["soc_pct"]


# --- A1 / A2: signal domain and invalid bands -------------------------------------------------


def test_absorbance_input_gives_the_same_prediction_as_reflectance(analyzer, clean):
    spec = clean.spectrum
    absorbance = replace(spec, values=np.log10(1.0 / spec.values), mode=SpectralSignalMode.ABSORBANCE)
    assert _soc(analyzer.predict(replace(clean, spectrum=absorbance))) == pytest.approx(
        _soc(analyzer.predict(clean)), abs=1e-6
    )


def test_uncalibrated_detector_counts_are_refused_by_an_absorbance_pipeline(clean):
    raw = replace(clean.spectrum, values=clean.spectrum.values * 1000.0, mode=SpectralSignalMode.RAW_INTENSITY)
    pipe = ChemometricPipeline(PreprocessConfig(suppression_mode="none")).fit(raw.wavelength_grid_nm)
    with pytest.raises(SpectralQualityError):
        pipe.transform_spectrum(raw)
    passthrough = ChemometricPipeline(PreprocessConfig(use_absorbance=False, suppression_mode="none")).fit(raw.wavelength_grid_nm)
    assert np.all(np.isfinite(passthrough.transform_spectrum(raw)))


def test_reading_in_invalid_band_does_not_influence_prediction(analyzer, clean):
    spec = clean.spectrum
    mask = tuple(i != 5 for i in range(len(spec.values)))
    results = []
    for junk in (0.02, 0.9):
        values = spec.values.copy()
        values[5] = junk
        results.append(analyzer.predict(replace(clean, spectrum=replace(spec, values=values, valid_mask=mask))))
    assert _soc(results[0]) == pytest.approx(_soc(results[1]), abs=1e-12)
    assert QualityFlag.INTERPOLATED_BANDS in results[0].quality.flags
    assert QualityFlag.INTERPOLATED_BANDS not in analyzer.predict(clean).quality.flags


def test_spectrum_without_usable_bands_is_refused(clean):
    n = len(clean.spectrum.values)
    spec = replace(clean.spectrum, valid_mask=tuple(i == 0 for i in range(n)))
    with pytest.raises(SpectralQualityError):
        ChemometricPipeline(PreprocessConfig(suppression_mode="none")).fit(spec.wavelength_grid_nm).transform_spectrum(spec)


def test_dark_soil_absorbance_is_not_reported_as_saturation(clean):
    n = len(clean.spectrum.values)
    dark = replace(clean.spectrum, values=np.linspace(1.1, 1.4, n), mode=SpectralSignalMode.ABSORBANCE)
    assert QualityFlag.SATURATED_BANDS not in evaluate_signal_qc(dark).flags


# --- A3 / A4: provenance and status -----------------------------------------------------------


def test_real_measurement_with_synthetic_model_is_flagged(analyzer, clean):
    report = analyzer.predict(clean)
    assert QualityFlag.SYNTHETIC_DATA_SOURCE in report.quality.flags
    assert report.status != QualityStatus.OK


@pytest.mark.parametrize("status", [QualityStatus.NOT_VALID_FOR_REPORTING, QualityStatus.REJECTED])
def test_worse_input_status_is_kept(analyzer, clean, status):
    assert analyzer.predict(replace(clean, quality=QualityMetadata(status=status))).status == status


# --- A5: tree ensemble explanations -----------------------------------------------------------


def test_forest_explanation_is_not_all_zero(dataset, forest_dir):
    forest = STSoilAnalyzer.from_artifact(forest_dir)
    informative = 0
    for rec in dataset.records[:5]:
        ranking = forest.explain(rec).component_ranking.spectral_ranking
        informative += bool(ranking)
        assert not ranking or ranking[0].score > 0.0
    assert informative >= 3


def test_forest_sensitivity_step_crosses_split_thresholds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    model = RandomForestSoilRegressor(n_estimators=30, target_names=("soc_pct",)).fit(X, 3.0 + X[:, 0])
    result = local_sensitivity(model, X[0], feature_scales=X.std(axis=0), target_name="soc_pct")
    scores = np.abs(np.asarray(result.normalized_sensitivity))
    assert int(np.argmax(scores)) == 0 and scores[0] > 0.0


def test_constant_model_gives_no_ranking_instead_of_an_arbitrary_one(dataset, bundle_dir):
    loaded = load_artifact(bundle_dir)
    loaded.model._estimator.coef_ = np.zeros_like(loaded.model._estimator.coef_)
    report = STSoilAnalyzer(loaded_artifact=loaded).explain(dataset.records[0])
    assert report.component_ranking.spectral_ranking == ()
    assert report.component_ranking.covariate_ranking == ()


# --- A6 / A7: laboratory methods and identifiers ----------------------------------------------


def _csv(dataset, tmp_path, **columns) -> Path:
    path = tmp_path / "data.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_dataset_csv(dataset, path)
    df = pd.read_csv(path)
    for name, value in columns.items():
        df[name] = value
    df.to_csv(path, index=False)
    return path


def test_missing_lab_method_stays_missing(dataset, tmp_path):
    ds = load_dataset_csv(_csv(dataset, tmp_path, soc_method=None, sic_method=None, tc_method=None))
    ref = ds.records[0].reference
    assert (ref.soc_method, ref.sic_method, ref.tc_method) == (None, None, None)


def test_reference_store_keeps_missing_method_and_rejects_blank_ids(tmp_path):
    path = tmp_path / "ref.csv"
    path.write_text("sample_id,soc_pct\n001,1.2\n", encoding="utf-8")
    ref = ReferenceLabelStore.load_csv(path).get("001")
    assert ref is not None and ref.soc_method is None
    path.write_text("sample_id,soc_pct\n001,1.2\n,1.4\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="line 3"):
        ReferenceLabelStore.load_csv(path)


def test_model_card_does_not_claim_iso_methods_for_synthetic_labels(bundle_dir):
    card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))
    assert "synthetic" in card["reference_methods"]["soc_pct"]
    assert "iso" not in json.dumps(card["reference_methods"]).lower()


def test_leading_zero_ids_survive_csv(dataset, tmp_path):
    ids = [f"{i:03d}" for i in range(len(dataset.records))]
    ds = load_dataset_csv(_csv(dataset, tmp_path, sample_id=ids))
    assert ds.records[1].sample_id == "001"


def test_blank_site_id_is_rejected_with_line_number(dataset, tmp_path):
    sites = [None if i == 4 else r.site_id for i, r in enumerate(dataset.records)]
    with pytest.raises(SchemaError, match=r"site_id.*\[6\]"):
        load_dataset_csv(_csv(dataset, tmp_path, site_id=sites))


def test_assumed_depth_is_noted(dataset, tmp_path):
    ds = load_dataset_csv(_csv(dataset, tmp_path, depth_top_cm=None, depth_bottom_cm=None))
    rec = ds.records[0]
    assert (rec.depth_interval.top_cm, rec.depth_interval.bottom_cm) == (0.0, 30.0)
    assert any("depth" in n.lower() for n in rec.quality.notes)


# --- A8 / A9: intervals -----------------------------------------------------------------------


@pytest.mark.parametrize(("n", "rank", "coverage"), [(5, 5, 5 / 6), (9, 9, 0.9), (20, 19, 0.9), (50, 46, 0.9)])
def test_conformal_rank_and_reported_coverage(n, rank, coverage):
    scores = np.arange(1.0, n + 1.0)
    cal = ConformalUncertaintyCalibrator(ConformalConfig(method="absolute", non_negative=False)).fit(
        scores, np.zeros(n)
    )
    assert cal.quantile_for(0.1) == pytest.approx(rank)
    assert cal.predict_interval(np.array([0.0])).nominal_coverage == pytest.approx(coverage)


def test_uncalibrated_interval_follows_requested_level(analyzer, clean):
    loaded = copy.copy(analyzer._artifact)
    object.__setattr__(loaded, "conformal_calibrator", None)
    plain = STSoilAnalyzer(loaded_artifact=loaded)
    widths = {a: plain.predict(clean, alpha=a).carbon_metrics["confidence_interval"]["half_width_pct"] for a in (0.5, 0.1, 0.01)}
    assert widths[0.5] < widths[0.1] < widths[0.01]
    assert widths[0.01] / widths[0.1] == pytest.approx(2.5758 / 1.6449, rel=1e-3)
    with pytest.raises(SchemaError):
        plain.predict(clean, alpha=0.0)


# --- A10: classification ----------------------------------------------------------------------


def test_no_soil_class_when_sic_is_unknown(analyzer, clean):
    report = analyzer.predict(clean)
    assert report.carbon_metrics["sic_pct"] is None and _soc(report) < 2.0
    assert report.classification is None


def test_classifier_without_sic():
    assert classify_soil_provisional(12.5, None).to_dict()["sic_pct"] is None
    with pytest.raises(SchemaError):
        classify_soil_provisional(1.0, None)


# --- A13: EPO leakage -------------------------------------------------------------------------


def test_external_epo_pairs_exclude_validation_samples_and_sites(dataset):
    base = [replace(r, moisture_scenario="dry", sample_id=f"p{i}") for i, r in enumerate(dataset.records[:20])]
    rng = np.random.default_rng(0)
    wet = [
        replace(r, moisture_scenario="wet", spectrum=replace(r.spectrum, values=r.spectrum.values * rng.uniform(0.7, 0.9)))
        for r in base
    ]
    wet_ds, dry_ds = SoilDataset("w", wet, "synthetic"), SoilDataset("d", base, "synthetic")
    held_site = base[0].site_id
    train = [r for r in dataset.records if r.site_id != held_site]
    held = [r for r in dataset.records if r.site_id == held_site]
    cfg = TrainerConfig(preprocess_config=PreprocessConfig(suppression_mode="epo", epo_q=1))

    def fit(wet_records, dry_records, holdout):
        return _fit_fold_chemometrics(
            cfg,
            train,
            external_wet=SoilDataset("w", wet_records, "synthetic"),
            external_dry=SoilDataset("d", dry_records, "synthetic"),
            holdout_recs=holdout,
        ).epo.P

    clean_pairs = fit([r for r in wet if r.site_id != held_site], [r for r in base if r.site_id != held_site], ())
    assert np.allclose(fit(wet_ds.records, dry_ds.records, held), clean_pairs)
    only_held = [i for i, r in enumerate(base) if r.site_id == held_site]
    with pytest.raises(SchemaError, match="leak"):
        fit([wet[i] for i in only_held], [base[i] for i in only_held], held)


# --- B: stock, OOD, hybrid net ----------------------------------------------------------------


def test_stock_states_assumed_and_missing_inputs(analyzer, clean):
    cov = replace(clean.covariates, coarse_fragments_fraction=None, bulk_density_uncertainty_g_cm3=None)
    notes = " ".join(analyzer.predict(replace(clean, covariates=cov)).carbon_stock["notes"])
    assert "Coarse fragments" in notes and "bulk_density" in notes
    full = compute_layer_stock(
        carbon_value=2.0, bulk_density=1.3, coarse_fraction=0.1, carbon_std=np.float32(0.1),
        bulk_density_std=np.int64(0), depth_std=0.0, coarse_std=0.0,
    )
    assert full.notes == []


def test_profile_stock_notes_gaps_and_layers_without_uncertainty():
    result = compute_profile_stock(
        [
            {"carbon_value": 2.0, "bulk_density": 1.3, "depth_top": 0, "depth_bottom": 10, "carbon_std": 0.1},
            {"carbon_value": 1.0, "bulk_density": 1.4, "depth_top": 20, "depth_bottom": 30},
        ]
    )
    notes = " ".join(result.notes)
    assert "gap" in notes and "no uncertainty input" in notes


def test_unseen_moisture_scenario_is_out_of_domain(dataset, tmp_path):
    dry = [replace(r, moisture_scenario="dry") for r in dataset.records]
    _train_and_export_bundle(SoilDataset("dry", dry, "synthetic"), tmp_path / "dry", model_key="plsr")
    model = STSoilAnalyzer.from_artifact(tmp_path / "dry")
    assert not model.predict(dry[3]).diagnostics["is_ood"]
    assert model.predict(replace(dry[3], moisture_scenario="wet")).diagnostics["is_ood"]


def test_unlabelled_hybrid_heads_do_not_affect_soc_or_reach_the_report(dataset, tmp_path):
    out = tmp_path / "hybrid"
    _train_and_export_bundle(dataset, out, model_key="st_soil_hybrid_net", hybrid_epochs=3)
    model = STSoilAnalyzer.from_artifact(out)
    for rec in dataset.records[:10]:
        report = model.predict(rec)
        assert "probabilities" not in (report.classification or {})

    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6))
    reg = STSoilHybridNetRegressor(n_spectral_features=6, epochs=2, seed=1)
    reg.fit_multitask(X, None, soc=1.0 + 0.1 * X[:, 0])
    out_t = reg.net_(torch.tensor(X, dtype=torch.float32), None)
    _, parts = STSoilMultiTaskLoss()(out_t, soc_target=out_t["soc_mean"].detach())
    assert "loss_closure" not in parts
    _, parts = STSoilMultiTaskLoss()(out_t, tc_target=out_t["tc_aux_mean"].detach())
    assert "loss_closure" in parts


def test_hybrid_custom_target_can_be_explained():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6))
    reg = STSoilHybridNetRegressor(n_spectral_features=6, epochs=2, seed=1, target_names=("clay_pct",))
    reg.fit(X, 20.0 + X[:, 0])
    result = local_sensitivity(reg, X[0], target_name="clay_pct")
    assert np.all(np.isfinite(result.normalized_sensitivity))


# --- C: units, trees, artifacts, serialization ------------------------------------------------


def test_case_sensitive_si_prefixes():
    assert UnitRegistry.to_canonical("ec", 2.0, "mS/cm") == pytest.approx(2.0)
    with pytest.raises(UnitError):
        UnitRegistry.to_canonical("ec", 2.0, "MS/cm")
    assert UnitRegistry.to_canonical("frequency", 100.0, "mHz") == pytest.approx(0.1)
    assert UnitRegistry.to_canonical("frequency", 1.0, "MHz") == pytest.approx(1e6)
    assert UnitRegistry.to_canonical("depth", np.int64(30), "cm") == 30.0


def test_frozen_tree_matches_sklearn_at_split_thresholds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    model = RandomForestSoilRegressor(n_estimators=10, target_names=("soc_pct",)).fit(X, X[:, 0] + 3.0)
    for est in model._estimator.estimators_:
        tree = est.tree_
        frozen = _FrozenDecisionTree(
            children_left=tree.children_left, children_right=tree.children_right,
            feature=tree.feature, threshold=tree.threshold, value=tree.value[:, :, 0],
        )
        inner = np.flatnonzero(tree.feature >= 0)
        Q = np.zeros((inner.size, 5))
        Q[np.arange(inner.size), tree.feature[inner]] = tree.threshold[inner] + 1e-9
        assert np.array_equal(est.predict(Q), np.asarray(frozen.predict(Q)).reshape(-1))


def test_failed_export_leaves_the_previous_bundle_intact(bundle_dir, tmp_path, monkeypatch):
    import shutil

    target = tmp_path / "bundle"
    shutil.copytree(bundle_dir, target)
    before = verify_artifact_integrity(target)["bundle_sha256"]
    loaded = load_artifact(target)
    loaded.model._estimator.coef_ = loaded.model._estimator.coef_ * 2.0  # a different model than the saved one

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("st_ds.artifact.bundle.np.savez", boom)
    with pytest.raises(OSError, match="disk full"):
        save_artifact(
            target, metadata=loaded.metadata, instrument_profile=loaded.instrument_profile, model=loaded.model,
            chemometric_pipeline=loaded.chemometric_pipeline, fusion_pipeline=loaded.fusion_pipeline,
        )
    assert verify_artifact_integrity(target)["bundle_sha256"] == before


def test_creation_time_is_real(dataset, bundle_dir):
    from datetime import datetime, timedelta, timezone

    for stamp in (dataset.build_manifest().created_utc, load_artifact(bundle_dir).metadata.created_utc):
        created = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        assert abs(datetime.now(timezone.utc) - created) < timedelta(hours=1)


def test_nan_never_reaches_report_json(analyzer, clean):
    report = analyzer.predict(clean)
    broken = replace(report, carbon_metrics={**report.carbon_metrics, "soc_pct": float("nan")})
    with pytest.raises(ReportSerializationError):
        broken.to_json()


def test_csv_export_warns_about_fields_it_cannot_store(dataset, tmp_path):
    n = len(dataset.records[0].spectrum.values)
    masked = [
        replace(r, spectrum=replace(r.spectrum, valid_mask=tuple(i != 2 for i in range(n)))) for r in dataset.records
    ]
    with pytest.warns(UserWarning, match="valid_mask"):
        save_dataset_csv(SoilDataset("m", masked, "synthetic"), tmp_path / "m.csv")


def test_device_measurement_is_not_labelled_as_laboratory_data(dataset):
    device = replace(dataset.records[0], dataset_source="real_device", quality=QualityMetadata())
    badge, _, synthetic = _format_pdf_provenance_badge("real_device", "real_device", "tr")

    assert device.dataset_source == "real_device" and not synthetic
    assert "CİHAZ" in badge and "GERÇEK SAHA / LAB" not in badge


def test_unmeasured_quality_score_stays_empty(dataset, tmp_path):
    record = replace(dataset.records[0], quality=QualityMetadata())
    path = save_dataset_json(SoilDataset("q", [record], "synthetic"), tmp_path / "q.json")

    assert record.quality.to_dict()["quality_score"] is None
    assert load_dataset_json(path).records[0].quality.quality_score is None
