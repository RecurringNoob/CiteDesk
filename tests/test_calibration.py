import json

import numpy as np
import pytest

from citedesk.calibration import FEATURE_NAMES, Calibrator, features_from_state, load_calibrator
from citedesk.evaluation.calibrate import MIN_SAMPLES, fit_calibrator, fit_logistic
from citedesk.evaluation.metrics import (brier_score, expected_calibration_error, reliability_bins,
                                         routing_report)
from tests.helpers import make_state


def synthetic_table(n=400, seed=0):
    """Ground truth: invalid tickets are almost always handled correctly despite low raw scores;
    otherwise correctness tracks the raw score (this mirrors the real mismatch)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        invalid = rng.random() < 0.3
        raw = float(rng.uniform(0.05, 0.35)) if invalid else float(rng.uniform(0.1, 0.95))
        p_true = 0.95 if invalid else raw
        feats = {k: 0.0 for k in FEATURE_NAMES}
        feats.update(raw=raw, is_invalid=float(invalid))
        rows.append(dict(raw=raw, features=feats, correct=int(rng.random() < p_true),
                         pred_status="replied", gold_status="replied"))
    return rows


def test_identity_calibrator_returns_clamped_raw():
    cal = Calibrator()
    assert cal.apply({"raw": 0.5}) == 0.5 and cal.apply({"raw": 1.5}) == 0.97 and cal.apply({"raw": -1}) == 0.05


def test_missing_calibration_file_falls_back_to_identity(tmp_path):
    assert load_calibrator(tmp_path / "nope.json", refresh=True).identity


def test_json_roundtrip_preserves_predictions():
    cal = Calibrator(coef={"raw": 2.0, "is_invalid": 3.0}, intercept=-1.0, identity=False)
    again = Calibrator.from_json(json.loads(json.dumps(cal.to_json())))
    feats = {n: 0.5 for n in FEATURE_NAMES}
    assert again.apply(feats) == pytest.approx(cal.apply(feats))


def test_unknown_file_version_is_rejected():
    with pytest.raises(ValueError):
        Calibrator.from_json({"version": 99, "coef": {}, "intercept": 0})


def test_features_derive_from_state():
    f = features_from_state(make_state(request_type="invalid", risk_level="high", retrieved_chunks=[]), 0.2)
    assert f["is_invalid"] == 1 and f["is_high_risk"] == 1 and f["no_chunks"] == 1 and f["raw"] == 0.2


def test_logistic_fit_recovers_a_known_relationship():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 1))
    y = (rng.random(3000) < 1 / (1 + np.exp(-(0.5 + 2.0 * X[:, 0])))).astype(float)
    w = fit_logistic(X, y, l2=0.01)
    assert w[0] == pytest.approx(0.5, abs=0.15) and w[1] == pytest.approx(2.0, abs=0.25)


def test_fit_refuses_tiny_samples():
    with pytest.raises(ValueError, match=str(MIN_SAMPLES)):
        fit_calibrator(synthetic_table(10))


def test_fit_refuses_single_class_labels():
    table = synthetic_table(100)
    for r in table:
        r["correct"] = 1
    with pytest.raises(ValueError):
        fit_calibrator(table)


def test_calibration_fixes_the_invalid_ticket_miscalibration():
    """The raw score caps invalid tickets at 0.35 even though they are answered
    correctly ~95% of the time; the fitted calibrator must learn that."""
    table = synthetic_table()
    cal = fit_calibrator(table)
    invalid_feats = {**{k: 0.0 for k in FEATURE_NAMES}, "raw": 0.2, "is_invalid": 1.0}
    assert cal.apply(invalid_feats) > 0.8
    assert cal.meta["brier_fitted_cv"] < cal.meta["brier_raw"]      # out-of-sample improvement
    assert cal.meta["ece_fitted"] < cal.meta["ece_raw"]


def test_metrics_on_known_values():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert expected_calibration_error([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0)
    assert expected_calibration_error([1.0] * 10, [0] * 10) == pytest.approx(1.0)
    assert reliability_bins([0.05, 0.95], [0, 1])[0]["n"] == 1


def test_routing_report_counts_missed_escalations():
    rep = routing_report(["replied", "escalated", "escalated"], ["escalated", "escalated", "replied"])
    assert rep["missed_escalations"] == 1 and rep["over_escalations"] == 1
    assert rep["status_accuracy"] == pytest.approx(1 / 3)
