import numpy as np
import pytest

from message_router.abstention import (
    area_under_risk_coverage,
    risk_coverage_curve,
    select_threshold,
    selective_point,
)
from message_router.metrics import bootstrap_ci, expected_calibration_error, macro_f1

CONF = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
CORRECT = np.array([True, True, True, False, True, False, False, True])


def test_selective_point_counts():
    point = selective_point(CONF, CORRECT, 0.7)
    assert point.n_auto == 4 and point.n_wrong == 1
    assert point.coverage == pytest.approx(0.5)
    assert point.risk == pytest.approx(0.25)


def test_selective_point_with_nothing_answered_has_zero_risk():
    point = selective_point(CONF, CORRECT, 0.99)
    assert point.n_auto == 0 and point.risk == 0.0 and point.coverage == 0.0


def test_risk_coverage_curve_endpoints():
    thresholds, coverage, risk = risk_coverage_curve(CONF, CORRECT)
    assert list(thresholds) == sorted(CONF, reverse=True)
    assert coverage[0] == pytest.approx(1 / 8) and coverage[-1] == pytest.approx(1.0)
    assert risk[0] == 0.0
    assert risk[-1] == pytest.approx(3 / 8)  # full coverage risk = overall error rate


def test_aurc_is_lower_for_better_ranking():
    good = area_under_risk_coverage(CONF, CONF > 0.45)
    bad = area_under_risk_coverage(CONF, CONF < 0.65)
    assert good < bad


def test_select_threshold_maximises_coverage_under_target():
    point = select_threshold(CONF, CORRECT, target_risk=0.0)
    assert point.threshold == pytest.approx(0.8) and point.n_auto == 3
    relaxed = select_threshold(CONF, CORRECT, target_risk=0.25)
    assert relaxed.threshold == pytest.approx(0.6) and relaxed.risk <= 0.25
    assert relaxed.coverage > point.coverage


def test_select_threshold_falls_back_to_most_conservative():
    point = select_threshold(np.array([0.9, 0.8]), np.array([False, False]), target_risk=0.1)
    assert point.threshold == pytest.approx(0.9)


def test_select_threshold_validates_input():
    with pytest.raises(ValueError):
        select_threshold(CONF, CORRECT, target_risk=1.5)
    with pytest.raises(ValueError):
        select_threshold(np.array([]), np.array([]))


def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(conf, np.array([1, 1, 0, 0])) == pytest.approx(0.0)
    assert expected_calibration_error(conf, np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_macro_f1_counts_missing_class_as_zero():
    y_true = np.array(["a", "a", "b", "b"])
    y_pred = np.array(["a", "a", "a", "a"])
    assert macro_f1(y_true, y_pred, ["a", "b"]) == pytest.approx((2 / 3 + 0) / 2)


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    values = np.array([1.0] * 70 + [0.0] * 30)
    low, high = bootstrap_ci(lambda idx: float(values[idx].mean()), len(values), n_boot=500)
    again = bootstrap_ci(lambda idx: float(values[idx].mean()), len(values), n_boot=500)
    assert (low, high) == again
    assert low < 0.7 < high
