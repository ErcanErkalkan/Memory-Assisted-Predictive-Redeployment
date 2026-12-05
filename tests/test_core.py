"""Core unit tests for benchmark equations, Pareto rank/HV/IGD oracles, statistics, and PPS logic."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_results
import cec_report
import noise_forks
import pps_matched
import verify_statistics_independent as vsi


def test_cec_report_df1_to_df14_finite_and_bounds():
    rng = np.random.default_rng(12345)
    for df_id in range(1, 15):
        lo, hi = cec_report.bounds(df_id, 10)
        assert lo.shape == (10,) and hi.shape == (10,) and np.all(lo < hi)
        X = lo + rng.random((20, 10)) * (hi - lo)
        F = cec_report.objectives(df_id, X, 0.4)
        expected_m = 3 if df_id >= 10 else 2
        assert F.shape == (20, expected_m)
        assert np.isfinite(F).all()


def test_rank_first_order_statistic_and_hv_counterexample():
    pool_f = np.array([
        [0.1, 0.9], [0.5, 0.5], [0.9, 0.1],
        [0.6, 0.8], [0.7, 0.6], [0.8, 0.9],
    ])
    ranks = noise_forks.rank_oracle(pool_f)
    assert np.array_equal(ranks, np.array([0, 0, 0, 1, 1, 2]))
    hv1, igd1 = noise_forks.oracle_metric(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]), np.array([4.0, 4.0]))
    hv2, igd2 = noise_forks.oracle_metric(np.array([[2.0, 1.0]]), np.array([[1.0, 2.0]]), np.array([4.0, 4.0]))
    assert abs(hv1 - hv2) < 1e-14 and abs(hv1 - 6.0 / 16.0) < 1e-14
    assert abs(igd1 - 0.0) < 1e-14 and abs(igd2 - np.sqrt(2.0)) < 1e-14


def test_holm_and_signed_rank_independent_agreement():
    p = np.array([0.004, 0.02, 0.015, 0.30, 0.001])
    h1 = analyze_results.holm(p)
    h2 = vsi.independent_holm(p)
    np.testing.assert_allclose(h1, h2, atol=1e-14, rtol=0)

    d = np.array([0.12, -0.04, 0.31, 0.08, 0.22, -0.01, 0.19, 0.05, 0.14, 0.27])
    exact, asym, rb = analyze_results.signed_rank_permutation(d)
    p_ind, rb_ind = vsi.independent_wilcoxon_and_rb(d)
    assert abs(rb - rb_ind) < 1e-14
    assert abs(exact - p_ind) < 1e-10


def test_pps_autoregression_and_boundary_repair():
    centers = np.array([[0.1 * t, 0.2 * t] for t in range(1, 6)], dtype=float)
    pred, var = pps_matched.fit_autoregression(centers, order=2)
    assert pred.shape == (2,) and np.isfinite(pred).all() and np.all(var >= 0)
    repaired = pps_matched.repair_from_parent(np.array([[-0.4, 1.6]]), np.array([[0.2, 0.8]]), 0.0, 1.0)
    np.testing.assert_allclose(repaired, np.array([[0.1, 0.9]]), atol=1e-14)
