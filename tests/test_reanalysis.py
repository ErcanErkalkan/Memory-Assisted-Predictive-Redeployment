"""Regression checks for D30 references, exact ties and the current test family."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import scale_app as app
import v0_dynamic_prr_core as core
from analytical import analytical_front
from noise_forks import digest, rank_oracle
from ranking import front_ranks_2d
from verify_statistics_independent import independent_holm


def test_identical_pairs_keep_first_rank_and_survive():
    assert core.front_ranks_2d is front_ranks_2d
    assert app.local_engine().ranks is front_ranks_2d
    assert core.front_ranks_2d(np.array([[0, 1], [0, 1]])).tolist() == [0, 0]
    pool = np.array(
        [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]
    )
    assert set(core.environmental_select_indices(pool, 4)) == {0, 1, 2, 4}
    np.testing.assert_array_equal(front_ranks_2d(pool), rank_oracle(pool))


def test_strict_layers_against_direct_dominance():
    # Includes genuinely distinct pairs that differ by much less than 1e-12.
    examples = [
        np.array(
            [
                [0.0, 1.0],
                [0.5, 0.5],
                [1.0, 0.0],
                [2.0, 0.0],
                [0.0, 1.0],
                [3.0, 3.0],
                [4.0, 4.0],
                [5.0, 5.0],
            ]
        ),
        np.array([[0, 1], [0, 1 - 1e-14], [1, 0], [1, 0], [0.9, 0.8]]),
    ]
    for i in range(500):
        shape = (1 + i % 100, 2)
        g = np.random.default_rng(i)
        examples.append(g.integers(0, 9, shape) if i % 2 else g.random(shape))
    for F in examples:
        truth = rank_oracle(F)
        np.testing.assert_array_equal(front_ranks_2d(F), truth)
        n = max(1, len(F) // 2)
        sel = core.environmental_select_indices(F, n)
        np.testing.assert_array_equal(np.sort(truth[sel]), np.sort(truth)[:n])


@pytest.mark.parametrize("scenario", app.SCENARIOS)
def test_analytical_references(scenario):
    for state in range(app.T):
        X, F, _, _, err = analytical_front(scenario, state)
        assert X.shape == (1001, 30) and F.shape == (1001, 2)
        assert err < 2e-12 and np.all((X >= 0) & (X <= 1))
        np.testing.assert_array_equal(core.eval_objectives(X, scenario, state, 10, count=False), F)
        assert np.all(np.diff(F[:, 0]) > 0) and np.all(np.diff(F[:, 1]) < 0)
        d = F[:, 0] - F[:, 1]
        np.testing.assert_allclose(d, np.linspace(d[0], d[-1], 1001), atol=1e-12, rtol=0)
        assert not np.any(front_ranks_2d(F))
    np.testing.assert_array_equal(app.app_d30_reference(scenario, 9), F)


def test_corrected_results_preserve_joint_family():
    def read(name):
        return json.loads((ROOT / "results/statistics" / ("scale_app_" + name + ".json")).read_text())

    runs, tests, summary = read("seed_means"), read("tests"), read("validation_summary")
    assert summary["protocol_sha256"] == digest(app.PROTOCOL)
    index = {(r["scenario"], r["arm"], r["seed"]): r for r in runs}
    assert len(index) == len(runs) == 240
    assert all(r["FE"] == 7000 for r in runs)
    assert sum(r["FE"] for r in runs) == 1680000
    pvalues = []
    for row in tests:
        s, c, m = row["scenario"], row["comparator"], row["metric"]
        pair = np.array([index[s, "filtered", j][m] - index[s, c, j][m] for j in app.SEEDS])
        assert len(np.unique(np.abs(pair))) == 30 and np.all(pair != 0)
        pvalues.append(wilcoxon(pair, method="exact", alternative="two-sided").pvalue)
    assert len(tests) == 12
    adjusted = np.asarray(independent_holm(pvalues))
    np.testing.assert_allclose(adjusted, [r["p_holm"] for r in tests], atol=2e-12, rtol=0)
    assert (adjusted < 0.05).sum() == 6
    assert sum(r["mean"] > 0 and r["p_holm"] < 0.05 for r in tests) == 5
