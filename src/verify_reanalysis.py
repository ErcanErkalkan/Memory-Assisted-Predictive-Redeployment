"""Read one accompanying evidence ZIP without executing its embedded code."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import scale_app as app
else:
    import scale_app as app

# Same objective matrices and analytical witnesses in the compact and complete supplements.
EVIDENCE = {
    "56e6cb3744c1f09cbb74471a45d52a1f2ec83004bf512222bcef64ed0e090883": "compact",
    "d5cbb7c919a94cf73052fed6f8fa6514bff1e899f64531489bf71677e56aae40": "complete",
}
TOL = 2e-12


def check(archive, staging=None):
    kind = EVIDENCE.get(app.digest(archive))
    if kind is None:
        raise ValueError(
            "Select the original compact or complete experiment ZIP, not the outer submission ZIP."
        )
    with zipfile.ZipFile(archive) as z:
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            h, member = line.split("  ", 1)
            if hashlib.sha256(z.read(member)).hexdigest() != h:
                raise ValueError(f"Unexpected digest for {member}")

        def table(stem):
            return pd.read_csv(
                io.BytesIO(z.read("result/" + stem + ".csv")), float_precision="round_trip"
            )

        def arrays(name):
            return np.load(io.BytesIO(z.read(name + ".npz")), allow_pickle=False)

        # Reconstruct the front even if the experiment was not rerun locally.
        fronts = {}
        with arrays("D30_fronts") as ref:
            for s in app.SCENARIOS:
                np.testing.assert_array_equal(ref[s + "_box"], app.BOX[s])
                for t in range(app.T):
                    X, F, _, _, _ = app.analytical_front(s, t)
                    np.testing.assert_allclose(X, ref[s + "_X"][t], rtol=0, atol=TOL)
                    np.testing.assert_allclose(F, ref[s][t], rtol=0, atol=TOL)
                    fronts[s, t] = F
        saved = json.loads((app.ROOT / "results/statistics/scale_app_seed_means.json").read_text())
        states = table("D30_states").set_index(["scenario", "seed", "arm", "state"]).sort_index()
        if len(states) != 2400 or not states.index.is_unique or not states.FE.eq(700).all():
            raise ValueError("Unexpected D30 ledger")
        with arrays("D30_objectives") as pop:
            for row in saved:
                s, j, c = row["scenario"], row["seed"], row["arm"]
                key = f"{s}__{j}__{c}"
                F = pop[key]
                if F.shape != (10, 100, 2):
                    raise ValueError(f"Unexpected population in {key}")
                if staging is not None:
                    with np.load(staging / app.BLOCKS / (key + ".npz"), allow_pickle=False) as trial:
                        np.testing.assert_allclose(trial["endpoints"][:, :, 30:], F, atol=TOL, rtol=0)
                        if kind == "complete":
                            with arrays("solutions/" + key) as original:
                                np.testing.assert_allclose(
                                    trial["endpoints"], original["endpoints"], atol=TOL, rtol=0
                                )
                scores = np.stack(
                    [app.oracle_metric(f, fronts[s, t], app.BOX[s]) for t, f in enumerate(F)]
                )
                expected = states.loc[(s, j, c), ["HV", "IGD"]].sort_index().to_numpy()
                np.testing.assert_allclose(scores, expected, atol=TOL, rtol=0)
                np.testing.assert_allclose(scores.mean(0), [row["HV"], row["IGD"]], atol=TOL, rtol=0)
        tests = pd.DataFrame(
            json.loads((app.ROOT / "results/statistics/scale_app_tests.json").read_text())
        )
        keys = ["scenario", "comparator", "metric"]
        linked = tests.merge(
            table("D30_analytic_tests"), on=keys, validate="one_to_one", suffixes=("", "_zip")
        )
        if len(linked) != 12:
            raise ValueError("Expected the joint family of 12 tests")
        for col in ("mean", "sd", "p", "p_holm", "rank_biserial"):
            np.testing.assert_allclose(linked[col], linked[col + "_zip"], atol=TOL, rtol=0)
        print(
            f"{kind} supplement verified. 20 reference sets, 2400 state scores and 12 paired comparisons."
        )
        # These are ledger comparisons, not inferences about historical call paths.
        for stem in ("D30_replay", "D10_nominal", "D10_ablation", "D10_pps"):
            df = table(stem + "_check")
            match = ((df.HV - df.HV_old).abs() <= TOL) & ((df.IGD - df.IGD_old).abs() <= TOL)
            print(stem, "matches on both archived indicators", int(match.sum()), "of", len(df))
        paired = table("D10_paired_sensitivity")
        print("D10 decision changes by comparison group")
        print(paired.classification.ne(paired.archived).groupby(paired.comparator).sum().to_string())
        counts = table("permutation_decisions")
        print(
            "Sign-flip decisions agreeing with signed-rank decisions",
            int(counts.agree.sum()),
            "of",
            len(counts),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--staging", type=Path, help="Optional output directory from scale_app.py")
    args = cli.parse_args()
    check(args.archive, args.staging)
