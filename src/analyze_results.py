"""Produce traceable statistics from the archived and new trajectory records."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, mannwhitneyu, norm, rankdata, studentized_range, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_DRAWS = 10_000
GRID_KEYS = ["scenario", "seed", "arm"]


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    for j, ix in enumerate(order):
        manual = max(p[k] * (len(p) - i) for i, k in enumerate(order[:j + 1]))
        assert abs(adjusted[ix] - min(1, manual)) < 1e-14
    return adjusted


def signed_rank_permutation(delta):
    values = delta[delta != 0]
    rank = rankdata(abs(values))
    rank2 = np.rint(2 * rank).astype(int)
    weights = np.zeros(rank2.sum() + 1, dtype=np.int64)
    weights[0] = 1
    end = 0
    for r in rank2:
        weights[r:end + 1 + r] += weights[:end + 1].copy()
        end += r
    assert weights.sum() == 2 ** len(values)
    statistic = rank2[values > 0].sum()
    distance = abs(2 * statistic - end)
    exact = weights[abs(2 * np.arange(end + 1) - end) >= distance].sum() / (2 ** len(values))
    if not end:
        return 1.0, 1.0, 0.0
    asym = wilcoxon(delta, method="asymptotic").pvalue
    expected = 2 * norm.sf(abs((rank[values > 0].sum() - rank.sum() / 2) / (np.linalg.norm(rank) / 2)))
    assert abs(asym - expected) < 2e-12
    if len(values) == len(delta) and len(np.unique(rank)) == len(values):
        assert abs(wilcoxon(delta, method="exact").pvalue - exact) < 2e-12
    return float(exact), float(asym), float((2 * statistic - end) / end)


def describe(delta):
    return dict(n=len(delta), mean=float(np.mean(delta)), sd=float(np.std(delta, ddof=1)),
                median=float(np.median(delta)), q1=float(np.quantile(delta, .25)),
                q3=float(np.quantile(delta, .75)), minimum=float(min(delta)), maximum=float(max(delta)))


def paired(a, b, key):
    d = np.asarray(a) - np.asarray(b)
    if len(d) != 30 or not np.isfinite(d).all():
        raise ValueError(f"Expected 30 finite paired seed means: {key}")
    exact, asym, effect = signed_rank_permutation(d)
    wins, losses = np.count_nonzero(d > 0), np.count_nonzero(d < 0)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little"))
    c = np.quantile(d[rng.integers(len(d), size=(BOOTSTRAP_DRAWS, len(d)))].mean(axis=1), [.025, .975])
    return dict(**describe(d), p=exact, p_asymptotic=asym, rank_biserial=effect,
                wins=wins, ties=len(d)-wins-losses, losses=losses,
                sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1,
                bootstrap_low=c[0], bootstrap_high=c[1])


def write(frame, directory, name):
    frame.to_csv(directory / (name + ".csv"), index=False)
    (directory / (name + ".json")).write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")


def noise(staging, destination):
    folder = staging / "final_noise_blocks"
    checkpoints = pd.read_csv(folder / "all_checkpoints.csv")
    block = pd.read_csv(folder / "block_ledger.csv")
    end = checkpoints[checkpoints.logical_FE.eq(240)]
    assert end.groupby(["scenario", "seed", "noise", "arm"]).size().eq(9).all()
    assert end.groupby(["scenario", "noise", "arm"]).seed.nunique().eq(30).all()
    outcome = ["HV", "IGD", "HV_AUC", "IGD_AUC", "degraded_admitted", "predicted_admitted", "time_observed_FE", "right_censored"]
    keys = ["scenario", "seed", "noise", "arm", "pilot"]
    grouped = end.groupby(keys, as_index=False)
    units = grouped[outcome].mean()
    sums = grouped[["degraded_admitted", "predicted_admitted"]].sum()
    units["degraded_rate"] = sums.degraded_admitted / sums.predicted_admitted.replace(0, np.nan)
    write(units, destination, "noise_seed_means")
    tests, descriptions, sensitivity = [], [], []
    for (scenario, eta), group in units.groupby(["scenario", "noise"]):
        a = group.pivot(index="seed", columns="arm", values=outcome + ["degraded_rate"])
        exact = block[(block.scenario == scenario) & (block.original_hash_mismatches == 0)].seed
        for metric in ("HV", "IGD"):
            direction = 1 if metric == "HV" else -1
            plus, minus = direction * a[metric].filtered.to_numpy(), direction * a[metric].direct.to_numpy()
            key = (scenario, float(eta), metric)
            tests.append(dict(scenario=scenario, noise=eta, metric=metric, **paired(plus, minus, key)))
            d = pd.Series(plus-minus, index=a.index).loc[a.index.intersection(exact)]
            sensitivity.append(dict(scenario=scenario, noise=eta, metric=metric, n=len(d),
                                    mean_favorable_delta=d.mean() if len(d) else None))
        for arm, g in group.groupby("arm"):
            for metric in outcome + ["degraded_rate"]:
                x = g[metric].dropna().to_numpy()
                details = describe(x) if len(x) > 1 else {"n": len(x), "mean": x[0] if len(x) else None}
                descriptions.append(dict(scenario=scenario, noise=eta, arm=arm, metric=metric, undefined=30-len(x), **details))
    frame = pd.DataFrame(tests)
    assert len(frame) == 48
    frame["p_holm"] = holm(frame.p)
    write(frame, destination, "noise_endpoint_tests")
    write(pd.DataFrame(sensitivity), destination, "noise_exact_hash_sensitivity")
    write(pd.DataFrame(descriptions), destination, "noise_descriptive")
    curve = checkpoints.groupby(["scenario", "noise", "arm", "offspring_FE", "seed"], as_index=False)[["HV", "IGD"]].mean()
    curve.groupby(["scenario", "noise", "arm", "offspring_FE"], as_index=False).agg(
        HV_mean=("HV","mean"), HV_std=("HV","std"), IGD_mean=("IGD","mean"), IGD_std=("IGD","std"),
    ).to_csv(destination / "noise_recovery_curves.csv", index=False)
    cross = end.pivot(index=["scenario", "seed", "noise", "state"], columns="arm", values=["degraded_admitted", "degraded_rate"])
    delta = cross.degraded_admitted.filtered - cross.degraded_admitted.direct
    new = block[~block.pilot]
    result = dict(seeds=len(block), new_seeds=len(new), pairs=len(cross), new_pairs=len(new)*36,
                  new_physical_FE=int(new.physical_FE.sum()), reused_pilot_FE=int(block[block.pilot].physical_FE.sum()),
                  logical_FE=int(block.logical_FE.sum()), offline_oracle_checks=int(block.oracle_objective_vector_checks.sum()),
                  offline_archive_FE_new=int(new.offline_archive_FE.sum()),
                  max_metric_error=float(block.max_metric_error.max()),
                  original_hash_mismatches=int(block.original_hash_mismatches.sum()),
                  count_lower=int(np.count_nonzero(delta < 0)), count_equal=int(np.count_nonzero(delta == 0)),
                  count_higher=int(np.count_nonzero(delta > 0)),
                  zero_prediction_arm_event=int(end.predicted_admitted.eq(0).sum()),
                  minimum_holm=float(frame.p_holm.min()), adjusted_significant=int(frame.p_holm.lt(.05).sum()))
    (destination / "noise_validation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def grid(staging, destination):
    protocol = json.loads((ROOT / "protocols/main_protocol.json").read_text())
    new = []
    columns = ["parent", "proposal", "archive", "offspring", "FE", "calls", "archive_rows", "history_rows",
               "admit_elite", "admit_recent", "admit_transfer", "admit_prediction", "admit_random", "HV", "IGD"]
    timings = []
    for path in sorted((staging / "final_nominal_blocks").glob("*.npz")):
        scenario, seed, arm = path.stem.split("__")
        with np.load(path, allow_pickle=False) as data:
            f = pd.DataFrame(data["rows"], columns=columns).assign(scenario=scenario, seed=int(seed), arm=arm, state=np.arange(10))
            f["init_hash"], f["pool_hash"] = data["initial_hash"].item(), data["pool_hashes"]
            timings.append(dict(scenario=scenario, seed=int(seed), arm=arm,
                                cpu_seconds=float(data["cpu_seconds"]), wall_seconds=float(data["wall_seconds"])))
        new.append(f)
    if len(new) != 2280:
        raise ValueError(f"Nominal grid incomplete: {len(new)} / 2280 trajectory blocks")
    new_states = pd.concat(new, ignore_index=True)
    assert new_states.FE.eq(280).all()
    assert new_states[["parent", "proposal", "archive", "offspring"]].sum(axis=1).eq(new_states.FE).all()
    new_states.to_csv(destination / "nominal_new_state_ledger.csv", index=False)
    write(pd.DataFrame(timings), destination, "nominal_runtime")
    for path in ("R32_APP_Matched_FE_Evidence", "R34_FDA_DF_Matched_FE_Evidence"):
        f = pd.read_csv(staging / path / "state_ledger.csv").rename(columns={"IGD_native": "IGD", "initial_hash": "init_hash"})
        new.append(f)
    combined = pd.concat(new, ignore_index=True)
    assert len(combined) == 30_000 and not combined.duplicated(GRID_KEYS + ["state"]).any()
    assert combined.groupby(["scenario", "seed"]).init_hash.nunique().eq(1).all()
    for scenario, f in combined[combined.state.eq(1)].groupby("scenario"):
        a = f.pivot(index="seed", columns="arm", values="pool_hash")
        assert a.filtered.eq(a.direct).all(), scenario
    units = combined.groupby(GRID_KEYS, as_index=False)[["HV", "IGD"]].mean()
    write(units, destination, "nominal_seed_means")
    units.groupby(["scenario", "arm"])[["HV", "IGD"]].agg(["mean", "std", "median", "min", "max"]).to_csv(destination / "nominal_descriptive.csv")
    tests = []
    for scenario, f in units.groupby("scenario"):
        a = f.pivot(index="seed", columns="arm", values=["HV", "IGD"])
        for cmp in ["direct", "memory_random", "local_rank_control", "pymoo_nsga2_scheduled"]:
            for metric in ["HV", "IGD"]:
                x, y = a[metric].filtered.to_numpy(), a[metric][cmp].to_numpy()
                d = 1 if metric == "HV" else -1
                key = (scenario, cmp, metric)
                family = "library" if cmp == "pymoo_nsga2_scheduled" else ("new_local" if scenario in protocol["scenarios"] else "archived_local_reanalysis")
                mw = mannwhitneyu(d*x, d*y, alternative="two-sided")
                cliff = (np.sign(d * (x[:, None]-y))).mean()
                assert np.isclose(cliff, 2*mw.statistic/(len(x)*len(y))-1)
                tests.append(dict(scenario=scenario, comparator=cmp, metric=metric, family=family,
                                  **paired(d*x, d*y, key), mann_whitney_p=mw.pvalue, cliffs_delta=cliff))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby("family").p.transform(holm)
    tests["mann_whitney_holm_sensitivity"] = tests.groupby("family").mann_whitney_p.transform(holm)
    write(tests, destination, "nominal_tests")
    global_ranks, posthoc = [], []
    for metric, sign in {"HV": -1, "IGD": 1}.items():
        pivot = units.groupby(["scenario", "arm"])[metric].mean().unstack()
        ranks = (sign * pivot).rank(axis=1)
        families = ranks.groupby(ranks.index.str.replace(r"-(HF|LF|HS)$", "", regex=True)).mean()
        family_ranks = families.rank(axis=1)
        means = family_ranks.mean()
        stats = friedmanchisquare(*family_ranks.to_numpy().T)
        for arm, rank in means.items():
            global_ranks.append(dict(metric=metric, arm=arm, mean_family_rank=rank, family_count=len(families),
                                     statistic=stats.statistic, exploratory_p=stats.pvalue))
        k,n = len(means),len(families)
        denom = np.sqrt(k*(k+1)/(6*n))
        for a,b in itertools.combinations(means.index,2):
            q = np.sqrt(2)*abs(means[a]-means[b])/denom
            posthoc.append(dict(metric=metric,arm_a=a,arm_b=b,groups=k,families=n,
                                method="exploratory Nemenyi on base-family ranks",
                                p=float(studentized_range.sf(q,k,np.inf))))
    write(pd.DataFrame(global_ranks), destination, "nominal_family_ranks")
    write(pd.DataFrame(posthoc), destination, "nominal_nemenyi")
    report = dict(new_trajectories=len(new_states)//10, unique_nominal_trajectories=len(units),
                  new_FE=int(new_states.FE.sum()), unique_nominal_FE=int(combined.FE.sum()),
                  significant={k: int(g.p_holm.lt(.05).sum()) for k,g in tests.groupby("family")})
    (destination / "nominal_validation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def controlled_grid(staging, destination, prefix):
    protocol = json.loads((ROOT / f"protocols/{prefix}_protocol.json").read_text())
    rows = []
    for path in sorted((staging / f"final_{prefix}_blocks").glob("*.npz")):
        scenario, seed, arm = path.stem.split("__")
        with np.load(path, allow_pickle=False) as data:
            ledger = data["rows"]
            assert ledger[:, 4].sum() == 2800
            assert np.array_equal(ledger[:, :4].sum(axis=1), ledger[:, 4])
            row = dict(scenario=scenario, seed=int(seed), arm=arm, FE=int(ledger[:, 4].sum()),
                       initialization_and_parent_FE=int(ledger[:, 0].sum()), pool_FE=int(ledger[:, 1].sum()),
                       archive_FE=int(ledger[:, 2].sum()), offspring_FE=int(ledger[:, 3].sum()),
                       HV=ledger[:, -2].mean(), IGD=ledger[:, -1].mean(), initial_hash=data["initial_hash"].item(),
                       first_change_pool=data["pool_hashes"][1])
            rows.append(row)
    expected = len(protocol["scenarios"]) * protocol["seeds_per_case"] * len(protocol["arms"])
    if len(rows) != expected:
        raise ValueError(f"{prefix} incomplete: {len(rows)} / {expected}")
    units = pd.DataFrame(rows)
    assert units.groupby(["scenario", "seed"]).initial_hash.nunique().eq(1).all()
    common = units.pivot(index=["scenario", "seed"], columns="arm", values="first_change_pool")
    assert common.filtered.eq(common.direct).all()
    write(units, destination, prefix+"_seed_means")
    tests = []
    for scenario, group in units.groupby("scenario"):
        values = group.pivot(index="seed", columns="arm", values=["HV", "IGD"])
        for arm in protocol["arms"]:
            if arm == "filtered":
                continue
            for metric, direction in (("HV", 1), ("IGD", -1)):
                key = (scenario, arm, metric)
                tests.append(dict(scenario=scenario, comparator=arm, metric=metric,
                                  **paired(direction*values[metric].filtered, direction*values[metric][arm], key)))
    frame = pd.DataFrame(tests)
    frame["p_holm"] = holm(frame.p)
    write(frame, destination, prefix+"_tests")
    report = dict(trajectories=len(units), optimizer_FE=int(units.FE.sum()),
                  adjusted_significant=int(frame.p_holm.lt(.05).sum()),
                  filtered_favorable=int((frame.p_holm.lt(.05) & frame["mean"].gt(0)).sum()))
    (destination / (prefix+"_validation_summary.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "results/statistics")
    p.add_argument("--family", choices=("noise", "grid", "ablation", "three_objective", "all"), default="all")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.family in {"noise", "all"}:
        noise(a.staging, a.output)
    if a.family in {"grid", "all"}:
        grid(a.staging, a.output)
    if a.family in {"ablation", "all"}:
        controlled_grid(a.staging, a.output, "ablation")
    if a.family in {"three_objective", "all"}:
        controlled_grid(a.staging, a.output, "three_objective")
