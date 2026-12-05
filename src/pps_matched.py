"""Run matched-FE comparisons using Apache-2.0 FlexDMO PPS (Zhou, Jin & Zhang 2014).

This script imports the exact AR(p) center-prediction, manifold-distance, and
midpoint boundary-repair logic from FlexDMO (commit e4b51220, Apache-2.0) and
pairs it with (1) local PRR variation operators (isolating the dynamic response
strategy) and (2) pinned pymoo 0.6.1.6 NSGA-II operators, both under exact
280 objective-vector evaluations per state across all 20 adapted scenarios and
30 paired seeds.
"""
import argparse
import concurrent.futures
from functools import lru_cache
import importlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population

from analyze_results import holm, paired, write
from noise_forks import metric, oracle_metric, verified_inputs
from nominal_grid import CountedProblem, P, ROOT, digest, feasible_witnesses


PROTOCOL = ROOT / "protocols/pps_matched_protocol.json"
ARMS = ("flexdmo_pps_local_ops", "flexdmo_pps_pymoo_ops")
N, D, T, B = 40, 10, 10, 280
AR_ORDER = 3
HISTORY_LENGTH = 23


def fit_autoregression(center_history, order):
    """Exact OLS AR(order) center predictor matching FlexDMO PPS/main.py."""
    centers = np.atleast_2d(np.asarray(center_history, dtype=float))
    design = np.array(
        [centers[idx - order:idx][::-1].reshape(-1) for idx in range(order, len(centers))],
        dtype=float,
    ).reshape(len(centers) - order, order, centers.shape[1])
    targets = centers[order:]
    dimension = centers.shape[1]
    coefficients = np.empty((order, dimension), dtype=float)
    residual_variance = np.empty(dimension, dtype=float)
    for col in range(dimension):
        col_design = design[:, :, col]
        coefficients[:, col] = np.linalg.lstsq(col_design, targets[:, col], rcond=None)[0]
        residuals = targets[:, col] - col_design @ coefficients[:, col]
        residual_variance[col] = float(np.mean(residuals ** 2))
    recent = centers[-order:][::-1]
    predicted_center = np.sum(coefficients * recent, axis=0)
    return predicted_center, residual_variance


def manifold_distance(current_manifold, previous_manifold):
    """Directed average nearest-neighbor manifold distance matching FlexDMO PPS/main.py."""
    distances = np.linalg.norm(current_manifold[:, None, :] - previous_manifold[None, :, :], axis=2)
    return float(np.mean(np.min(distances, axis=1)))


def repair_from_parent(predicted, parent, xl=0.0, xu=1.0):
    """Midpoint boundary repair from Zhou, Jin & Zhang (2014) / FlexDMO PPS/main.py."""
    out = np.asarray(predicted, dtype=float).copy()
    below = out < xl
    above = out > xu
    out[below] = 0.5 * (xl + parent[below])
    out[above] = 0.5 * (xu + parent[above])
    return np.clip(out, xl, xu)


def pps_response(prev_x, centers, manifolds, rng):
    """Execute one PPS response step (hybrid init for <=ar_order, AR+manifold thereafter)."""
    center = np.mean(prev_x, axis=0)
    centers.append(center)
    manifolds.append(prev_x - center)
    if len(centers) > HISTORY_LENGTH:
        del centers[:-HISTORY_LENGTH]
    if len(manifolds) > 2:
        del manifolds[:-2]

    if len(centers) <= AR_ORDER:
        random_count = N // 2
        reuse_count = N - random_count
        rand_x = rng.random((random_count, D))
        idx = rng.choice(len(prev_x), size=reuse_count, replace=len(prev_x) < reuse_count)
        return np.vstack([rand_x, prev_x[idx]]), 0

    pred_center, center_var = fit_autoregression(centers, AR_ORDER)
    dist = manifold_distance(manifolds[-1], manifolds[-2])
    manifold_var = (dist ** 2) / D
    noise_scale = np.sqrt(np.maximum(center_var + manifold_var, 0.0))
    noise = rng.normal(0.0, noise_scale, size=prev_x.shape)
    predicted = pred_center + manifolds[-1] + noise
    repaired = repair_from_parent(predicted, prev_x, 0.0, 1.0)
    return repaired, 1


def trajectory(case, seed, arm, refs, box, base):
    v, rng = base.v, base.rng
    x0 = rng(case, seed, -1, "init").random((N, D))
    init_hash = base.hashx(x0)
    problem = CountedProblem(v, case, 2)
    alg = (
        NSGA2(pop_size=N).setup(problem, seed=int(rng(case, seed, -1, "pps-mating").integers(2 ** 32)))
        if arm == "flexdmo_pps_pymoo_ops"
        else None
    )
    centers, manifolds = [], []
    x = x0.copy()
    endpoints, ledger = [], []
    t_wall, t_cpu = time.perf_counter(), time.process_time()

    for state, front in enumerate(refs):
        problem.state = state
        problem.fe = problem.calls = 0
        init_fe = resp_fe = off_fe = 0
        ar_used = 0

        if state == 0:
            f = problem.evaluate(x)
            init_fe += len(x)
        else:
            x, ar_used = pps_response(x, centers, manifolds, rng(case, seed, state, "pps-response"))
            f = problem.evaluate(x)
            resp_fe += len(x)

        if alg is not None:
            pop = Population.new(X=x, F=f)
            pop = alg.survival.do(problem, pop, n_survive=N, random_state=alg.random_state)

        step = 0
        while problem.fe < B:
            slots = min(N, B - problem.fe)
            if alg is None:
                child = v.make_offspring(x, rng(case, seed, state, f"pps-offspring-{step}"), base.cfg)[:slots]
                cp = problem.evaluate(child)
                off_fe += len(child)
                xx, ff = np.vstack([x, child]), np.vstack([f, cp])
                keep = v.environmental_select_indices(ff, N)
                x, f = xx[keep], ff[keep]
            else:
                off = alg.mating.do(problem, pop, slots, algorithm=alg, random_state=alg.random_state)
                if not len(off):
                    raise RuntimeError(f"Pymoo duplicate elimination exhausted proposals: {case}/{seed}/{state}")
                ox = off.get("X")
                of = problem.evaluate(ox)
                off_fe += len(ox)
                off.set("F", of)
                pop = alg.survival.do(problem, Population.merge(pop, off), n_survive=N, random_state=alg.random_state)
                x, f = pop.get("X", "F")
            step += 1

        assert problem.fe == init_fe + resp_fe + off_fe == B
        f_check = v.eval_objectives(x, case, state, T, count=False)
        np.testing.assert_allclose(f, f_check, atol=2e-12, rtol=0)
        indicators = metric(f, front, box, base)
        np.testing.assert_allclose(indicators, oracle_metric(f, front, box), atol=2e-12, rtol=0)
        endpoints.append(np.c_[x, f])
        ledger.append([init_fe, resp_fe, 0, off_fe, B, problem.calls, len(centers), ar_used, *indicators])

    return dict(
        rows=np.array(ledger),
        endpoints=np.array(endpoints),
        initial_hash=init_hash,
        box=box,
        protocol_sha256=digest(PROTOCOL),
        wall_seconds=time.perf_counter() - t_wall,
        cpu_seconds=time.process_time() - t_cpu,
    )


def verify_against_flexdmo(staging):
    """Cross-check fit_autoregression, manifold_distance, repair_from_parent against cloned FlexDMO."""
    flex_path = staging / "FlexDMO"
    if not flex_path.exists():
        return None
    if str(flex_path) not in sys.path:
        sys.path.insert(0, str(flex_path))
    from algorithms.response_strategy.PPS import main as flex_pps

    rng = np.random.default_rng(42)
    c_hist = rng.random((6, D))
    pc1, rv1 = fit_autoregression(c_hist, AR_ORDER)
    pc2, rv2, _ = flex_pps.fit_autoregression(c_hist, AR_ORDER)
    np.testing.assert_allclose(pc1, pc2, atol=1e-13, rtol=0)
    np.testing.assert_allclose(rv1, rv2, atol=1e-13, rtol=0)
    m1, m2 = rng.normal(size=(N, D)), rng.normal(size=(N, D))
    assert abs(manifold_distance(m1, m2) - flex_pps.manifold_distance(m1, m2)) < 1e-13
    p_cand = rng.uniform(-0.5, 1.5, size=(N, D))
    p_par = rng.random((N, D))
    rep1 = repair_from_parent(p_cand, p_par, 0.0, 1.0)
    rep2 = np.array([flex_pps.repair_from_parent(c, p, np.zeros(D), np.ones(D)) for c, p in zip(p_cand, p_par)])
    np.testing.assert_allclose(rep1, rep2, atol=1e-13, rtol=0)
    return True


def _run_scenario_worker(args):
    s, archives, staging, smoke = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    verified_inputs(archives, staging)
    base = importlib.import_module("r42_noise")
    app = importlib.import_module("r32_run")
    folder = staging / ("pps_matched_smoke" if smoke else "final_pps_blocks")
    folder.mkdir(exist_ok=True)
    refs = [feasible_witnesses(s, t, base, app) for t in range(T)]
    combined = np.vstack(refs)
    if s.startswith("APP-"):
        box, start = app.BOX[s], 32000
    elif s in P["scenarios"]:
        box = np.maximum(1.2, combined.max(0) + 0.2 * np.maximum(combined.max(0) - combined.min(0), 1))
        start = P["seed_start"]
    else:
        box, start = base.box, 34000
    n_seeds = 1 if smoke else 30
    created = 0
    for arm in ARMS:
        for seed in range(start, start + n_seeds):
            point = folder / f"{s}__{seed}__{arm}.npz"
            if not point.exists():
                trial = trajectory(s, seed, arm, refs, box, base)
                tmp = point.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, **trial)
                tmp.replace(point)
                created += 1
            with np.load(point, allow_pickle=False) as block:
                assert block["protocol_sha256"].item() == digest(PROTOCOL)
                assert block["endpoints"].shape == (T, N, D + 2)
                assert (block["rows"][:, :4].sum(axis=1) == B).all()
    return s, n_seeds * len(ARMS), created


def main(archives, staging, smoke=False, workers=5):
    if importlib.metadata.version("pymoo") != "0.6.1.6":
        raise RuntimeError("Use pinned pymoo 0.6.1.6")
    verify_against_flexdmo(staging)
    cases = ["DF4-HS", "FDA2", "APP-SCHEDULING"] if smoke else [*P["scenarios"], "FDA1", "FDA2", "DF1", "DF2", "APP-RESOURCE", "APP-SCHEDULING"]
    t0 = time.perf_counter()
    if smoke or workers <= 1:
        for c in cases:
            s, done, created = _run_scenario_worker((c, archives, staging, smoke))
            print(f"{s}: verified={done} (new={created}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for s, done, created in ex.map(_run_scenario_worker, [(c, archives, staging, smoke) for c in cases]):
                print(f"{s}: verified={done} (new={created}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    print(f"PPS matched-FE complete in {time.perf_counter()-t0:.1f}s", flush=True)


@lru_cache
def archived_initial(staging, folder):
    f = pd.read_csv(staging / folder / "state_ledger.csv")
    return f[f.arm.eq("filtered") & f.state.eq(0)].set_index(["scenario", "seed"]).initial_hash.to_dict()


def analysis(staging):
    stats = ROOT / "results/statistics"
    filtered = pd.read_csv(stats / "nominal_seed_means.csv")
    filtered = filtered[filtered.arm.eq("filtered")].set_index(["scenario", "seed"])
    cols = ["initialization", "response_pps", "archive", "offspring", "FE", "calls", "centers_stored", "ar_active", "HV", "IGD"]
    records = []
    timings = []
    for path in sorted((staging / "final_pps_blocks").glob("*.npz")):
        case, seed, arm = path.stem.split("__")
        with np.load(path, allow_pickle=False) as b:
            d = pd.DataFrame(b["rows"], columns=cols).assign(scenario=case, seed=int(seed), arm=arm, state=np.arange(T))
            main_blk = staging / "final_nominal_blocks" / f"{case}__{seed}__filtered.npz"
            if main_blk.exists():
                with np.load(main_blk, allow_pickle=False) as a:
                    assert a["initial_hash"].item() == b["initial_hash"].item()
            else:
                ledger = "R32_APP_Matched_FE_Evidence" if case.startswith("APP-") else "R34_FDA_DF_Matched_FE_Evidence"
                old = archived_initial(staging, ledger)
                assert old[case, int(seed)] == b["initial_hash"].item()
            records.append(d)
            timings.append(dict(scenario=case, seed=int(seed), arm=arm,
                                wall_seconds=float(b["wall_seconds"]), cpu_seconds=float(b["cpu_seconds"])))
    r = pd.concat(records, ignore_index=True)
    assert len(r) == 12_000 and not r.duplicated(["scenario", "seed", "arm", "state"]).any()
    assert r.FE.eq(B).all()
    r.to_csv(stats / "pps_matched_state_ledger.csv", index=False)
    write(pd.DataFrame(timings), stats, "pps_matched_runtime")
    units = r.groupby(["scenario", "seed", "arm"])[["HV", "IGD"]].mean().reset_index()
    write(units, stats, "pps_matched_seed_means")
    all_tests = []
    summary = {"total_trajectories": int(len(units)), "total_optimizer_FE": int(r.FE.sum()), "arms": {}}
    for arm in ARMS:
        u = units[units.arm.eq(arm)].set_index(["scenario", "seed"])
        assert filtered.index.difference(u.index).empty and u.index.difference(filtered.index).empty
        arm_tests = []
        for case in sorted(u.index.get_level_values(0).unique()):
            a, b = filtered.loc[case].sort_index(), u.loc[case].sort_index()
            assert a.index.equals(b.index)
            for m, k in (("HV", 1), ("IGD", -1)):
                arm_tests.append(dict(scenario=case, metric=m, comparator=arm, family=arm,
                                      **paired(k * a[m], k * b[m], (case, m, arm))))
        df_arm = pd.DataFrame(arm_tests)
        df_arm["p_holm"] = holm(df_arm.p)
        all_tests.append(df_arm)
        summary["arms"][arm] = {
            "trajectories": int(len(u)),
            "optimizer_FE": int(r[r.arm.eq(arm)].FE.sum()),
            "ar_active_states": int(r[r.arm.eq(arm)].ar_active.sum()),
            "adjusted_significant": int(df_arm.p_holm.lt(0.05).sum()),
            "filtered_favorable": int((df_arm.p_holm.lt(0.05) & df_arm["mean"].gt(0)).sum()),
            "comparator_favorable": int((df_arm.p_holm.lt(0.05) & df_arm["mean"].lt(0)).sum()),
        }
    out = pd.concat(all_tests, ignore_index=True)
    write(out, stats, "pps_matched_tests")
    (stats / "pps_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--analysis", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.analysis:
        analysis(a.staging)
    else:
        main(a.archives, a.staging, a.smoke, a.workers)
