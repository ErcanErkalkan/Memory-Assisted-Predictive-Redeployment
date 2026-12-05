"""Run large-scale (N=100, d=30, B=700) APP-RESOURCE and APP-SCHEDULING trajectories."""
import argparse
import concurrent.futures
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from analyze_results import holm, paired, write
from noise_forks import ROOT, digest, oracle_metric, rank_oracle, verified_inputs


PROTOCOL = ROOT / "protocols/scalability_app_protocol.json"
SCENARIOS = ("APP-RESOURCE", "APP-SCHEDULING")
ARMS = ("filtered", "direct", "memory_random", "local_rank_control")
N, D, T, B, K, H = 100, 30, 10, 700, 100, 4
QUOTAS = (70, 35, 25, 50, 20)
RESERVED = np.arange(130, 155)
REMAINING = np.r_[np.arange(0, 130), np.arange(155, 200)]


def app_d30_reference(scenario, state, base):
    """Feasible analytical/supported reference points at d=30 via exact APP objective substitution."""
    tau = state / (T - 1)
    v = base.v
    u_grid = np.linspace(0.0, 1.0, 401)
    if scenario == "APP-RESOURCE":
        s_r = 0.35 + 0.22 * np.sin(2 * np.pi * tau + 0.4) + 0.05 * np.sin(9 * np.pi * tau)
        r = np.linspace(s_r - 0.08, s_r + 0.08, D - 1)
        # Sweep uniform shrinkage toward zero (trades off f1 cost vs f2 tracking error) + optimal tail r
        pts = []
        for alpha in np.linspace(0.0, 1.0, 25):
            z = np.clip(alpha * r, 0.0, 1.0)
            X = np.empty((len(u_grid), D))
            X[:, 0] = u_grid
            X[:, 1:] = z
            pts.append(v.eval_objectives(X, scenario, state, T, count=False))
        F = np.vstack(pts)
    elif scenario == "APP-SCHEDULING":
        s_s = 0.40 + 0.18 * np.cos(2 * np.pi * tau + 0.6) + 0.04 * np.sin(8 * np.pi * tau)
        j = np.arange(1, D)
        r = s_s + 0.10 * np.sin(j * np.pi * tau)
        pts = []
        for alpha in np.linspace(0.0, 1.0, 25):
            z = np.clip(alpha * r, 0.0, 1.0)
            X = np.empty((len(u_grid), D))
            X[:, 0] = u_grid
            X[:, 1:] = z
            pts.append(v.eval_objectives(X, scenario, state, T, count=False))
        F = np.vstack(pts)
    else:
        raise ValueError(scenario)
    nd = F[base.ranks(F) == 0]
    order = np.argsort(nd[:, 0])
    nd = nd[order]
    # Subsample smoothly to at most 1001 unique nondominated points
    if len(nd) > 1001:
        idx = np.linspace(0, len(nd) - 1, 1001).round().astype(int)
        nd = nd[np.unique(idx)]
    return nd


def run_trajectory(scenario, seed, arm, refs, box, base):
    v, rng = base.v, base.rng
    x = rng(scenario, seed, -1, "init-scale").random((N, D))
    init_hash = base.hashx(x)
    memory, history = np.empty((0, D)), []
    endpoints, rows, pool_hashes = [], [], []
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    ne, na, nc, nq, nu = QUOTAS

    for state, front in enumerate(refs):
        count = np.zeros(4, dtype=int)
        fe = 0
        calls = 0

        def call(pts, idx):
            nonlocal fe, calls
            assert fe + len(pts) <= B
            assert np.isfinite(pts).all() and ((0.0 <= pts) & (pts <= 1.0)).all()
            fe += len(pts)
            calls += 1
            count[idx] += len(pts)
            return v.eval_objectives(pts, scenario, state, T, count=False)

        f = call(x, 0)
        pool_hash = ""
        use_response = arm != "local_rank_control"
        if state and use_response:
            e = x[v.environmental_select_indices(f, ne)]
            r_rng = rng(scenario, seed, state, "recent-scale")
            h_rng = rng(scenario, seed, state, "transfer-scale")
            p_rng = rng(scenario, seed, state, "prediction-scale")
            a = memory[r_rng.integers(len(memory), size=na)] if len(memory) and arm != "memory_random" else r_rng.random((na, D))
            c = h_rng.random((nc, D)) if arm == "memory_random" else v.transfer_candidates(history, nc, D, h_rng, base.cfg)
            q = v.predict_candidates(history, nq, D, p_rng, base.cfg)
            u = rng(scenario, seed, state, "uniform-scale").random((nu, D))
            pool = np.vstack([e, a, c, q, u])
            pf = call(pool, 1)
            pool_hash = base.hashx(pool)
            keep = (
                np.r_[RESERVED, REMAINING[v.environmental_select_indices(pf[REMAINING], N - len(RESERVED))]]
                if arm == "direct"
                else v.environmental_select_indices(pf, N)
            )
            x, f = pool[keep], pf[keep]

        mf = call(memory, 2) if len(memory) else np.empty((0, 2))
        step = 0
        while fe < B:
            slots = min(N, B - fe)
            child = v.make_offspring(x, rng(scenario, seed, state, f"offspring-scale-{step}"), base.cfg)[:slots]
            cp = call(child, 3)
            xx, ff = np.vstack([x, child]), np.vstack([f, cp])
            keep = v.environmental_select_indices(ff, N)
            x, f = xx[keep], ff[keep]
            step += 1

        assert fe == B == int(count.sum())
        nd = base.ranks(f) == 0
        if use_response:
            c_arr, cf = np.vstack([memory, x[nd]]), np.vstack([mf, f[nd]])
            ok = np.flatnonzero(base.ranks(cf) == 0)
            memory = c_arr[ok[v.environmental_select_indices(cf[ok], min(K, len(ok)))]]
            history = (history + [x[nd][:K].copy()])[-H:]
        hv = v.hv_2d_min(f, box) / float(np.prod(box))
        igd = float(cKDTree(f[nd]).query(front)[0].mean())
        np.testing.assert_allclose([hv, igd], oracle_metric(f, front, box), atol=2e-12, rtol=0)
        rows.append(np.r_[count, fe, calls, len(memory), sum(map(len, history)), hv, igd])
        endpoints.append(np.c_[x, f])
        pool_hashes.append(pool_hash)

    return dict(
        rows=np.array(rows),
        endpoints=np.array(endpoints),
        initial_hash=init_hash,
        pool_hashes=np.array(pool_hashes),
        box=box,
        protocol_sha256=digest(PROTOCOL),
        wall_seconds=time.perf_counter() - t_wall,
        cpu_seconds=time.process_time() - t_cpu,
    )


def _worker(args):
    scenario, seed, archives, staging, smoke = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    verified_inputs(archives, staging)
    base = importlib.import_module("r42_noise")
    app = importlib.import_module("r32_run")
    folder = staging / ("scale_app_smoke" if smoke else "final_scale_app_blocks")
    folder.mkdir(exist_ok=True)
    refs = [app_d30_reference(scenario, t, base) for t in range(T)]
    box = app.BOX[scenario]
    created = 0
    for arm in ARMS:
        point = folder / f"{scenario}__{seed}__{arm}.npz"
        if not point.exists():
            trial = run_trajectory(scenario, seed, arm, refs, box, base)
            tmp = point.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **trial)
            tmp.replace(point)
            created += 1
        with np.load(point, allow_pickle=False) as b:
            assert b["protocol_sha256"].item() == digest(PROTOCOL)
            assert b["endpoints"].shape == (T, N, D + 2)
            assert (b["rows"][:, :4].sum(axis=1) == B).all()
    return scenario, seed, created


def main(archives, staging, smoke=False, workers=5):
    t0 = time.perf_counter()
    n_seeds = 1 if smoke else 30
    tasks = [(s, seed, archives, staging, smoke) for s in SCENARIOS for seed in range(56400, 56400 + n_seeds)]
    if smoke or workers <= 1:
        for task in tasks:
            s, seed, cr = _worker(task)
            print(f"{s} seed={seed} new={cr} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            done = 0
            for s, seed, cr in ex.map(_worker, tasks):
                done += 1
                if done in {1, 15, 30, 45, 60}:
                    print(f"scale_app progress: {done}/{len(tasks)} seed-sets elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    print(f"APP N=100 d=30 complete in {time.perf_counter()-t0:.1f}s", flush=True)


def analysis(staging):
    stats = ROOT / "results/statistics"
    rows = []
    timings = []
    for path in sorted((staging / "final_scale_app_blocks").glob("*.npz")):
        s, seed, arm = path.stem.split("__")
        with np.load(path, allow_pickle=False) as b:
            led = b["rows"]
            assert led[:, 4].sum() == 7000 and np.array_equal(led[:, :4].sum(axis=1), led[:, 4])
            rows.append(dict(
                scenario=s, seed=int(seed), arm=arm, FE=int(led[:, 4].sum()),
                parent_FE=int(led[:, 0].sum()), pool_FE=int(led[:, 1].sum()),
                archive_FE=int(led[:, 2].sum()), offspring_FE=int(led[:, 3].sum()),
                HV=float(led[:, -2].mean()), IGD=float(led[:, -1].mean()),
                initial_hash=b["initial_hash"].item(), first_change_pool=b["pool_hashes"][1],
            ))
            timings.append(dict(scenario=s, seed=int(seed), arm=arm,
                                wall_seconds=float(b["wall_seconds"]), cpu_seconds=float(b["cpu_seconds"])))
    units = pd.DataFrame(rows)
    assert len(units) == 240
    assert units.groupby(["scenario", "seed"]).initial_hash.nunique().eq(1).all()
    piv_pool = units.pivot(index=["scenario", "seed"], columns="arm", values="first_change_pool")
    assert piv_pool.filtered.eq(piv_pool.direct).all()
    write(units, stats, "scale_app_seed_means")
    write(pd.DataFrame(timings), stats, "scale_app_runtime")
    tests = []
    for s, g in units.groupby("scenario"):
        p = g.pivot(index="seed", columns="arm", values=["HV", "IGD"])
        for cmp in ("direct", "memory_random", "local_rank_control"):
            for m, k in (("HV", 1), ("IGD", -1)):
                tests.append(dict(scenario=s, comparator=cmp, metric=m,
                                  **paired(k * p[m].filtered, k * p[m][cmp], ("scale_app", s, cmp, m))))
    df = pd.DataFrame(tests)
    df["p_holm"] = holm(df.p)
    write(df, stats, "scale_app_tests")
    summary = {
        "trajectories": int(len(units)),
        "optimizer_FE": int(units.FE.sum()),
        "adjusted_significant": int(df.p_holm.lt(0.05).sum()),
        "filtered_favorable": int((df.p_holm.lt(0.05) & df["mean"].gt(0)).sum()),
        "comparator_favorable": int((df.p_holm.lt(0.05) & df["mean"].lt(0)).sum()),
    }
    (stats / "scale_app_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
