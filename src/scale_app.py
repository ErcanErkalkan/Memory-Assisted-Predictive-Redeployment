"""Run large-scale (N=100, d=30, B=700) APP-RESOURCE and APP-SCHEDULING trajectories."""

import argparse
import concurrent.futures
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

if __package__:
    from . import v0_dynamic_prr_core as core
    from .analytical import analytical_front
    from .analyze_results import holm, paired
    from .noise_forks import ROOT, digest, oracle_metric, rank_oracle
else:
    import v0_dynamic_prr_core as core
    from analytical import analytical_front
    from analyze_results import holm, paired
    from noise_forks import ROOT, digest, oracle_metric, rank_oracle


PROTOCOL = ROOT / "protocols/scale_app_reanalysis.json"
SCENARIOS = ("APP-RESOURCE", "APP-SCHEDULING")
ARMS = ("filtered", "direct", "memory_random", "local_rank_control")
N, D, T, B, K, H = 100, 30, 10, 700, 100, 4
QUOTAS = (70, 35, 25, 50, 20)
RESERVED = np.arange(130, 155)
REMAINING = np.r_[np.arange(0, 130), np.arange(155, 200)]


SPEC = json.loads(PROTOCOL.read_text(encoding="utf-8"))
BOX = {s: np.asarray(b) for s, b in SPEC["box"].items()}
SEEDS = range(SPEC["seed_start"], SPEC["seed_start"] + SPEC["seeds_per_case"])
BLOCKS = "analytical_scale_app_blocks"


def rng(*fields):
    """Reconstructed stream mapping checked against archived initial hashes."""
    key = "|".join(map(str, fields)).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed)


def hashx(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def local_engine():
    return SimpleNamespace(v=core, rng=rng, hashx=hashx, cfg=core.Config(), ranks=core.front_ranks_2d)


def app_d30_reference(scenario, state, base=None):
    """Return the analytical objective images. The optional argument preserves the old API."""
    return analytical_front(scenario, state)[1]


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

        def call(pts, idx, count=count, state=state):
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
            a = (
                memory[r_rng.integers(len(memory), size=na)]
                if len(memory) and arm != "memory_random"
                else r_rng.random((na, D))
            )
            c = (
                h_rng.random((nc, D))
                if arm == "memory_random"
                else v.transfer_candidates(history, nc, D, h_rng, base.cfg)
            )
            q = v.predict_candidates(history, nq, D, p_rng, base.cfg)
            u = rng(scenario, seed, state, "uniform-scale").random((nu, D))
            pool = np.vstack([e, a, c, q, u])
            pf = call(pool, 1)
            pool_hash = base.hashx(pool)
            keep = (
                np.r_[
                    RESERVED, REMAINING[v.environmental_select_indices(pf[REMAINING], N - len(RESERVED))]
                ]
                if arm == "direct"
                else v.environmental_select_indices(pf, N)
            )
            x, f = pool[keep], pf[keep]

        mf = call(memory, 2) if len(memory) else np.empty((0, 2))
        step = 0
        while fe < B:
            slots = min(N, B - fe)
            child = v.make_offspring(x, rng(scenario, seed, state, f"offspring-scale-{step}"), base.cfg)[
                :slots
            ]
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

    return {
        "rows": np.array(rows),
        "endpoints": np.array(endpoints),
        "initial_hash": init_hash,
        "pool_hashes": np.array(pool_hashes),
        "box": box,
        "protocol_sha256": digest(PROTOCOL),
        "wall_seconds": time.perf_counter() - t_wall,
        "cpu_seconds": time.process_time() - t_cpu,
    }


def save_atomic(path, **arrays):
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    partial.replace(path)


def build_refs(staging):
    path = staging / "analytical_references"
    path.mkdir(parents=True, exist_ok=True)
    for s in SCENARIOS:
        for t in range(T):
            X, F, _, _, residual = analytical_front(s, t)
            save_atomic(
                path / f"{s}__{t}.npz",
                X=X,
                F=F,
                residual=residual,
                box=BOX[s],
                protocol_sha256=digest(PROTOCOL),
            )


@lru_cache(maxsize=2)
def load_refs(staging, scenario):
    fronts = []
    for t in range(T):
        path = staging / "analytical_references" / f"{scenario}__{t}.npz"
        with np.load(path, allow_pickle=False) as data:
            if data["protocol_sha256"].item() != digest(PROTOCOL):
                raise ValueError(f"Stale reference file {path}")
            fronts.append(data["F"])
    return fronts


def _worker(args):
    scenario, seed, staging, smoke = args
    folder = staging / ("analytical_smoke" if smoke else BLOCKS)
    base = local_engine()
    refs = load_refs(staging, scenario)
    for arm in ARMS:
        point = folder / f"{scenario}__{seed}__{arm}.npz"
        trial = run_trajectory(scenario, seed, arm, refs, BOX[scenario], base)
        save_atomic(point, **trial)
    return scenario, seed


def main(archives, staging, smoke=False, workers=5):
    """The historical --archives option is accepted for command-line compatibility."""
    staging.mkdir(parents=True, exist_ok=True)
    (staging / ("analytical_smoke" if smoke else BLOCKS)).mkdir(exist_ok=True)
    build_refs(staging)
    load_refs.cache_clear()
    jobs = [(s, j, staging, smoke) for s in SCENARIOS for j in (SEEDS[:1] if smoke else SEEDS)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (scenario, seed) in enumerate(pool.map(_worker, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"Finished {i}/{len(jobs)} paired seed sets", flush=True)


def write(frame, stats, name):
    # Keep full precision, in particular for the smallest adjusted p-values.
    frame.to_csv(stats / (name + ".csv"), index=False)
    payload = json.dumps(frame.to_dict(orient="records"), indent=2, allow_nan=False)
    (stats / (name + ".json")).write_text(payload + "\n", encoding="utf-8")


def analysis(staging):
    stats = staging / "statistics"
    stats.mkdir(parents=True, exist_ok=True)
    paths = sorted((staging / BLOCKS).glob("*.npz"))
    expected = {f"{s}__{j}__{arm}" for s in SCENARIOS for j in SEEDS for arm in ARMS}
    if {p.stem for p in paths} != expected:
        raise ValueError("Expected all 240 D30 analytical runs. Run the full experiment first.")
    refs = {s: [app_d30_reference(s, t) for t in range(T)] for s in SCENARIOS}
    rows, timings = [], []
    for path in paths:
        s, seed, arm = path.stem.split("__")
        with np.load(path, allow_pickle=False) as b:
            if b["protocol_sha256"].item() != digest(PROTOCOL):
                raise ValueError(f"Stale run {path}")
            np.testing.assert_array_equal(b["box"], BOX[s])
            led = b["rows"]
            assert led.shape == (T, 10) and b["endpoints"].shape == (T, N, D + 2)
            assert (led[:, 4] == B).all() and np.array_equal(led[:, :4].sum(1), led[:, 4])
            for t, xf in enumerate(b["endpoints"]):
                F = xf[:, D:]
                np.testing.assert_allclose(
                    F, core.eval_objectives(xf[:, :D], s, t, T, count=False), atol=2e-12, rtol=0
                )
                np.testing.assert_array_equal(core.front_ranks_2d(F), rank_oracle(F))
                np.testing.assert_allclose(
                    oracle_metric(F, refs[s][t], BOX[s]), led[t, -2:], atol=2e-12, rtol=0
                )
            rows.append(
                {
                    "scenario": s,
                    "seed": int(seed),
                    "arm": arm,
                    "FE": int(led[:, 4].sum()),
                    "parent_FE": int(led[:, 0].sum()),
                    "pool_FE": int(led[:, 1].sum()),
                    "archive_FE": int(led[:, 2].sum()),
                    "offspring_FE": int(led[:, 3].sum()),
                    "HV": float(led[:, -2].mean()),
                    "IGD": float(led[:, -1].mean()),
                    "initial_hash": b["initial_hash"].item(),
                    "first_change_pool": b["pool_hashes"][1],
                }
            )
            timings.append(
                {
                    "scenario": s,
                    "seed": int(seed),
                    "arm": arm,
                    "wall_seconds": float(b["wall_seconds"]),
                    "cpu_seconds": float(b["cpu_seconds"]),
                }
            )
    units = pd.DataFrame(rows)
    assert len(units) == 240
    assert units.groupby(["scenario", "seed"]).initial_hash.nunique().eq(1).all()
    piv_pool = units.pivot(index=["scenario", "seed"], columns="arm", values="first_change_pool")
    assert piv_pool.filtered.eq(piv_pool.direct).all()
    write(units, stats, "scale_app_seed_means")
    write(pd.DataFrame(timings), stats, "scale_app_runtime")
    summary_by_arm = units.groupby(["scenario", "arm"])[["HV", "IGD"]].agg(["mean", "std"])
    summary_by_arm.columns = ["_".join(k) for k in summary_by_arm.columns]
    write(summary_by_arm.reset_index(), stats, "scale_app_table")
    tests = []
    for s, g in units.groupby("scenario"):
        p = g.pivot(index="seed", columns="arm", values=["HV", "IGD"])
        for cmp in ("direct", "memory_random", "local_rank_control"):
            for m, k in (("HV", 1), ("IGD", -1)):
                tests.append(
                    dict(
                        scenario=s,
                        comparator=cmp,
                        metric=m,
                        **paired(k * p[m].filtered, k * p[m][cmp], ("scale_app", s, cmp, m)),
                    )
                )
    df = pd.DataFrame(tests)
    df["p_holm"] = holm(df.p)
    write(df, stats, "scale_app_tests")
    summary = {
        "protocol": SPEC["id"],
        "protocol_sha256": digest(PROTOCOL),
        "reference_points_per_state": 1001,
        "trajectories": len(units),
        "optimizer_FE": int(units.FE.sum()),
        "adjusted_significant": int(df.p_holm.lt(0.05).sum()),
        "filtered_favorable": int((df.p_holm.lt(0.05) & df["mean"].gt(0)).sum()),
        "comparator_favorable": int((df.p_holm.lt(0.05) & df["mean"].lt(0)).sum()),
    }
    (stats / "scale_app_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, help="Legacy option, no external archive required")
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--analysis", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.analysis:
        analysis(a.staging)
    else:
        main(a.archives, a.staging, a.smoke, a.workers)
