"""Checkpointed matched-FE nominal grid on explicitly adapted objectives."""
import argparse
import importlib
import json
import time
from pathlib import Path

from noise_forks import (
    ROOT, LABELS, REMAINING, RESERVED, digest, verified_inputs, oracle_metric, rank_oracle,
)

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from scipy.spatial import cKDTree


PROTOCOL_PATH = ROOT / "protocols/main_protocol.json"
P = json.loads(PROTOCOL_PATH.read_text())
N, D, T, B = (P[key] for key in ("population", "dimension", "states", "per_state_FE"))
LIBRARY = "pymoo_nsga2_scheduled"
ABLATION_PATH = ROOT / "protocols/ablation_protocol.json"


def feasible_witnesses(scenario, state, base, app):
    if scenario.startswith("APP-"):
        return app.REF[scenario, state]
    v = base.v
    s = v.scenario_base(scenario)
    z = v.dynamic_signal(scenario, state, T)
    absz = abs(z)
    u = np.linspace(0.0, 1.0, 1001)
    x = np.zeros((len(u), D))
    x[:, 0] = u
    p = 0.75 * z + 1.25
    if s == "FDA1":
        x[:, 1:] = (1 + z) / 2
        f = np.c_[u, 1 - np.sqrt(u)]
    elif s == "FDA2":
        x, f, _ = base.refmod.witness(s, state / (T - 1), D)
    elif s == "FDA3":
        x[:, 0] = u ** (10 ** (-2 * z))
        x[:, 1:] = (1 + absz) / 2
        g = 1 + absz
        f = np.c_[u, g - np.sqrt(g * u)]
    elif s in {"dMOP1", "dMOP2", "DF1"}:
        if s != "dMOP1":
            x[:, 1:] = absz
        f = np.c_[u, 1 - u ** p]
    elif s in {"dMOP3", "DF2"}:
        x[:] = absz
        x[:, min(D - 1, int((D - 1) * absz))] = u
        f = np.c_[u, 1 - np.sqrt(u)]
    elif s == "DF3":
        p = z + 1.5
        x[:, 1:] = (1 + z + u[:, None] ** p) / 3
        f = np.c_[u, 1 - u ** p]
    elif s == "DF4":
        t = v.benchmark_time(scenario, state, T)
        b = 1 + abs(np.cos(np.pi * t / 2))
        g = np.linspace(z, min(2.0, z + b), len(u))
        coordinates = np.c_[g, z * (g[:, None] / max(abs(z), z + b)) ** 2 / np.arange(2, D + 1)]
        x = (coordinates + 2) / 4
        f = np.c_[abs(g - z) ** (1.5 + z), abs(g - z - b) ** (1.5 + z)]
    elif s == "DF5":
        x[:, 1:] = (1 + z) / 2
        wave = 0.02 * np.sin(np.floor(10 * z) * np.pi * u)
        f = np.c_[u + wave, 1 - u + wave]
    else:
        raise ValueError(scenario)
    assert np.isfinite(x).all() and np.min(x) >= 0 and np.max(x) <= 1
    np.testing.assert_allclose(v.eval_objectives(x, scenario, state, T, count=False), f, atol=2e-12, rtol=0)
    return f[base.ranks(f) == 0]


class CountedProblem(Problem):
    def __init__(self, v, scenario, objectives=2):
        super().__init__(n_var=D, n_obj=objectives, xl=0, xu=1)
        self.v = v
        self.scenario = scenario
        self.state = 0
        self.calls = 0
        self.fe = 0
        self.eval_cpu = 0.

    def _evaluate(self, x, out, *args, **kwargs):
        assert self.fe + len(x) <= B
        assert np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all()
        self.fe += len(x)
        self.calls += 1
        started = time.process_time()
        out["F"] = self.v.eval_objectives(x, self.scenario, self.state, T, count=False)
        self.eval_cpu += time.process_time() - started


def run(scenario, seed, arm, refs, box, base, protocol_path=PROTOCOL_PATH):
    v, rng = base.v, base.rng
    x = rng(scenario, seed, -1, "init").random((N, D))
    initial_hash = base.hashx(x)
    problem = CountedProblem(v, scenario, len(box))
    algorithm = NSGA2(pop_size=N).setup(problem, seed=int(rng(scenario, seed, -1, "mating").integers(2**32))) if arm == LIBRARY else None
    memory, history = np.empty((0, D)), []
    endpoints, rows, pool_hashes = [], [], []
    started, cpu_started = time.perf_counter(), time.process_time()
    metric_cpu, maintenance_cpu = 0., 0.
    for state, front in enumerate(refs):
        problem.state = state
        problem.fe = problem.calls = 0
        count = np.zeros(4, dtype=int)

        def call(points, index):
            count[index] += len(points)
            return problem.evaluate(points)

        f = call(x, 0)
        pool_hash = ""
        admitted = np.zeros(5, dtype=int)
        use_response = arm not in {"local_rank_control", LIBRARY}
        use_archive = use_response and arm != "no_memory"
        if state and use_response:
            quotas = [28, 14, 10, 20, 8]
            if arm == "no_diversity":
                quotas = [36, 14, 10, 20, 0]
            if arm == "no_prediction_renormalized":
                quotas = [37, 19, 13, 0, 11]
            ne, na, nc, nq, nu = quotas
            e = (rng(scenario, seed, state, "elite-replacement").random((ne, D)) if arm == "no_elite"
                 else x[v.environmental_select_indices(f, ne)])
            r = rng(scenario, seed, state, "recent")
            h = rng(scenario, seed, state, "transfer")
            pr = rng(scenario, seed, state, "prediction")
            a = memory[r.integers(len(memory), size=na)] if len(memory) and arm != "memory_random" else r.random((na, D))
            c = h.random((nc, D)) if arm in {"memory_random", "no_memory"} else v.transfer_candidates(history, nc, D, h, base.cfg)
            q = pr.random((nq, D)) if arm in {"no_prediction_fixed_quota", "no_prediction_renormalized"} else v.predict_candidates(history, nq, D, pr, base.cfg)
            u = rng(scenario, seed, state, "uniform").random((nu, D))
            pool = np.vstack([e, a, c, q, u])
            if arm == "immigrants":
                pool = rng(scenario, seed, state, "immigrants").random(pool.shape)
            pf = call(pool, 1)
            pool_hash = base.hashx(pool)
            keep = (np.r_[RESERVED, REMAINING[v.environmental_select_indices(pf[REMAINING], N - len(RESERVED))]]
                    if arm == "direct" else v.environmental_select_indices(pf, N))
            if arm == "immigrants":
                admitted[-1] = N
            else:
                admitted = np.bincount(np.repeat(np.arange(5), quotas)[keep], minlength=5)
            x, f = pool[keep], pf[keep]
        mf = call(memory, 2) if len(memory) else np.empty((0, len(box)))
        if algorithm is not None:
            pop = Population.new(X=x, F=f)
            pop = algorithm.survival.do(problem, pop, n_survive=N, random_state=algorithm.random_state)
        step = 0
        while problem.fe < B:
            slots = min(N, B - problem.fe)
            if algorithm is None:
                child = v.make_offspring(x, rng(scenario, seed, state, f"offspring-{step}"), base.cfg)[:slots]
                cp = call(child, 3)
                xx, ff = np.vstack([x, child]), np.vstack([f, cp])
                keep = v.environmental_select_indices(ff, N)
                x, f = xx[keep], ff[keep]
            else:
                off = algorithm.mating.do(problem, pop, slots, algorithm=algorithm, random_state=algorithm.random_state)
                if not len(off):
                    raise RuntimeError(f"Pymoo duplicate elimination exhausted all proposals: {scenario}/{seed}/{state}")
                off.set("F", call(off.get("X"), 3))
                pop = algorithm.survival.do(problem, Population.merge(pop, off), n_survive=N, random_state=algorithm.random_state)
                x, f = pop.get("X", "F")
            step += 1
        assert problem.fe == B == count.sum()
        archive_start = time.process_time()
        nd = base.ranks(f) == 0
        if use_archive:
            c, cf = np.vstack([memory, x[nd]]), np.vstack([mf, f[nd]])
            ok = np.flatnonzero(base.ranks(cf) == 0)
            memory = c[ok[v.environmental_select_indices(cf[ok], min(N, len(ok)))]]
        if use_response and arm != "no_history":
            history = (history + [x[nd][:N].copy()])[-P["history"]:]
        maintenance_cpu += time.process_time() - archive_start
        metric_start = time.process_time()
        volume = v.hv_2d_min(f, box) if len(box) == 2 else HV(ref_point=box)(f)
        hv = volume / np.prod(box)
        igd = cKDTree(f[nd]).query(front)[0].mean()
        metric_cpu += time.process_time() - metric_start
        rows.append(np.r_[count, problem.fe, problem.calls, len(memory), sum(map(len, history)), admitted, hv, igd])
        endpoints.append(np.c_[x, f])
        pool_hashes.append(pool_hash)
    return dict(rows=np.array(rows), endpoints=np.array(endpoints), initial_hash=initial_hash, pool_hashes=np.array(pool_hashes),
                box=box, cpu_seconds=time.process_time() - cpu_started, wall_seconds=time.perf_counter() - started,
                objective_cpu_seconds=problem.eval_cpu, metrics_cpu_seconds=metric_cpu, maintenance_cpu_seconds=maintenance_cpu,
                protocol_sha256=digest(protocol_path))


def verify(path, scenario, refs, box, base, protocol_path=PROTOCOL_PATH):
    with np.load(path, allow_pickle=False) as data:
        assert data["protocol_sha256"].item() == digest(protocol_path)
        assert data["endpoints"].shape == (T, N, D + 2)
        assert (data["rows"][:, :4].sum(axis=1) == B).all()
        assert (data["rows"][:, 4] == B).all()
        for t, xf in enumerate(data["endpoints"]):
            f = xf[:, D:]
            expected = base.v.eval_objectives(xf[:, :D], scenario, t, T, count=False)
            np.testing.assert_allclose(f, expected, atol=2e-12, rtol=0)
            np.testing.assert_allclose(oracle_metric(f, refs[t], box), data["rows"][t, -2:], atol=2e-12, rtol=0)
            np.testing.assert_array_equal(rank_oracle(f), base.ranks(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()
    verified_inputs(args.archives, args.staging)
    base = importlib.import_module("r42_noise")
    app = importlib.import_module("r32_run")
    a = json.loads(ABLATION_PATH.read_text()) if args.ablation else None
    run_protocol = ABLATION_PATH if args.ablation else PROTOCOL_PATH
    name = "final_ablation_blocks" if args.ablation else "final_nominal_blocks"
    directory = args.staging / (name + "_smoke" if args.smoke else name)
    directory.mkdir(exist_ok=True)
    scenarios = a["scenarios"] if args.ablation else [*P["scenarios"], "FDA1", "FDA2", "DF1", "DF2", "APP-RESOURCE", "APP-SCHEDULING"]
    for s in args.only or scenarios:
        refs = [feasible_witnesses(s, t, base, app) for t in range(T)]
        combined = np.vstack(refs)
        if s.startswith("APP-"):
            arms, start, box = [LIBRARY], 32000, app.BOX[s]
        elif s not in P["scenarios"]:
            arms, start, box = [LIBRARY], 34000, base.box
        else:
            arms, start = [*P["local_arms"], LIBRARY], P["seed_start"]
            box = np.maximum(1.2, combined.max(axis=0) + 0.2 * np.maximum(combined.max(axis=0) - combined.min(axis=0), 1))
        if args.ablation:
            arms, start = a["arms"], a["seed_start"]
        for seed in range(start, start + (1 if args.smoke else 30)):
            for arm in arms:
                path = directory / f"{s}__{seed}__{arm}.npz"
                if path.exists():
                    verify(path, s, refs, box, base, run_protocol)
                    continue
                out = run(s, seed, arm, refs, box, base, run_protocol)
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, **out)
                verify(tmp, s, refs, box, base, run_protocol)
                tmp.replace(path)
            if seed + 1 in {start + 1, start + 10, start + 20, start + 30}:
                print(f"{s}: {seed + 1 - start} seeds verified", flush=True)


if __name__ == "__main__":
    main()
