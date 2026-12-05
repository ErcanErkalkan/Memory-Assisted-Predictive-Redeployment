"""Run or verify frozen conditional noise forks without changing source archives."""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

for thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/noise_protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
LEVELS = PROTOCOL["noise_levels"]
STATES = PROTOCOL["states"]
N = PROTOCOL["population"]
D = PROTOCOL["dimension"]
PRED = slice(*PROTOCOL["prediction_rows"])
RESERVED = np.arange(*PROTOCOL["direct_reserved_rows"])
REMAINING = np.setdiff1d(np.arange(80), RESERVED)
LABELS = np.repeat(np.arange(5), [28, 14, 10, 20, 8])
DELTA_FE = np.array(PROTOCOL["recovery_offspring_checkpoints"])
VECTORS = ["x" + str(i) for i in range(D)] + ["f1", "f2"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def verified_inputs(archive, staging):
    known = PROTOCOL["parents"]
    for rev, filename in {
        "R32": "R32_APP_Matched_FE_Evidence.zip",
        "R34": "R34_FDA_DF_Matched_FE_Evidence.zip",
        "V0": "supplementary_anonymous.zip",
    }.items():
        path = archive / filename
        if not path.is_file():
            path = archive.parents[1] / filename
        if digest(path) != known[rev]:
            raise ValueError(f"Frozen parent mismatch: {rev}")
    for name in ("R42_Noise_Fork_Evidence", "R32_APP_Matched_FE_Evidence"):
        workspace = staging / name
        with zipfile.ZipFile(workspace / "supplementary_anonymous.zip") as source:
            member = "supplementary_anonymous/src/dynamic_prr_experiment.py"
            path = workspace / "v0" / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.read(member))
        if name.startswith("R32"):
            with zipfile.ZipFile(workspace / "R22_APP_Reference_Evidence.zip") as refs:
                for member in ("R22_APP_reference_points.csv", "r22_app_front.py"):
                    archive_name = next(n for n in refs.namelist() if Path(n).name == member)
                    path = workspace / "refs" / member
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(refs.read(archive_name))
        sys.path.insert(0, str(workspace))


def load_anchors(path, scenarios):
    vectors = pd.read_csv(path / "endpoint_vectors.csv.gz", float_precision="round_trip")
    vectors = vectors[vectors.arm.eq("filtered") & vectors.scenario.isin(scenarios)]
    ledger = pd.read_csv(path / "state_ledger.csv", float_precision="round_trip")
    ledger = ledger[ledger.arm.eq("filtered") & ledger.scenario.isin(scenarios)]
    for (scenario, seed), group in vectors.groupby(["scenario", "seed"], sort=True):
        g = group.sort_values(["state", "row"])
        l = ledger[ledger.scenario.eq(scenario) & ledger.seed.eq(seed)].sort_values("state")
        assert len(g) == STATES * N and len(l) == STATES
        yield scenario, int(seed), g[VECTORS].to_numpy().reshape(STATES, N, D + 2), l.to_dict("records")


def evaluate_anchor(task, base, app):
    scenario, seed, anchor, ledger = task
    is_app = scenario.startswith("APP-")
    box = app.BOX[scenario] if is_app else base.box
    v = base.v
    ev = lambda x, t: v.eval_objectives(x, scenario, t, STATES, count=False)
    rng = lambda t, role: base.rng(scenario, seed, t, role)
    memory, history = np.empty((0, D)), []
    checkpoints, pools, admissions, directions, parents, parents_xf = [], [], [], [], [], []
    crowding, archived_rows = [], 0
    archive_sizes, original_hash_matches = [], []
    wall = time.perf_counter()
    process = time.process_time()
    for t, xf in enumerate(anchor):
        x, f = xf[:, :D], xf[:, D:]
        if t:
            prior = anchor[t - 1, :, :D]
            parent_f = ev(prior, t)
            parents_xf.append(np.c_[prior, parent_f])
            front = app.REF[scenario, t] if is_app else base.refmod.witness(scenario, t / 9, D)[1]
            parents.append(metric(parent_f, front, box, base))
            elite = prior[v.environmental_select_indices(parent_f, 28)]
            recent = rng(t, "recent")
            archived = memory[recent.integers(0, len(memory), size=14)] if len(memory) else recent.random((14, D))
            transfer = v.transfer_candidates(history, 10, D, rng(t, "transfer"), base.cfg)
            pred = v.predict_candidates(history, 20, D, rng(t, "prediction"), base.cfg)
            uniform = rng(t, "uniform").random((8, D))
            nominal = np.vstack([elite, archived, transfer, pred, uniform])
            original_hash_matches.append(base.hashx(nominal) == ledger[t]["pool_hash"])
            direction = rng(t, "R42-noise").normal(size=pred.shape)
            directions.append(direction)
            for eta in LEVELS:
                pool = nominal.copy()
                pool[PRED] = np.clip(pred + eta * direction, 0, 1)
                objectives = ev(pool, t)
                pools.append(np.c_[pool, objectives])
                rank = base.ranks(objectives)
                crowding.append(v.crowding_distance(objectives, rank))
                filtered = v.environmental_select_indices(objectives, N)
                direct = np.r_[RESERVED, REMAINING[v.environmental_select_indices(objectives[REMAINING], N - len(RESERVED))]]
                for selected in (filtered, direct):
                    admissions.append(selected)
                    pop, values = pool[selected], objectives[selected]
                    for k in range(len(DELTA_FE)):
                        checkpoints.append(np.c_[pop, values])
                        if k + 1 < len(DELTA_FE):
                            offspring = v.make_offspring(pop, rng(t, f"R42-recovery-{k}"), base.cfg)
                            combined = np.vstack([pop, offspring])
                            combined_values = np.vstack([values, ev(offspring, t)])
                            keep = v.environmental_select_indices(combined_values, N)
                            pop, values = combined[keep], combined_values[keep]
        by_rank = base.ranks(f) == 0
        now = ev(memory, t) if len(memory) else np.empty((0, 2))
        archived_rows += len(memory)
        mx = np.vstack((memory, x[by_rank]))
        mf = np.vstack((now, f[by_rank]))
        eligible = np.flatnonzero(base.ranks(mf) == 0)
        memory = mx[eligible[v.environmental_select_indices(mf[eligible], min(N, len(eligible)))]]
        history = (history + [x[by_rank][:N]])[-4:]
        archive_sizes.append([len(memory), sum(map(len, history))])
    return dict(
        checkpoints=np.array(checkpoints), pools=np.array(pools), admitted=np.array(admissions),
        noise_directions=np.array(directions), parent_targets=np.array(parents), parent_vectors=np.array(parents_xf),
        crowding=np.array(crowding), reconstruction_FE=archived_rows,
        archive_sizes=np.array(archive_sizes), original_hash_matches=np.array(original_hash_matches),
        compute_seconds=time.process_time() - process, wall_seconds=time.perf_counter() - wall,
        protocol_sha256=digest(PROTOCOL_PATH),
    )


def metric(f, front, box, base):
    nd = f[base.ranks(f) == 0]
    return np.array([base.v.hv_2d_min(f, box) / np.prod(box), cKDTree(nd).query(front)[0].mean()])


def rank_oracle(f):
    le = f[:, None] <= f[None, :]
    dominates = le.all(axis=2) & (f[:, None] < f[None, :]).any(axis=2)
    remaining = np.arange(len(f))
    rank = np.empty(len(f), dtype=int)
    layer = 0
    while remaining.size:
        top = ~dominates[np.ix_(remaining, remaining)].any(axis=0)
        rank[remaining[top]] = layer
        remaining = remaining[~top]
        layer += 1
    return rank


def oracle_metric(f, front, box):
    nd = f[rank_oracle(f) == 0]
    xy = nd[(nd < box).all(axis=1)]
    xy = xy[np.argsort(xy[:, 0], kind="stable")]
    y = np.minimum.accumulate(np.r_[box[1], xy[:, 1]])
    hv = np.dot(y[:-1] - y[1:], box[0] - xy[:, 0]) / np.prod(box)
    igd = np.sqrt(((front[:, None] - nd) ** 2).sum(axis=2).min(axis=1)).mean()
    return np.array([hv, igd])


def verify_and_record(task, run, base, app, pilot):
    scenario, seed, anchor, ledger = task
    is_app = scenario.startswith("APP-")
    box = app.BOX[scenario] if is_app else base.box
    pools, admitted = run["pools"], run["admitted"]
    points = run["checkpoints"].reshape(9, 4, 2, 4, N, D + 2)
    assert pools.shape == (36, 80, D + 2) and admitted.shape == (72, N)
    rows, errors = [], []
    for i in range(9):
        state = i + 1
        front = app.REF[scenario, state] if is_app else base.refmod.witness(scenario, state / 9, D)[1]
        parent = anchor[i, :, :D]
        objective = (lambda x: app.refmod.objectives(scenario[4:], x, state / 9, D)) if is_app else (
            lambda x: base.refmod.objectives(scenario, x, state / 9))
        if not pilot:
            np.testing.assert_allclose(run["parent_vectors"][i, :, D:], objective(parent), atol=1e-12, rtol=0)
            target = run["parent_targets"][i]
        else:
            target = oracle_metric(objective(parent), front, box)
        nominal = pools[4 * i]
        exact_reconstruction = base.hashx(nominal[:, :D]) == ledger[state]["pool_hash"]
        if pilot or "original_hash_matches" not in run:
            assert exact_reconstruction
        else:
            assert exact_reconstruction == run["original_hash_matches"][i]
        for j, eta in enumerate(LEVELS):
            ix = 4 * i + j
            pool = pools[ix]
            direction = run["noise_directions"][ix if pilot else i]
            expected = nominal[:, :D].copy()
            expected[PRED] = np.clip(expected[PRED] + eta * direction, 0, 1)
            np.testing.assert_array_equal(expected, pool[:, :D])
            f = pool[:, D:]
            np.testing.assert_allclose(f, objective(pool[:, :D]), atol=1e-12, rtol=0)
            # The branch criterion uses the stored current-state objectives, including exact ties.
            degraded = np.zeros(80, dtype=bool)
            clean = nominal[PRED, D:]
            degraded[PRED] = (clean <= f[PRED]).all(axis=1) & (clean < f[PRED]).any(axis=1)
            rank = rank_oracle(f)
            np.testing.assert_array_equal(rank, base.ranks(f))
            filtered, direct = admitted[ix * 2:ix * 2 + 2]
            assert set(RESERVED) <= set(direct)
            np.testing.assert_array_equal(np.sort(rank[filtered]), np.sort(rank)[:N])
            assert np.all(np.sort(rank[filtered]) <= np.sort(rank[direct]))
            for arm_idx, arm in enumerate(("filtered", "direct")):
                select = admitted[ix * 2 + arm_idx]
                assert len(np.unique(select)) == N and ((0 <= select) & (select < len(pool))).all()
                xf = points[i, j, arm_idx]
                np.testing.assert_array_equal(xf[0], pool[select])
                np.testing.assert_allclose(xf[:, :, D:], objective(xf[:, :, :D].reshape(-1, D)).reshape(4, N, 2), atol=1e-12, rtol=0)
                curve = np.array([metric(p[:, D:], front, box, base) for p in xf])
                oracle = np.array([oracle_metric(p[:, D:], front, box) for p in xf])
                errors.append(np.max(np.abs(curve - oracle)))
                np.testing.assert_allclose(curve, oracle, rtol=0, atol=1e-12)
                crossed = (curve[:, 0] >= target[0] - 1e-12) & (curve[:, 1] <= target[1] + 1e-12)
                hits = np.flatnonzero(crossed)
                auc = np.trapezoid(curve, x=DELTA_FE, axis=0) / DELTA_FE[-1]
                predicted, spoiled = np.count_nonzero(LABELS[select] == 3), int(degraded[select].sum())
                for k, (hv, igd) in enumerate(curve):
                    rows.append(dict(
                        scenario=scenario, seed=seed, state=state, noise=eta, arm=arm, pilot=pilot,
                        offspring_FE=DELTA_FE[k], logical_FE=120 + DELTA_FE[k], HV=hv, IGD=igd,
                        parent_HV=target[0], parent_IGD=target[1], pool_hash=base.hashx(pool[:, :D]),
                        anchor_pool_hash_matches=exact_reconstruction,
                        degraded_pool=int(degraded.sum()), predicted_admitted=predicted,
                        degraded_admitted=spoiled, degraded_rate=spoiled / predicted if predicted else np.nan,
                        worst_rank=int(rank[select].max()), HV_AUC=auc[0], IGD_AUC=auc[1],
                        time_observed_FE=DELTA_FE[hits[0]] if len(hits) else DELTA_FE[-1],
                        right_censored=not len(hits),
                    ))
    return pd.DataFrame(rows), float(max(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    args = parser.parse_args()
    verified_inputs(args.archives, args.staging)
    base = importlib.import_module("r42_noise")
    app = importlib.import_module("r32_run")
    output = args.staging / "final_noise_blocks"
    output.mkdir(exist_ok=True)
    groups = [
        (args.staging / "R34_FDA_DF_Matched_FE_Evidence", PROTOCOL["scenarios"][:4]),
        (args.staging / "R32_APP_Matched_FE_Evidence", PROTOCOL["scenarios"][4:]),
    ]
    ledger = []
    for path, scenarios in groups:
        for task in load_anchors(path, scenarios):
            scenario, seed, *_ = task
            name = f"{scenario}_{seed}"
            pilot = scenario in {"FDA1", "DF2"} and seed < 34012
            block = args.staging / "R42_Noise_Fork_Evidence/blocks" / f"{name}.npz" if pilot else output / f"{name}.npz"
            if not block.exists():
                if args.verify_only:
                    raise FileNotFoundError(block)
                result = evaluate_anchor(task, base, app)
                tmp = block.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, **result)
                tmp.replace(block)
                print(f"Completed {name}", flush=True)
            if args.no_analysis:
                continue
            rows_file = output / f"{name}.csv"
            verified = output / f"{name}.json"
            stamp = digest(block)
            record = json.loads(verified.read_text()) if verified.exists() else {}
            if record.get("verification_schema") == 2 and record.get("protocol") == digest(PROTOCOL_PATH) and record.get("sha256") == stamp and rows_file.exists() and record.get("csv_sha256") == digest(rows_file):
                ledger.append(record)
                continue
            with np.load(block, allow_pickle=False) as run:
                if not pilot:
                    assert run["protocol_sha256"].item() == digest(PROTOCOL_PATH)
                rows, error = verify_and_record(task, run, base, app, pilot)
                record = dict(
                    scenario=scenario, seed=seed, pilot=pilot, sha256=stamp, protocol=digest(PROTOCOL_PATH), verification_schema=2,
                    original_hash_mismatches=int((~rows.anchor_pool_hash_matches).sum() // 32),
                    physical_FE=9 * (40 + 4 * 80 + 4 * 2 * 120), logical_FE=9 * 4 * 2 * 240,
                    offline_archive_FE=None if pilot else int(run["reconstruction_FE"]),
                    oracle_objective_vector_checks=9 * (40 + 4 * (80 + 2 * 4 * N)),
                    wall_seconds=None if pilot else float(run["wall_seconds"]),
                    compute_seconds=None if pilot else float(run["compute_seconds"]), max_metric_error=error,
                )
            atomic_csv(rows, rows_file)
            record["csv_sha256"] = digest(rows_file)
            temporary = verified.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
            temporary.replace(verified)
            ledger.append(record)
            print(f"Verified {name}", flush=True)
    if not args.no_analysis:
        assert len(ledger) == 180
        led = pd.DataFrame(ledger)
        all_rows = pd.concat([pd.read_csv(output / f"{row['scenario']}_{row['seed']}.csv") for row in ledger], ignore_index=True)
        assert len(all_rows) == 180 * 9 * 4 * 2 * 4
        assert not all_rows.duplicated(["scenario", "seed", "state", "noise", "arm", "logical_FE"]).any()
        assert all_rows.groupby(["scenario", "seed", "state", "noise"]).pool_hash.nunique().eq(1).all()
        atomic_csv(led, output / "block_ledger.csv")
        atomic_csv(all_rows, output / "all_checkpoints.csv")


if __name__ == "__main__":
    main()
