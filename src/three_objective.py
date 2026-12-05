"""Run the equal-budget report-model DF10 and DF11 comparison."""
import argparse
import importlib
import json
from pathlib import Path

from nominal_grid import ROOT, run, rank_oracle, verified_inputs, digest
import cec_report as c

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


PROTOCOL = ROOT / "protocols/three_objective_protocol.json"


def ev(x, scenario, state, states, *, count=False):
    case = int(scenario[2:])
    lo, hi = c.bounds(case, x.shape[1])
    return c.objectives(case, lo + x*(hi-lo), state/5)


def ranks(f):
    return NonDominatedSorting().do(f, return_rank=True)[1]


def main(archives, staging, smoke):
    verified_inputs(archives, staging)
    base = importlib.import_module("r42_noise")
    base.v.eval_objectives = ev
    base.ranks = ranks
    base.v.front_ranks_2d = ranks
    p = json.loads(PROTOCOL.read_text())
    folder = staging / ("three_objective_smoke" if smoke else "final_three_objective_blocks")
    folder.mkdir(exist_ok=True)
    for s in p["scenarios"]:
        case = int(s[2:])
        refs = [c.objectives(case,c.witnesses(case,10,t/5),t/5) for t in range(10)]
        box = np.full(3,p["box"][s])
        for seed in range(p["seed_start"],p["seed_start"] + (1 if smoke else p["seeds_per_case"])):
            for arm in p["arms"]:
                destination = folder/f"{s}__{seed}__{arm}.npz"
                tmp = destination.with_suffix(".partial")
                if not destination.exists():
                    result = run(s,seed,arm,refs,box,base,PROTOCOL)
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream,**result)
                    work = tmp
                else:
                    work = destination
                with np.load(work,allow_pickle=False) as data:
                    assert data["protocol_sha256"].item() == digest(PROTOCOL)
                    for state,xf in enumerate(data["endpoints"]):
                        f = xf[:,10:]
                        np.testing.assert_allclose(f,ev(xf[:,:10],s,state,10),atol=2e-12,rtol=0)
                        np.testing.assert_array_equal(rank_oracle(f),ranks(f))
                    assert data["rows"][:,4].sum() == 2800
                if work == tmp:
                    work.replace(destination)
            if (seed-p["seed_start"]+1) % 10 == 0 or smoke:
                print(f"{s}: {seed-p['seed_start']+1} seeds verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path,required=True)
    p.add_argument("--staging",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    main(a.archives,a.staging,a.smoke)
