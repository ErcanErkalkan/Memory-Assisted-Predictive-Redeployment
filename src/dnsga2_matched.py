"""Run a budget-limited D-NSGA-II library comparison and retain native FE batches."""
import argparse
from functools import lru_cache
import importlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.dnsga2 import DNSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling

from analyze_results import paired, holm, write
from nominal_grid import ROOT, P, CountedProblem, feasible_witnesses, digest
from noise_forks import verified_inputs, metric, oracle_metric


PROTOCOL = ROOT/"protocols/dnsga2_matched_protocol.json"
ARM = "pymoo_dnsga2_budget"
N, D, T, B = 40, 10, 10, 280
K_DETECT = 4


class MonitoredProblem(CountedProblem):
    def __init__(self,v,scenario):
        super().__init__(v,scenario)
        self.charges=[]

    def _evaluate(self,x,out,*args,**kwargs):
        self.charges.append(len(x))
        super()._evaluate(x,out,*args,**kwargs)


def trajectory(case, seed, refs, box, base):
    x0 = base.rng(case,seed,-1,"init").random((N,D))
    a = DNSGA2(pop_size=N, sampling=x0, version="A", perc_detect_change=.1, perc_diversity=.3, eps=0)
    p = MonitoredProblem(base.v,case)
    a.setup(p, seed=int(base.rng(case,seed,-1,"dnsga2-seed").integers(2**32)),termination=("n_gen",1000))
    mate = a.mating.do

    def cap(problem,pop,n_offsprings,**kwargs):
        return mate(problem,pop,min(n_offsprings,B-p.fe),**kwargs)

    a.mating.do = cap
    started=time.perf_counter()
    endpoints=[]
    ledger=[]
    for state,front in enumerate(refs):
        p.state,p.fe,p.calls=state,0,0
        p.charges=[]
        begin=a.evaluator.n_eval
        initialization=detector=refresh=offspring=stale_observed=max_offspring=0
        while p.fe < B:
            left=B-p.fe
            a.n_offsprings=left if left <= 2*N+K_DETECT else N
            i=len(p.charges)
            a.next()
            batches=p.charges[i:]
            if state==0 and i==0:
                assert batches==[N]
                initialization+=N
                a.initialization.sampling=FloatRandomSampling()
                continue
            assert len(batches) in (2,3) and batches[0]==K_DETECT
            if len(batches)==3:
                assert batches[1]==N
                refresh+=batches[1]
            detector+=batches[0]
            offspring+=batches[-1]
            max_offspring=max(max_offspring,batches[-1])
        assert p.fe==a.evaluator.n_eval-begin==initialization+detector+refresh+offspring==B
        x,f_cached=a.pop.get("X","F")
        f=base.v.eval_objectives(x,case,state,T,count=False)
        stale_observed=int(np.any(abs(f-f_cached)>1e-12,axis=1).sum())
        indicators=metric(f,front,box,base)
        np.testing.assert_allclose(indicators,oracle_metric(f,front,box),atol=2e-12,rtol=0)
        endpoints.append(np.c_[x,f,f_cached])
        ledger.append([initialization,detector,refresh,offspring,B,p.calls,stale_observed,max_offspring,N,*indicators])
    return dict(rows=np.array(ledger),endpoints=np.array(endpoints),initial_hash=base.hashx(x0),protocol_sha256=digest(PROTOCOL),
                box=box,elapsed=time.perf_counter()-started)


def setup(staging,archives):
    verified_inputs(archives,staging)
    base=importlib.import_module("r42_noise")
    app=importlib.import_module("r32_run")
    return base,app


def main(archives,staging,smoke=False):
    if importlib.metadata.version("pymoo")!="0.6.1.6":
        raise RuntimeError("Use pinned pymoo 0.6.1.6")
    base,app=setup(staging,archives)
    folder=staging/("dnsga2_matched_smoke" if smoke else "final_dnsga2_blocks")
    folder.mkdir(exist_ok=True)
    cases=[*P["scenarios"],"FDA1","FDA2","DF1","DF2","APP-RESOURCE","APP-SCHEDULING"]
    for s in (["DF4-HS","FDA2","APP-SCHEDULING"] if smoke else cases):
        refs=[feasible_witnesses(s,t,base,app) for t in range(T)]
        combined=np.vstack(refs)
        if s.startswith("APP-"):
            box,start=app.BOX[s],32000
        elif s in P["scenarios"]:
            box=np.maximum(1.2,combined.max(0)+.2*np.maximum(combined.max(0)-combined.min(0),1))
            start=P["seed_start"]
        else:
            box,start=base.box,34000
        for seed in range(start,start+(1 if smoke else 30)):
            point=folder/f"{s}__{seed}__{ARM}.npz"
            if not point.exists():
                trial=trajectory(s,seed,refs,box,base)
                temporary=point.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream,**trial)
                temporary.replace(point)
            with np.load(point,allow_pickle=False) as block:
                assert block["protocol_sha256"].item()==digest(PROTOCOL)
                assert block["endpoints"].shape==(T,N,D+4)
                assert (block["rows"][:,:4].sum(axis=1)==B).all()
        print(f"{s}: {1 if smoke else 30} budget-limited D-NSGA-II seeds checked",flush=True)


def analysis(staging):
    stats=ROOT/"results/statistics"
    filtered=pd.read_csv(stats/"nominal_seed_means.csv")
    filtered=filtered[filtered.arm.eq("filtered")].set_index(["scenario","seed"])
    cols=["initialization","change_detection","refresh","offspring","FE","calls","stale_cached_rows","largest_batch","offline_FE","HV","IGD"]
    records=[]
    for path in sorted((staging/"final_dnsga2_blocks").glob("*.npz")):
        case,seed,_=path.stem.split("__")
        with np.load(path,allow_pickle=False) as b:
            d=pd.DataFrame(b["rows"],columns=cols).assign(scenario=case,seed=int(seed),state=np.arange(T))
            main = staging/"final_nominal_blocks"/f"{case}__{seed}__filtered.npz"
            if main.exists():
                with np.load(main,allow_pickle=False) as a:
                    assert a["initial_hash"].item()==b["initial_hash"].item()
            else:
                ledger="R32_APP_Matched_FE_Evidence" if case.startswith("APP-") else "R34_FDA_DF_Matched_FE_Evidence"
                old=archived_initial(staging,ledger)
                assert old[case,int(seed)]==b["initial_hash"].item()
            records.append(d)
    r=pd.concat(records,ignore_index=True)
    assert len(r)==6000 and not r.duplicated(["scenario","seed","state"]).any()
    assert r.FE.eq(B).all()
    r.to_csv(stats/"dnsga2_matched_state_ledger.csv",index=False)
    units=r.groupby(["scenario","seed"])[["HV","IGD"]].mean()
    assert filtered.index.difference(units.index).empty and units.index.difference(filtered.index).empty
    tests=[]
    for case in units.index.get_level_values(0).unique():
        a,b=filtered.loc[case].sort_index(),units.loc[case].sort_index()
        assert a.index.equals(b.index)
        for m,k in (("HV",1),("IGD",-1)):
            tests.append(dict(scenario=case,metric=m,comparator=ARM,**paired(k*a[m],k*b[m],(case,m,ARM))))
    out=pd.DataFrame(tests)
    out["p_holm"]=holm(out.p)
    write(out,stats,"dnsga2_matched_tests")
    results={"trajectories":len(units),"optimizer_FE":int(r.FE.sum()),"offline_endpoint_FE":int(r.offline_FE.sum()),
             "detector_FE":int(r.change_detection.sum()),"refresh_FE":int(r.refresh.sum()),"largest_offspring_batch":int(r.largest_batch.max()),
             "states_with_stale_cached_rows":int(r.stale_cached_rows.gt(0).sum()),
             "adjusted_significant":int(out.p_holm.lt(.05).sum()),
             "filtered_favorable":int((out.p_holm.lt(.05)&out["mean"].gt(0)).sum())}
    (stats/"dnsga2_matched_summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


@lru_cache
def archived_initial(staging,folder):
    f=pd.read_csv(staging/folder/"state_ledger.csv")
    return f[f.arm.eq("filtered")&f.state.eq(0)].set_index(["scenario","seed"]).initial_hash.to_dict()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path,required=True)
    p.add_argument("--staging",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--analysis",action="store_true")
    a=p.parse_args()
    if a.analysis:
        analysis(a.staging)
    else:
        main(a.archives,a.staging,a.smoke)
