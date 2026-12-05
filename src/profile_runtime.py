"""Measure a fresh serial resource-use diagnostic on three declared seeds."""
import argparse
import csv
import importlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from nominal_grid import ROOT, LIBRARY, feasible_witnesses, run, verified_inputs


def main(archives, staging):
    started = time.perf_counter()
    verified_inputs(archives,staging)
    base = importlib.import_module("r42_noise")
    app = importlib.import_module("r32_run")
    scenario = "FDA2"
    refs = [feasible_witnesses(scenario,t,base,app) for t in range(10)]
    arms = ["filtered","direct","local_rank_control",LIBRARY]
    rows = []
    for seed in range(56300,56303):
        order = np.random.default_rng(seed).permutation(arms)
        for arm in order:
            out = run(scenario,seed,arm,refs,base.box,base)
            ledger = out["rows"]
            mem = psutil.Process().memory_info()
            rows.append(dict(scenario=scenario,seed=seed,arm=arm,N=40,d=10,objective_count=2,
                             max_candidates=80 if arm in ("filtered","direct") else 0,
                             peak_archive_rows=int(max(ledger[:,6])),peak_history_rows=int(max(ledger[:,7])),
                             objective_vector_FE=int(ledger[:,4].sum()),scalar_objective_values=2*int(ledger[:,4].sum()),
                             calls=int(ledger[:,5].sum()),objective_cpu=out["objective_cpu_seconds"],metric_cpu=out["metrics_cpu_seconds"],
                             maintenance_cpu=out["maintenance_cpu_seconds"],elapsed=out["wall_seconds"],total_cpu=out["cpu_seconds"],
                             scheduled_detector_FE=0,process_session_peak_rss_bytes=getattr(mem,"peak_wset",None),process_rss_after=mem.rss))
    dest=ROOT/"results/processed"
    dest.mkdir(exist_ok=True)
    with (dest/"serial_resource_diagnostic.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    info=dict(os=platform.platform(),processor=platform.processor(),logical_cores=psutil.cpu_count(),memory_bytes=psutil.virtual_memory().total,
              python=platform.python_version(),packages={x:importlib.metadata.version(x) for x in ["numpy","scipy","pandas","pymoo","psutil"]},
              profile_wall_seconds=time.perf_counter()-started,profile_trajectory_count=len(rows),
              profile_FE=sum(r["objective_vector_FE"] for r in rows),
              scope="Serial FDA2 profiling only; process-session peak RSS includes interpreter, NumPy/SciPy and references. Other work can affect wall time.")
    (dest/"runtime_environment.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging",type=Path,required=True)
    p.add_argument("--archives",type=Path,required=True)
    a=p.parse_args()
    main(a.archives,a.staging)
