"""Run upstream pymoo algorithms under their native iteration semantics."""
import argparse
import hashlib
import inspect
import json
from importlib import metadata
from pathlib import Path

import numpy as np
from pymoo.algorithms.moo.dnsga2 import DNSGA2
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem

from cec_report import objectives


class ObservableDynamicProblem(Problem):
    def __init__(self):
        super().__init__(n_var=10, n_obj=2, xl=0, xu=1)
        self.state = 0
        self.call_sizes = []

    def _evaluate(self, x, out, *args, **kwargs):
        assert ((0 <= x) & (x <= 1)).all()
        self.call_sizes.append(len(x))
        out["F"] = objectives(1, x, self.state / 5)


def smoke(destination):
    rows = []
    for algorithm in (NSGA2, DNSGA2):
        p = ObservableDynamicProblem()
        a = algorithm(pop_size=40).setup(p, seed=1989464, termination=("n_gen", 15))
        source = Path(inspect.getsourcefile(algorithm))
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        for i in range(15):
            p.state = i // 5 if algorithm is DNSGA2 else 0
            call = len(p.call_sizes)
            old = a.evaluator.n_eval
            a.next()
            f = a.pop.get("F")
            assert np.isfinite(f).all() and f.shape == (40, 2)
            spent = a.evaluator.n_eval - old
            sizes = p.call_sizes[call:]
            assert spent == sum(sizes) > 0
            expected = objectives(1, a.pop.get("X"), p.state/5)
            rows.append(dict(algorithm=algorithm.__name__, package=metadata.version("pymoo"),
                             sha256=sha, iteration=i+1, state=p.state, FE=spent,
                             batch_sizes=sizes, population_stale=int(np.any(abs(f-expected)>1e-12,axis=1).sum())))
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"baseline_native_smoke.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(len(rows), "checked iterations;", sum(r["FE"] for r in rows), "smoke objective-vector evaluations")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    smoke(p.parse_args().output)
