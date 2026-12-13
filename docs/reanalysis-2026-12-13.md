# Two-objective ranking and APP reanalysis

**13 December 2026.** This revision updates the two-objective selection routine and the D = 30 application experiments. The [original GitHub tag](https://github.com/ErcanErkalkan/Memory-Assisted-Predictive-Redeployment/tree/v2.0.0), [original scalability protocol](../protocols/scalability_app_protocol.json) and [historical APP summaries](../results/archive/v2.0.0) remain available. The previously reported software and evidence DOIs refer to earlier versions. This change has no new DOI.

## Code and execution

- [Ranking](../src/ranking.py) processes exact duplicates together. Each labeled row survives as a distinct candidate. For minimization, equal pairs alone receive ranks [0, 0]. Increasing the first coordinate while holding the second constant still constitutes strict deterioration. No tolerance is applied to dominance. Crowding only breaks ties within a rank.
- [The reference construction](../src/analytical.py) uses the KKT fixed point on APP-RESOURCE and the two analytical pieces on APP-SCHEDULING. The prior finite grid included dominated points. The revised sampling rule is retrospective. For each of 20 states it takes 1,001 distinct images uniformly spaced along the monotone coordinate f1 minus f2, including both endpoints. The code checks the decision bounds, objective images, ordering and analytical residuals.
- [The APP runner](../src/scale_app.py) binds the public selection code and reconstructed random streams directly. Its D = 30 experiment runs without the historical runtime modules, external archives or a network connection. The original scenario-level HV boxes are unchanged. Search does not use MIGD samples. The protocol digest and a separate output folder prevent reuse of the old grid ledgers.

Run from the repository root after installing the pinned dependencies. The recorded run used Python 3.12.16 on Linux with NumPy 2.4.3, SciPy 1.17.1, pandas 3.0.1 and one numerical thread per worker. Wall times are specific to this environment.

```bash
python run_pipeline.py --stage all
python src/scale_app.py --staging staging/app --workers 4
python src/scale_app.py --staging staging/app --analysis
```

The first command runs unit tests, benchmark validation and baseline smoke tests. The second generates the 20 reference sets and 240 trajectories. The third re-evaluates decisions and checks ranks and both indicators independently before aggregating seed means. Outputs are written under the chosen staging directory. For a short trial, append `--smoke` to the second command. A smoke run is insufficient for the analysis.

## D = 30 results

Every run used 700 objective-vector evaluations in each of 10 states. The 240 new runs account for 1,680,000 evaluations. All 30 paired seeds per scenario enter the new analysis. For each comparison the analysis takes the mean across states per run, then tests matched seed differences. Both metrics, three comparators and both scenarios form a single family of 12 two-sided signed-rank tests with Holm adjustment.

| Scenario | Arm | MHV | MIGD |
| --- | --- | ---: | ---: |
| APP-RESOURCE | filtered | 0.779784 | 0.096757 |
| APP-RESOURCE | direct | 0.778130 | 0.097219 |
| APP-RESOURCE | memory_random | 0.778891 | 0.095972 |
| APP-RESOURCE | local_rank_control | 0.762269 | 0.113519 |
| APP-SCHEDULING | filtered | 0.770953 | 0.118693 |
| APP-SCHEDULING | direct | 0.770907 | 0.119241 |
| APP-SCHEDULING | memory_random | 0.772206 | 0.114730 |
| APP-SCHEDULING | local_rank_control | 0.760746 | 0.134956 |

Six comparisons pass the 0.05 threshold. Filtered admission leads the local control on both metrics in both scenarios. It also leads direct admission on resource MHV (adjusted p = 0.007267). Uniform memory replacement has lower scheduling MIGD than filtered admission (adjusted p = 0.003041). The latter comparison also crossed the threshold under a separate parameter-sampling sensitivity check (adjusted p = 0.046477).

[Amended protocol](../protocols/scale_app_reanalysis.json) · [Seed means](../results/statistics/scale_app_seed_means.json) · [Means and standard deviations](../results/statistics/scale_app_table.json) · [Joint tests](../results/statistics/scale_app_tests.json) · [Run summary](../results/statistics/scale_app_validation_summary.json)

## What the historical comparison establishes

With the previous reference grid, both run-level indicators matched the archive to within 2e-12 in 231 of 240 D = 30 runs. Initial hashes matched for 240 runs and first-change hashes matched for 180 runs with a response. The new analysis uses all 240 reruns. Their populations and 2,400 state-level indicator pairs matched those supplied with the new reanalysis. This agreement concerns the newly generated evidence. The historical runtime bindings remain unresolved.

The D = 10 tables retain their archived status. The separate replication gives the following comparison at the same tolerance.

| Experiment | Runs matching both archived indicators | Changes in significance decisions |
| --- | ---: | ---: |
| Local nominal | 2,389 / 2,400 | 0 |
| Ablation | 1,188 / 1,200 | 0 |
| Local-operator PPS | 216 / 600 | 3 of 40 |

For local PPS the filtered win / nonsignificant / loss count changes from 21 / 17 / 2 to 19 / 18 / 3. The FDA1 MHV and DF4-HS MIGD comparisons became nonsignificant. The dMOP2-HS MHV comparison favored PPS. The data do not isolate the cause of these differences. The earlier conditional-fork audit found 12,960 matching immediate selection orders. At 174 of 1,620 source events the reconstructed pool differed in hash from the historical nominal pool. The number of positive-noise pairs with fewer degraded admissions was 4,051 in the archive and 4,052 in the reconstruction. Both analyses found zero significant endpoint differences in 48 tests.

Applying the same Holm families to sign flips and signed ranks gave matching decisions in 375 of 376 comparisons. FDA2 MIGD versus local NSGA-II was the exception, with adjusted p = 0.0576 and 0.0426, respectively. The permutation check combines 364 archived rows and 12 new APP rows.

## Optional cross-check with the accompanying experiment supplement

The repository contains code, protocols and numerical summaries. The two evidence ZIPs accompany the revision separately. The following command checks the original complete experiment ZIP against the repository and a fresh local run. Substitute the actual file path. Omit the staging argument to skip the local run comparison.

```bash
python src/verify_reanalysis.py JMSM_1989464_Tam_Deney_Eki.zip --staging staging/app
```

The compact file `JMSM_1989464_Kontrol_Eki.zip` also works. It includes all objective populations and the analytical reference decisions. The complete file adds optimizer decision vectors, grid counterexamples, anchors and replication inputs. The checker reads the sealed data without executing code from the ZIP. Its expected archive digests are recorded in [verify_reanalysis.py](../src/verify_reanalysis.py). See the [Research assistance disclosure](../DISCLOSURE.md) for the scope of numerical checks and code reconstruction. The replication does not establish the historical call path or certify the original author implementations of external comparators.
