# Memory-Assisted Predictive Redeployment (PRR-NSGA-II)

Unified post-revision source-code repository, frozen experimental protocols, benchmark validation suite, matched-FE dynamic comparators, statistical verification scripts, JSON summary records, and unit tests accompanying:

> **Selection-filtered predictive redeployment for dynamic multi-objective evolutionary optimization: A mathematical modelling and simulation study**  
> *(Journal of Mathematical Sciences and Modelling — JMSM, Revised Submission)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20327987.svg)](https://doi.org/10.5281/zenodo.20327987)

## Corrected APP analysis · 13 December 2026

The current two-objective code assigns identical objective pairs the same Pareto rank. The D = 30 APP runner generates analytical reference sets and runs without the historical runtime archives. The [reanalysis note](docs/reanalysis-2026-12-13.md) documents the revised procedure, how to run it and the limits of historical replication. The [updated joint tests](results/statistics/scale_app_tests.json) report six significant comparisons out of 12. Five favor filtered admission. One favors uniform memory replacement on APP-SCHEDULING MIGD.

The [historical APP summaries](results/archive/v2.0.0) preserve the previous grid results. The archived D = 10 local PPS comparison gave 21 wins and two losses for filtered admission. Its replication gave 19 wins and three losses. The historical ranking implementation used at runtime is not established for every trajectory.

> **Version & branch policy:** The latest published GitHub release is [v2.0.0](https://github.com/ErcanErkalkan/Memory-Assisted-Predictive-Redeployment/releases/tag/v2.0.0) (5 December 2026). The `main` branch contains later source, analysis and verification updates. Cite the exact commit for the corrected analysis. Generated manuscripts, tables, figures, CSV ledgers and raw NPZ archives are intentionally excluded from Git tracking. The Zenodo version history shown by the author on 11 December 2026 records [v2.1.0 (verification and evidence package)](https://doi.org/10.5281/zenodo.25090534), [v2.0.0](https://doi.org/10.5281/zenodo.24859714), [v1.0.0](https://doi.org/10.5281/zenodo.20327988), and [the concept DOI](https://doi.org/10.5281/zenodo.20327987). The public record and deposited file checksums have not yet been independently retrieved. The Zenodo evidence release is distinct from the latest tagged GitHub software release. Cite the Git tag or commit for a specific software snapshot.

---

## Repository Structure

```text
.
├── README.md                  # Project overview, experimental summary, and reproduction commands
├── LICENSE                    # MIT License
├── CITATION.cff               # Software citation metadata (ORCID & Zenodo DOI)
├── requirements.txt           # Pinned Python dependencies
├── run_pipeline.py            # Single-command unit-test, benchmark-validation, and smoke-test CLI
├── src/                       # Unified Python source code
│   ├── cec_report.py          # Independent CEC 2018 DF1–DF14 report-equation implementation
│   ├── validate_benchmarks.py # Dual-transcription DF1–DF14 validator (151,704 vectors + 571,512 witnesses)
│   ├── smoke_baselines.py     # Native pymoo 0.6.1.6 NSGA-II and D-NSGA-II smoke harness
│   ├── v0_dynamic_prr_core.py # Core adapted benchmark objectives, operators, and PRR routines
│   ├── nominal_grid.py        # 20-scenario nominal grid & 4-scenario 10-arm ablation runner
│   ├── dnsga2_matched.py      # Matched-FE pymoo 0.6.1.6 D-NSGA-II (version A) comparator
│   ├── pps_matched.py         # Matched-FE Apache-2.0 FlexDMO PPS comparator (local & pymoo ops)
│   ├── three_objective.py     # Report-equation DF10/DF11 3-objective diagnostic runner
│   ├── analytical.py          # D30 KKT and two-piece reference witnesses
│   ├── ranking.py             # Strict two-objective Pareto ranks
│   ├── verify_reanalysis.py   # Optional cross-check with supplementary data
│   ├── scale_app.py           # Large-scale (N=100, d=30, B=700 FE/state) APP scalability runner
│   ├── noise_forks.py         # 6-scenario conditional prediction-noise fork runner
│   ├── analyze_results.py     # Primary paired Wilcoxon, Holm, bootstrap, Friedman/Nemenyi analysis
│   ├── verify_statistics_independent.py  # Independent second-path verifier, 10k permutations & subgroups
│   ├── make_figures.py        # Recovery curve plot & LaTeX table generator
│   ├── profile_runtime.py     # Serial CPU/wall-clock/RSS hardware profiler
│   └── audit_references.py    # Bibliography & claim-reference verifier
├── protocols/                 # Archived protocols and the corrected APP specification
├── results/
│   ├── archive/v2.0.0/        # Previous APP results retained for comparison
│   ├── statistics/            # Verified JSON statistical outputs, summaries & subgroup records
│   ├── validation/            # Benchmark cross-validation, baseline fidelity & theory audit reports
│   └── processed/             # Runtime environment & reconciliation JSON records
└── tests/
    ├── test_core.py           # Core pytest unit test suite
    └── test_reanalysis.py     # Ties, analytical references and joint signed-rank tests
```

---

## Quickstart Verification

Install pinned dependencies in a virtual environment:

```bash
pip install -r requirements.txt
```

Run the code-only verification stages (not a full experimental replay):

```bash
# 1. Core unit tests + CEC 2018 DF1–DF14 dual-transcription validation (151,704 vectors + 571,512 witnesses)
python run_pipeline.py --stage validate

# 2. Native pymoo 0.6.1.6 NSGA-II and D-NSGA-II smoke tests
python run_pipeline.py --stage smoke

# Or run all code-only verification stages together
python run_pipeline.py --stage all
```

---

## Experiment summaries

D = 30 uses the 13 December rerun. The other rows report archived results with the separate D = 10 sensitivity analysis linked above.

| Experiment Family | Protocol ID | Trajectories / Forks | Exact Optimizer FE | Key Result (Holm-adjusted, $\alpha=0.05$) |
|---|---|---:|---:|---|
| 20-Scenario Nominal Grid (`N=40, d=10, B=280`) | `FINAL-GRID-01` | 3,000 unique | 8,400,000 | Filtered vs. Direct: 0/40 sig.; vs. `memory_random`: 0–26; vs. `pymoo` scheduled NSGA-II: 17–20 |
| Matched-FE `pymoo` D-NSGA-II vA | `FINAL-DNSGA2-MFE-01` | 600 | 1,680,000 | 40/40 sig.: **7 filtered**, **33 D-NSGA-II** (0 stale cached endpoints) |
| Matched-FE Apache-2.0 FlexDMO PPS | `FINAL-PPS-MFE-01` | 1,200 (2 arms) | 3,360,000 | Archived local operators **21 filtered, 2 PPS** (replication **19 filtered, 3 PPS**); `pymoo` SBX/PM ops: **6 filtered, 33 PPS** (combined mating/survival configurations; not an isolated operator effect) |
| 4-Scenario 10-Arm Ablation | `FINAL-ABLATION-01` | 1,200 | 3,360,000 | 34/72 sig. (**21** complete arm, **13** intervention) |
| Large-Scale APP (`N=100, d=30, B=700`) | [SCALE-APP-02](protocols/scale_app_reanalysis.json) | 240 | 1,680,000 | 6/12 significant. **5 filtered, 1 memory_random**. Resource MHV vs. direct p = 0.0073. Scheduling MIGD vs. memory_random p = 0.0030. |
| 3-Objective DF10/DF11 Diagnostic | `FINAL-3OBJ-01` | 240 | 672,000 | 4/12 sig. (2 favoring filtering) |
| 6-Scenario Prediction-Noise Extension | `FINAL-NOISE-01` | 6,480 paired forks | 2,138,400 phys. | Fewer/equal/more degraded predictions admitted in 4,051/2,372/57 paired forks; 0/48 endpoint quality contrasts sig. |

- **Benchmark validation:** All 14 CEC 2018 DF1–DF14 report equations agree with Apache-2.0 `FlexDMO` (commit `e4b51220`) to $\le 5.68 \times 10^{-14}$.
- **Algorithm provenance & boundaries:** `PlatEMO`'s `PPS.m` implements constrained *Push-and-Pull Search* (Fan et al., 2019) and is disambiguated from Zhou, Jin & Zhang (2014) PPS. Author-distributed canonical repositories for RVCP, T-DMOEA, AB-DMOEA, and ARMS remain unavailable or unlicensed and are excluded from primary inference.


## Verification scope and limitations (11 December 2026)

The nominal comparison comprises eight arms, 20 scenarios and 30 seeds (4,800 trajectories, 48,000 environmental states and 13,440,000 charged objective-vector evaluations). The nominal table includes seven arms (4,200 trajectories); scheduled library NSGA-II contributes the remaining 600. The comparator rows in the summary above are components of this total, not additional nominal campaigns.

The earlier automated archive checks are documented in [the verification scope note](docs/verification-scope-2026-12-11.md). They are technical checks (see [Research assistance disclosure](DISCLOSURE.md)), not independent human certification, and do not imply equivalence from nonsignificance, full optimizer replay, original-author comparator fidelity, or recovery of missing historical files. Zenodo v2.1.0 is recorded as published in the author-provided publication confirmation; no new GitHub software tag is asserted. The full archive is not available from this code-only repository.
