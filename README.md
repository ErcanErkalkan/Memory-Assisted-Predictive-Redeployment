# Memory-Assisted Predictive Redeployment (PRR-NSGA-II)

Unified post-revision source-code repository, frozen experimental protocols, benchmark validation suite, matched-FE dynamic comparators, statistical verification scripts, JSON summary records, and unit tests accompanying:

> **Selection-filtered predictive redeployment for dynamic multi-objective evolutionary optimization: A mathematical modelling and simulation study**  
> *(Journal of Mathematical Sciences and Modelling — JMSM, Revised Candidate)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Version & branch policy:** This repository uses a single unified `main` branch (`v2.0.0`) containing source code, frozen JSON protocols, JSON verification records, documentation, and unit tests. Generated manuscript PDFs, LaTeX tables, figures, CSV ledgers, and raw binary trajectory archives (~325 MB of `.npz` blocks) are intentionally excluded from Git tracking and archived separately. The historical initial-submission snapshot linked to Zenodo DOI `10.5281/zenodo.20327988` remains permanently preserved at Git tag `v1.0.0`.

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
│   ├── scale_app.py           # Large-scale (N=100, d=30, B=700 FE/state) APP scalability runner
│   ├── noise_forks.py         # 6-scenario conditional prediction-noise fork runner
│   ├── analyze_results.py     # Primary paired Wilcoxon, Holm, bootstrap, Friedman/Nemenyi analysis
│   ├── verify_statistics_independent.py  # Independent second-path verifier, 10k permutations & subgroups
│   ├── make_figures.py        # Recovery curve plot & LaTeX table generator
│   ├── profile_runtime.py     # Serial CPU/wall-clock/RSS hardware profiler
│   └── audit_references.py    # Bibliography & claim-reference verifier
├── protocols/                 # Frozen JSON specifications for all 7 experimental families
├── results/
│   ├── statistics/            # Verified JSON statistical outputs, summaries & subgroup records
│   ├── validation/            # Benchmark cross-validation, baseline fidelity & theory audit reports
│   └── processed/             # Runtime environment & reconciliation JSON records
└── tests/
    └── test_core.py           # Core pytest unit test suite
```

---

## Quickstart Verification

Install pinned dependencies in a virtual environment:

```bash
pip install -r requirements.txt
```

Run the self-contained verification stages:

```bash
# 1. Core unit tests + CEC 2018 DF1–DF14 dual-transcription validation (151,704 vectors + 571,512 witnesses)
python run_pipeline.py --stage validate

# 2. Native pymoo 0.6.1.6 NSGA-II and D-NSGA-II smoke tests
python run_pipeline.py --stage smoke

# Or run all code-only verification stages together
python run_pipeline.py --stage all
```

---

## Summary of Verified Experiments & Findings

| Experiment Family | Protocol ID | Trajectories / Forks | Exact Optimizer FE | Key Result (Holm-adjusted, $\alpha=0.05$) |
|---|---|---:|---:|---|
| 20-Scenario Nominal Grid (`N=40, d=10, B=280`) | `FINAL-GRID-01` | 3,000 unique | 8,400,000 | Filtered vs. Direct: 0/40 sig.; vs. `memory_random`: 0–26; vs. `pymoo` scheduled NSGA-II: 17–20 |
| Matched-FE `pymoo` D-NSGA-II vA | `FINAL-DNSGA2-MFE-01` | 600 | 1,680,000 | 40/40 sig.: **7 filtered**, **33 D-NSGA-II** (0 stale cached endpoints) |
| Matched-FE Apache-2.0 FlexDMO PPS | `FINAL-PPS-MFE-01` | 1,200 (2 arms) | 3,360,000 | Local ops: **21 filtered, 2 PPS**; `pymoo` SBX/PM ops: **6 filtered, 33 PPS** (isolates operator confounding) |
| 4-Scenario 10-Arm Ablation | `FINAL-ABLATION-01` | 1,200 | 3,360,000 | 34/72 sig. (**21** complete arm, **13** intervention) |
| Large-Scale APP (`N=100, d=30, B=700`) | `FINAL-SCALE-APP-01` | 240 | 1,680,000 | 5/12 sig., **all 5 favoring filtered** (`APP-RESOURCE` HV vs. direct: $p_{\mathrm{Holm}}=0.0083$) |
| 3-Objective DF10/DF11 Diagnostic | `FINAL-3OBJ-01` | 240 | 672,000 | 4/12 sig. (2 favoring filtering) |
| 6-Scenario Prediction-Noise Extension | `FINAL-NOISE-01` | 6,480 paired forks | 2,138,400 phys. | Fewer degraded perturbations admitted in 4,051 vs. 57 forks; 0/48 endpoint quality contrasts sig. |

- **Benchmark validation:** All 14 CEC 2018 DF1–DF14 report equations agree with Apache-2.0 `FlexDMO` (commit `e4b51220`) to $\le 5.68 \times 10^{-14}$.
- **Algorithm provenance & boundaries:** `PlatEMO`'s `PPS.m` implements constrained *Push-and-Pull Search* (Fan et al., 2019) and is disambiguated from Zhou, Jin & Zhang (2014) PPS. Author-distributed canonical repositories for RVCP, T-DMOEA, AB-DMOEA, and ARMS remain unavailable or unlicensed and are excluded from primary inference.
- **Transparency & AI disclosure:** Generative AI coding tools assisted with code refactoring, experimental execution, mathematical/statistical verification, and documentation; full scope is documented in the revision archive and remains subject to independent author verification and journal editorial review.
