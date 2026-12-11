# Memory-Assisted Predictive Redeployment (PRR-NSGA-II)

Unified post-revision source-code repository, frozen experimental protocols, benchmark validation suite, matched-FE dynamic comparators, statistical verification scripts, JSON summary records, and unit tests accompanying:

> **Selection-filtered predictive redeployment for dynamic multi-objective evolutionary optimization: A mathematical modelling and simulation study**  
> *(Journal of Mathematical Sciences and Modelling — JMSM, Revised Submission)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20327987.svg)](https://doi.org/10.5281/zenodo.20327987)

> **Version & branch policy:** The latest published GitHub release is [v2.0.0](https://github.com/ErcanErkalkan/Memory-Assisted-Predictive-Redeployment/releases/tag/v2.0.0) (5 December 2026). The `main` branch may contain later documentation and verification updates that have not been released. Generated manuscripts, tables, figures, CSV ledgers and raw NPZ archives are intentionally excluded from Git tracking. The Zenodo version history shown by the author on 11 December 2026 records [v2.1.0 (verification and evidence package)](https://doi.org/10.5281/zenodo.25090534), [v2.0.0](https://doi.org/10.5281/zenodo.24859714), [v1.0.0](https://doi.org/10.5281/zenodo.20327988), and [the concept DOI](https://doi.org/10.5281/zenodo.20327987). The public record and deposited file checksums have not yet been independently retrieved. The Zenodo evidence release is distinct from the latest tagged GitHub software release. Cite the Git tag or commit for a specific software snapshot.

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

## Summary of Verified Experiments & Findings

| Experiment Family | Protocol ID | Trajectories / Forks | Exact Optimizer FE | Key Result (Holm-adjusted, $\alpha=0.05$) |
|---|---|---:|---:|---|
| 20-Scenario Nominal Grid (`N=40, d=10, B=280`) | `FINAL-GRID-01` | 3,000 unique | 8,400,000 | Filtered vs. Direct: 0/40 sig.; vs. `memory_random`: 0–26; vs. `pymoo` scheduled NSGA-II: 17–20 |
| Matched-FE `pymoo` D-NSGA-II vA | `FINAL-DNSGA2-MFE-01` | 600 | 1,680,000 | 40/40 sig.: **7 filtered**, **33 D-NSGA-II** (0 stale cached endpoints) |
| Matched-FE Apache-2.0 FlexDMO PPS | `FINAL-PPS-MFE-01` | 1,200 (2 arms) | 3,360,000 | Local ops: **21 filtered, 2 PPS**; `pymoo` SBX/PM ops: **6 filtered, 33 PPS** (combined mating/survival configurations; not an isolated operator effect) |
| 4-Scenario 10-Arm Ablation | `FINAL-ABLATION-01` | 1,200 | 3,360,000 | 34/72 sig. (**21** complete arm, **13** intervention) |
| Large-Scale APP (`N=100, d=30, B=700`) | `FINAL-SCALE-APP-01` | 240 | 1,680,000 | 5/12 sig., **all 5 favoring filtered** (`APP-RESOURCE` HV vs. direct: $p_{\mathrm{Holm}}=0.0083$) |
| 3-Objective DF10/DF11 Diagnostic | `FINAL-3OBJ-01` | 240 | 672,000 | 4/12 sig. (2 favoring filtering) |
| 6-Scenario Prediction-Noise Extension | `FINAL-NOISE-01` | 6,480 paired forks | 2,138,400 phys. | Fewer/equal/more degraded predictions admitted in 4,051/2,372/57 paired forks; 0/48 endpoint quality contrasts sig. |

- **Benchmark validation:** All 14 CEC 2018 DF1–DF14 report equations agree with Apache-2.0 `FlexDMO` (commit `e4b51220`) to $\le 5.68 \times 10^{-14}$.
- **Algorithm provenance & boundaries:** `PlatEMO`'s `PPS.m` implements constrained *Push-and-Pull Search* (Fan et al., 2019) and is disambiguated from Zhou, Jin & Zhang (2014) PPS. Author-distributed canonical repositories for RVCP, T-DMOEA, AB-DMOEA, and ARMS remain unavailable or unlicensed and are excluded from primary inference.


## Verification scope and limitations (11 December 2026)

The nominal comparison comprises eight arms, 20 scenarios and 30 seeds (4,800 trajectories, 48,000 environmental states and 13,440,000 charged objective-vector evaluations). The nominal table includes seven arms (4,200 trajectories); scheduled library NSGA-II contributes the remaining 600. The comparator rows in the summary above are components of this total, not additional nominal campaigns.

The latest automated archive checks are documented in [the verification scope note](docs/verification-scope-2026-12-11.md). They are AI-assisted technical checks, not independent human certification, and do not imply equivalence from nonsignificance, full optimizer replay, original-author comparator fidelity, or recovery of missing historical files. Zenodo v2.1.0 is recorded as published in the author-provided publication confirmation; no new GitHub software tag is asserted. The full archive is not available from this code-only repository.
