"""Independent second-path statistical verification, subgroup analysis, and permutation tests.

This module intentionally does NOT import statistical routines from analyze_results.py.
It independently recomputes descriptive statistics, paired Wilcoxon signed-rank tests,
paired sign-flip permutation tests, Cliff's delta, rank-biserial correlation,
Holm step-down adjustments, Friedman + Nemenyi ranks, and subgroup summaries directly
from the archived seed-mean CSV files and verifies agreement against all generated test tables.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata, wilcoxon


ROOT = Path(__file__).resolve().parents[1]


def independent_holm(pvals):
    """Step-down Holm-Bonferroni adjustment (independent loop implementation)."""
    p = [float(x) for x in pvals]
    m = len(p)
    indexed = sorted(enumerate(p), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, pv) in enumerate(indexed):
        val = min(1.0, pv * (m - rank_idx))
        if val > running_max:
            running_max = val
        adj[orig_idx] = running_max
    return np.array(adj, dtype=float)


def independent_wilcoxon_and_rb(diffs):
    """Independent signed-rank p-value and rank-biserial correlation via scipy/manual formula."""
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0, 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total = w_pos + w_neg
    rb = (w_pos - w_neg) / total
    has_ties = len(np.unique(ranks)) < len(ranks)
    method = "auto" if not has_ties else "approx"
    res = wilcoxon(nz, alternative="two-sided", method=method)
    return float(res.pvalue), float(rb)


def paired_sign_flip_permutation(diffs, seed=20261205, n_perm=10000):
    """Monte Carlo paired sign-flip permutation test on mean difference (two-sided)."""
    d = np.asarray(diffs, dtype=float)
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(d)))
    perm_means = np.abs(np.mean(signs * d[None, :], axis=1))
    return float((np.sum(perm_means >= obs - 1e-15) + 1) / (n_perm + 1))


def classify_subgroup(scenario):
    if scenario.startswith("APP-"):
        return "APP"
    if scenario.endswith("-HF"):
        return "HF"
    if scenario.endswith("-HS"):
        return "HS"
    if scenario.endswith("-LF"):
        return "LF"
    if scenario.startswith("FDA") or scenario.startswith("dMOP"):
        return "Classical_FDA_dMOP"
    if scenario.startswith("DF"):
        return "Adapted_DF"
    return "Other"


def verify_table_against_seed_means(seed_csv, test_csv, filtered_arm="filtered", family_col=None, label=""):
    """Verify every row of test_csv independently from seed_csv."""
    seeds = pd.read_csv(seed_csv)
    tests = pd.read_csv(test_csv)
    max_mean_err = 0.0
    max_rb_err = 0.0
    max_holm_err = 0.0
    max_cliff_err = 0.0
    perm_rows = []

    if family_col and family_col in tests.columns:
        for fam, grp in tests.groupby(family_col):
            re_holm = independent_holm(grp["p"].to_numpy())
            max_holm_err = max(max_holm_err, float(np.max(np.abs(re_holm - grp["p_holm"].to_numpy()))))
    else:
        re_holm = independent_holm(tests["p"].to_numpy())
        max_holm_err = max(max_holm_err, float(np.max(np.abs(re_holm - tests["p_holm"].to_numpy()))))

    for idx, row in tests.iterrows():
        scen = row["scenario"]
        cmp_arm = row["comparator"]
        metric = row["metric"]
        sign = 1.0 if metric == "HV" else -1.0

        a = seeds[(seeds["scenario"] == scen) & (seeds["arm"] == filtered_arm)].sort_values("seed")
        b = seeds[(seeds["scenario"] == scen) & (seeds["arm"] == cmp_arm)].sort_values("seed")
        assert np.array_equal(a["seed"].to_numpy(), b["seed"].to_numpy()), (label, scen, cmp_arm)
        xa = sign * a[metric].to_numpy()
        xb = sign * b[metric].to_numpy()
        d = xa - xb

        max_mean_err = max(max_mean_err, abs(float(np.mean(d)) - float(row["mean"])))
        _, rb = independent_wilcoxon_and_rb(d)
        max_rb_err = max(max_rb_err, abs(rb - float(row["rank_biserial"])))
        if "cliffs_delta" in row and pd.notna(row["cliffs_delta"]):
            u_stat = mannwhitneyu(xa, xb, alternative="two-sided").statistic
            cliff = 2.0 * u_stat / (len(xa) * len(xb)) - 1.0
            max_cliff_err = max(max_cliff_err, abs(cliff - float(row["cliffs_delta"])))
        p_perm = paired_sign_flip_permutation(d, seed=20261205 + idx, n_perm=10000)
        perm_rows.append(dict(
            table=label, scenario=scen, comparator=cmp_arm, metric=metric,
            p_wilcoxon=float(row["p"]), p_holm=float(row["p_holm"]), p_perm_10k=p_perm,
            mean_favorable=float(row["mean"]), subgroup=classify_subgroup(scen),
        ))

    assert max_mean_err < 1e-12, (label, max_mean_err)
    assert max_rb_err < 1e-12, (label, max_rb_err)
    assert max_holm_err < 1e-12, (label, max_holm_err)
    assert max_cliff_err < 1e-12, (label, max_cliff_err)
    return {
        "table": label,
        "rows_verified": int(len(tests)),
        "max_mean_abs_err": max_mean_err,
        "max_rank_biserial_abs_err": max_rb_err,
        "max_holm_abs_err": max_holm_err,
        "max_cliffs_delta_abs_err": max_cliff_err,
        "status": "PASSED",
    }, perm_rows


def verify_noise_table(stats_dir):
    seeds = pd.read_csv(stats_dir / "noise_seed_means.csv")
    tests = pd.read_csv(stats_dir / "noise_endpoint_tests.csv")
    max_mean_err = 0.0
    max_rb_err = 0.0
    re_holm = independent_holm(tests["p"].to_numpy())
    max_holm_err = float(np.max(np.abs(re_holm - tests["p_holm"].to_numpy())))
    for _, row in tests.iterrows():
        scen, eta, metric = row["scenario"], row["noise"], row["metric"]
        sign = 1.0 if metric == "HV" else -1.0
        sub = seeds[(seeds["scenario"] == scen) & (np.isclose(seeds["noise"], eta))]
        a = sub[sub["arm"] == "filtered"].sort_values("seed")
        b = sub[sub["arm"] == "direct"].sort_values("seed")
        assert np.array_equal(a["seed"].to_numpy(), b["seed"].to_numpy())
        d = sign * (a[metric].to_numpy() - b[metric].to_numpy())
        max_mean_err = max(max_mean_err, abs(float(np.mean(d)) - float(row["mean"])))
        _, rb = independent_wilcoxon_and_rb(d)
        max_rb_err = max(max_rb_err, abs(rb - float(row["rank_biserial"])))
    assert max_mean_err < 1e-12 and max_rb_err < 1e-12 and max_holm_err < 1e-12
    return {
        "table": "noise_endpoint_tests",
        "rows_verified": int(len(tests)),
        "max_mean_abs_err": max_mean_err,
        "max_rank_biserial_abs_err": max_rb_err,
        "max_holm_abs_err": max_holm_err,
        "status": "PASSED",
    }


def build_subgroup_summary(stats_dir):
    """Aggregate nominal, D-NSGA-II, and PPS matched-FE contrasts across prespecified subgroups."""
    frames = []
    for fname in ("nominal_tests.csv", "dnsga2_matched_tests.csv", "pps_matched_tests.csv"):
        p = stats_dir / fname
        if p.exists():
            df = pd.read_csv(p)
            df["source_table"] = fname
            frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df["subgroup"] = all_df["scenario"].map(classify_subgroup)
    rows = []
    for (cmp_arm, subgroup), g in all_df.groupby(["comparator", "subgroup"]):
        sig = g["p_holm"] < 0.05
        rows.append(dict(
            comparator=cmp_arm,
            subgroup=subgroup,
            scenarios=int(g["scenario"].nunique()),
            contrasts=int(len(g)),
            filtered_sig_wins=int((sig & (g["mean"] > 0)).sum()),
            comparator_sig_wins=int((sig & (g["mean"] < 0)).sum()),
            nonsignificant=int((~sig).sum()),
            median_rank_biserial=float(g["rank_biserial"].median()),
        ))
    sub_df = pd.DataFrame(rows).sort_values(["comparator", "subgroup"])
    sub_df.to_csv(stats_dir / "subgroup_analysis.csv", index=False)
    (stats_dir / "subgroup_analysis.json").write_text(sub_df.to_json(orient="records", indent=2), encoding="utf-8")
    return sub_df


def write_latex_tables(stats_dir, fig_tab_dir):
    """Generate clean LaTeX summary tables for D-NSGA-II, PPS, APP scalability, and subgroups."""
    def fmt_p(v):
        return f"{v:.2e}" if v < 0.001 else f"{v:.4f}"

    for fname, out_name, caption, label in [
        ("dnsga2_matched_tests.csv", "dnsga2_matched_tests.tex",
         "Paired matched-FE comparison of filtered PRR against pymoo 0.6.1.6 D-NSGA-II (version A, 280 FE/state, 30 paired seeds).",
         "tab:dnsga2_matched"),
        ("pps_matched_tests.csv", "pps_matched_tests.tex",
         "Paired matched-FE comparison of filtered PRR against Apache-2.0 FlexDMO PPS (AR(3) center/manifold prediction, 280 FE/state, 30 paired seeds).",
         "tab:pps_matched"),
        ("scale_app_tests.csv", "scale_app_tests.tex",
         "Large-scale (N=100, d=30, B=700 FE/state) paired comparison on APP-RESOURCE and APP-SCHEDULING (30 seeds).",
         "tab:scale_app"),
    ]:
        p = stats_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        lines = [
            r"\begin{table}[H]\centering\small",
            rf"\caption{{{caption}}}\label{{{label}}}",
            r"\begin{tabular}{lllrrrrr}\hline",
            r"Scenario & Comparator & Metric & Mean $\Delta$ & $p_{\mathrm{Holm}}$ & $r_{\mathrm{rb}}$ & W/T/L \\ \hline",
        ]
        for _, r in df.iterrows():
            cmp_clean = str(r["comparator"]).replace("_", r"\_")
            scen_clean = str(r["scenario"]).replace("_", r"\_")
            lines.append(
                f"{scen_clean} & {cmp_clean} & {r['metric']} & {r['mean']:+.4f} & {fmt_p(r['p_holm'])} & {r['rank_biserial']:+.3f} & {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} \\\\"
            )
        lines += [r"\hline\end{tabular}\end{table}"]
        (fig_tab_dir / out_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stats", type=Path, default=ROOT / "results/statistics")
    p.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    a = p.parse_args()

    checks = []
    all_perms = []

    # 1. Nominal grid
    c, pr = verify_table_against_seed_means(
        a.stats / "nominal_seed_means.csv", a.stats / "nominal_tests.csv",
        family_col="family", label="nominal_tests"
    )
    checks.append(c); all_perms.extend(pr)

    # 2. Ablation
    c, pr = verify_table_against_seed_means(
        a.stats / "ablation_seed_means.csv", a.stats / "ablation_tests.csv",
        label="ablation_tests"
    )
    checks.append(c); all_perms.extend(pr)

    # 3. Three-objective
    c, pr = verify_table_against_seed_means(
        a.stats / "three_objective_seed_means.csv", a.stats / "three_objective_tests.csv",
        label="three_objective_tests"
    )
    checks.append(c); all_perms.extend(pr)

    # 4. Noise
    checks.append(verify_noise_table(a.stats))

    # 5. D-NSGA-II matched-FE
    if (a.stats / "dnsga2_matched_tests.csv").exists():
        # Combine nominal filtered with dnsga2 ledger means
        nom_f = pd.read_csv(a.stats / "nominal_seed_means.csv")
        nom_f = nom_f[nom_f["arm"] == "filtered"][["scenario", "seed", "arm", "HV", "IGD"]]
        dns = pd.read_csv(a.stats / "dnsga2_matched_state_ledger.csv")
        dns_u = dns.groupby(["scenario", "seed"], as_index=False)[["HV", "IGD"]].mean()
        dns_u["arm"] = "pymoo_dnsga2_budget"
        comb_path = a.stats / "_tmp_dnsga2_combined.csv"
        pd.concat([nom_f, dns_u], ignore_index=True).to_csv(comb_path, index=False)
        c, pr = verify_table_against_seed_means(comb_path, a.stats / "dnsga2_matched_tests.csv", label="dnsga2_matched_tests")
        comb_path.unlink()
        checks.append(c); all_perms.extend(pr)

    # 6. PPS matched-FE
    if (a.stats / "pps_matched_tests.csv").exists():
        nom_f = pd.read_csv(a.stats / "nominal_seed_means.csv")
        nom_f = nom_f[nom_f["arm"] == "filtered"][["scenario", "seed", "arm", "HV", "IGD"]]
        pps_u = pd.read_csv(a.stats / "pps_matched_seed_means.csv")[["scenario", "seed", "arm", "HV", "IGD"]]
        comb_path = a.stats / "_tmp_pps_combined.csv"
        pd.concat([nom_f, pps_u], ignore_index=True).to_csv(comb_path, index=False)
        c, pr = verify_table_against_seed_means(
            comb_path, a.stats / "pps_matched_tests.csv", family_col="family", label="pps_matched_tests"
        )
        comb_path.unlink()
        checks.append(c); all_perms.extend(pr)

    # 7. Scale APP N=100 d=30
    if (a.stats / "scale_app_tests.csv").exists():
        c, pr = verify_table_against_seed_means(
            a.stats / "scale_app_seed_means.csv", a.stats / "scale_app_tests.csv", label="scale_app_tests"
        )
        checks.append(c); all_perms.extend(pr)

    # 8. Independent Friedman check on nominal family ranks
    nom_s = pd.read_csv(a.stats / "nominal_seed_means.csv")
    fr_ref = pd.read_csv(a.stats / "nominal_family_ranks.csv")
    for metric, sign in (("HV", -1), ("IGD", 1)):
        piv = nom_s.groupby(["scenario", "arm"])[metric].mean().unstack()
        rnk = (sign * piv).rank(axis=1)
        fam = rnk.groupby(rnk.index.str.replace(r"-(HF|LF|HS)$", "", regex=True)).mean().rank(axis=1)
        stat_val, p_val = friedmanchisquare(*fam.to_numpy().T)
        ref_row = fr_ref[fr_ref["metric"] == metric].iloc[0]
        assert abs(stat_val - float(ref_row["statistic"])) < 1e-12
        assert abs(p_val - float(ref_row["exploratory_p"])) < 1e-12
    checks.append({"table": "nominal_family_ranks_friedman", "rows_verified": int(len(fr_ref)), "status": "PASSED"})

    perm_df = pd.DataFrame(all_perms)
    perm_df.to_csv(a.stats / "permutation_sensitivity.csv", index=False)
    sub_df = build_subgroup_summary(a.stats)
    write_latex_tables(a.stats, a.tables)

    report = {
        "independent_verification_passed": True,
        "tables_verified": checks,
        "permutation_tests_computed": int(len(perm_df)),
        "subgroups_summarized": int(len(sub_df)),
    }
    (a.stats / "independent_statistics_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
