"""Step 09: build the new supplementary tables (S12-S18) directly from the result files.

Writes results/supplement_tables.md (for reading) and results/supplement_tables.tex (booktabs rows
for the supplement), so that no number is typed by hand. Tables whose results are missing are skipped.
"""
from __future__ import annotations

import pandas as pd

import config

R = config.RESULTS
md, tex = [], []


def add(title: str, df: pd.DataFrame, fmt: dict | None = None):
    fmt = fmt or {}
    shown = df.copy()
    for col in shown.columns:
        f = fmt.get(col)
        if f is not None:
            shown[col] = shown[col].map(lambda v, f=f: "" if pd.isna(v) else f.format(v))
    header = "| " + " | ".join(map(str, shown.columns)) + " |\n|" + "---|" * len(shown.columns) + "\n"
    rows = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in shown.itertuples(index=False))
    md.append(f"### {title}\n\n" + header + rows + "\n")
    cols = "l" * len(shown.columns)
    body = " \\\\\n".join(" & ".join(str(v) for v in row) for row in shown.itertuples(index=False))
    tex.append(f"% {title}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + " & ".join(shown.columns) +
               " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}\n")


def pct(v):
    return f"{100 * v:.1f}%"


def main():
    if (R / "01_donor_splits.csv").exists():
        d = pd.read_csv(R / "01_donor_splits.csv").query("method == 'hcrc_compress' and alpha in [0.005, 0.025, 0.05, 0.1]")
        t = d.groupby(["arm", "alpha"]).agg(splits=("rep", "size"), risk=("risk_cells", "mean"), sd=("risk_cells", "std"),
                                            donor_mean_risk=("risk_donors", "mean"), nodes=("nodes", "mean"),
                                            leaves=("leaves", "mean")).reset_index()
        t["arm"] = t.arm.map({"cell": "cells shuffled (paper)", "donor": "donor-blocked", "study": "study-blocked",
                              "donor_crc": "donor-blocked, donor-level CRC"})
        add("S12. HCRC-Compress under cell-, donor- and study-level splits", t,
            {"risk": "{:.4f}", "sd": "{:.4f}", "donor_mean_risk": "{:.4f}", "nodes": "{:.2f}", "leaves": "{:.2f}"})

    if (R / "02_dispersion_summary.csv").exists():
        t = pd.read_csv(R / "02_dispersion_summary.csv").query("alpha <= 0.1")
        t = pd.DataFrame({"tree": t.tree, "alpha": t.alpha, "multi-node": t.multi_node.map(pct),
                          "nodes meet only at root (all reports)": t.all_lca_is_root.map(pct),
                          "two+ compartments, report": t.cross_compartment_report.map(pct),
                          "two+ compartments, calibrated set": t.cross_compartment_leafset.map(pct),
                          "types covered, multi-node report": t.multi_leaves.map("{:.1f}".format),
                          "types covered, single LCA term": t.multi_lca_leaves.map("{:.1f}".format),
                          "two+ compartments, multi-node report": t.multi_cross_compartment.map(pct),
                          "two+ compartments, single LCA term": t.multi_lca_cross_compartment.map(pct)})
        add("S13a. Dispersion of HCRC-Compress reports on the paper tree and the HLCA expert tree", t)
        t = pd.read_csv(R / "02_cross_compartment_pairs_alpha0.005.csv")
        t["share"] = t.share.map(pct)
        add("S13b. Compartments spanned by cross-compartment multi-node reports, alpha = 0.005, paper tree", t)
    if (R / "02b_baseline_dispersion_summary.csv").exists():
        t = pd.read_csv(R / "02b_baseline_dispersion_summary.csv")
        t["cross_comp"] = t["cross_comp"].map(pct)
        add("S13c. Covered-leaf within-set dispersion across all four baselines (50 splits)", t,
            {c: "{:.2f}" for c in ["leaves", "paper_mean", "paper_max", "hlca_mean", "hlca_max"]})

    if (R / "03_tree_sensitivity_summary.csv").exists():
        stats = pd.read_csv(R / "03_tree_stats.csv", index_col=0)
        rnd = stats[stats.index.str.startswith("random")].mean()
        stats = stats[~stats.index.str.startswith("random")]
        stats.loc["random (mean of 10)"] = rnd
        add("S14a. Trees compared", stats.reset_index().rename(columns={"index": "tree"}),
            {"n_nodes": "{:.0f}", "root_children": "{:.0f}", "mean_leaf_depth": "{:.2f}"})
        t = pd.read_csv(R / "03_tree_sensitivity_summary.csv").query("alpha in [0.005, 0.025]")
        for col in ["multi_node", "lca_is_root", "cross_compartment"]:
            t[col] = t[col].map(pct)
        add("S14b. Reports on each tree (same calibrated sets)", t,
            {"risk": "{:.4f}", "nodes": "{:.2f}", "leaves": "{:.2f}"})
    if (R / "03b_dag_summary.csv").exists():
        t = pd.read_csv(R / "03b_dag_summary.csv").query("alpha <= 0.1")
        t["same_cover"] = t.same_cover.map(pct)
        add("S14c. Exact compression on the ontology DAG versus the tree (first five re-partitions)",
            t[["alpha", "tree_nodes", "dag_nodes", "tree_leaves", "dag_leaves", "tree_J", "dag_J", "tree_miss", "dag_miss", "same_cover"]],
            {c: "{:.2f}" for c in ["tree_nodes", "dag_nodes", "tree_leaves", "dag_leaves", "tree_J", "dag_J"]} |
            {"tree_miss": "{:.4f}", "dag_miss": "{:.4f}"})

    if (R / "04_empty_profile.csv").exists():
        t = pd.read_csv(R / "04_empty_profile.csv")
        t["empty"] = t["empty"].map({True: "empty", False: "non-empty"})
        for col in ["top1_error", "nucleus", "disease"]:
            t[col] = t[col].map(pct)
        add("S15a. Cells with and without a report (all test appearances)", t,
            {"top_score": "{:.2f}", "log10_counts": "{:.2f}"})
        t = pd.read_csv(R / "04_never_empty_variant.csv")
        add("S15b. Never-empty variant (top-1 leaf instead of a no-call)", t,
            {"risk": "{:.4f}", "nodes": "{:.3f}", "leaves": "{:.3f}", "empty": "{:.4f}"})
    if (R / "05_heldout_summary.csv").exists():
        t = pd.read_csv(R / "05_heldout_summary.csv")
        t = t[t.alpha.isin([0.005, 0.01, 0.05, 0.10])]
        keep = [c for c in ["category", "scenario", "alpha", "seen_no_call", "no_call", "one_type", "several_types",
                            "same_compartment", "genuine_anc", "hlca_genuine_anc", "min_dist_paper", "min_dist_hlca",
                            "covered_types"] if c in t.columns]
        t = t[keep]
        for col in ["seen_no_call", "no_call", "one_type", "several_types", "same_compartment", "genuine_anc", "hlca_genuine_anc"]:
            if col in t:
                t[col] = t[col].map(pct)
        add("S15c. Reports for withheld cell types across six scenarios (20 splits)", t,
            {"covered_types": "{:.2f}", "min_dist_paper": "{:.2f}", "min_dist_hlca": "{:.2f}"})
    if (R / "05_heldout_qa_ood.csv").exists():
        t = pd.read_csv(R / "05_heldout_qa_ood.csv").query("alpha == 0.10")
        keep = ["category", "scenario", "seen_no_call", "unseen_no_call", "enrichment",
                "matched_maxprob_recall", "matched_entropy_recall", "auroc_hcrc_j", "auroc_maxprob", "auroc_entropy"]
        t = t[keep]
        for col in ["seen_no_call", "unseen_no_call", "matched_maxprob_recall", "matched_entropy_recall"]:
            t[col] = t[col].map(pct)
        add("S15d. Question A: abstention and OOD separation at alpha = 0.10", t,
            {"enrichment": "{:.1f}x", "auroc_hcrc_j": "{:.3f}", "auroc_maxprob": "{:.3f}", "auroc_entropy": "{:.3f}"})
    if (R / "05_heldout_methods_summary.csv").exists():
        t = pd.read_csv(R / "05_heldout_methods_summary.csv").query("alpha == 0.01")
        keep = ["scenario", "method", "covered_types", "genuine_anc", "genuine_anc_leaves",
                "min_dist_paper", "min_dist_hlca", "same_compartment"]
        t = t[keep]
        for col in ["genuine_anc", "same_compartment"]:
            t[col] = t[col].map(pct)
        add("S15e. Question B: baseline comparison on withheld cell types at alpha = 0.01", t,
            {"covered_types": "{:.2f}", "genuine_anc_leaves": "{:.1f}", "min_dist_paper": "{:.2f}", "min_dist_hlca": "{:.2f}"})

    if (R / "06_scconform_strict_summary.csv").exists():
        t = pd.read_csv(R / "06_scconform_strict_summary.csv")
        keep = ["alpha", "reps", "mean_risk", "std_risk", "mean_reported_nodes", "mean_covered_leaves",
                "std_covered_leaves", "internal_node_fraction", "root_fraction"]
        add("S16. Official scConform at strict targets (50 splits)", t[keep],
            {"mean_risk": "{:.4f}", "std_risk": "{:.4f}", "mean_reported_nodes": "{:.2f}",
             "mean_covered_leaves": "{:.2f}", "std_covered_leaves": "{:.2f}",
             "internal_node_fraction": "{:.3f}", "root_fraction": "{:.3f}"})
    else:
        runs = [R / f"06_scconform_{t}.csv" for t in ("window_0.01", "check_low", "check_0.005")]
        if any(f.exists() for f in runs):
            add("S16. scConform at strict targets (first split)", pd.concat([pd.read_csv(f) for f in runs if f.exists()]),
                {"risk": "{:.4f}", "nodes": "{:.2f}", "leaves": "{:.2f}"})

    if (R / "07_loss_ablation_summary.csv").exists():
        t = pd.read_csv(R / "07_loss_ablation_summary.csv").drop(columns="compress_le_leaf_all_reps")
        add("S17. Leaf-CRC and HCRC-Compress calibrated for three losses", t,
            {c: "{:.4f}" for c in ["risk_leaf_crc", "risk_compress", "miss_compress"]} |
            {c: "{:.2f}" for c in ["leafset_size", "nodes", "leaves"]})

    if (R / "08_w_pareto_summary.csv").exists():
        t = pd.read_csv(R / "08_w_pareto_summary.csv").query("alpha == 0.005")
        add("S18. HCRC-Compress across w at alpha = 0.005", t, {"nodes": "{:.2f}", "leaves": "{:.2f}", "risk": "{:.4f}"})

    (R / "supplement_tables.md").write_text("\n".join(md))
    (R / "supplement_tables.tex").write_text("\n".join(tex))
    print("\n".join(md))


if __name__ == "__main__":
    main()
