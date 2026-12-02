"""Validate paired RQ3 outputs and plot means and ranges over support subsets."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = (0, 2, 4, 6, 8)
METHODS = {
    "joint_gnn": "ProMoRouter Joint GNN",
    "graphrouter_direct": "GraphRouter Direct",
    "lite_calibrated": "ProMoRouter Lite (calibrated)",
}
METRICS = {
    "R": "Reward",
    "changed_fraction": "Decisions changed from k = 0",
    "top_pair_share": "Most selected pair share",
}
MATCH = ("dataset_sha256", "split_manifest_sha256", "seed", "lambda_cost", "fold",
         "test_qids", "support_qids", "held_out_models", "seen_models", "cost_reference",
         "support_orders")


def records(root):
    by_fold = {}
    objective = None
    for fold in ("A", "B", "C"):
        graph, lite = [
            json.loads((root / kind / f"fold_{fold}" / "results.json").read_text())
            for kind in ("gnn", "lite")
        ]
        if objective is None:
            objective = graph["lambda_cost"]
        elif objective != graph["lambda_cost"]:
            raise ValueError("All folds in a figure must use the same lambda")
        if graph["fold"] != fold or any(graph[key] != lite[key] for key in MATCH):
            raise ValueError(f"Run provenance mismatch for fold {fold}")
        if graph["smoke"] != lite["smoke"]:
            raise ValueError(f"Mixed smoke and benchmark inputs for fold {fold}")
        curves = {**graph["support_curves"], **lite["support_curves"]}
        if set(curves) != set(METHODS):
            raise ValueError(f"Missing method in fold {fold}")
        for name, curve in curves.items():
            for k in BUDGETS:
                expected = [sorted(seq[:k]) for seq in graph["support_orders"]]
                if k in (0, 8):
                    expected = expected[:1]
                if [x["support_qids"] for x in curve[str(k)]] != expected:
                    raise ValueError(f"Unmatched subsets for {fold}/{name}/k={k}")
            for k, term in [(0, "zero_support"), (8, "eight_support")]:
                if name == "lite_calibrated":
                    endpoint = lite[term]["metrics"]["R"]
                elif k == 0:
                    endpoint = graph["support_contrasts"][name]["zero_support"]["metrics"]["R"]
                else:
                    endpoint = graph["methods"][name]["metrics"]["R"]
                if abs(curve[str(k)][0]["R"] - endpoint) > 1e-9:
                    raise ValueError(f"Endpoint mismatch for {fold}/{name}/k={k}")
        by_fold[fold] = curves
    return by_fold, objective


def plot(folds, output, objective):
    fig, panels = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for col, (fold, curves) in enumerate(folds.items()):
        panels[0, col].set_title(f"Fold {fold}")
        for row, (metric, label) in enumerate(METRICS.items()):
            ax = panels[row, col]
            for method, display in METHODS.items():
                samples = [[point[metric] for point in curves[method][str(k)]]
                           for k in BUDGETS]
                line, = ax.plot(BUDGETS, list(map(mean, samples)), marker="o", label=display)
                ax.fill_between(BUDGETS, list(map(min, samples)), list(map(max, samples)),
                                color=line.get_color(), alpha=0.14)
            ax.set_xticks(BUDGETS)
            ax.grid(axis="y", alpha=0.25)
            if metric != "R":
                ax.set_ylim(-0.04, 1.04)
            if col == 0:
                ax.set_ylabel(label)
            if row == 2:
                ax.set_xlabel("Support queries (k)")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Support-budget ablation ($\\lambda = {objective:g}$)")
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"rq3-support-curves.{extension}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folds, objective = records(args.input)
    plot(folds, args.output, objective)
