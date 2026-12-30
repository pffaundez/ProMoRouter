"""Consolidate the five-seed leave-one-task-out sweep for RQ2."""
import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

from run_rq1_leave_one_task_out import LAMBDAS, TASKS

SEEDS = range(1, 6)
METHODS = ("lite_joint", "lite_best_fixed")


def summarize(items):
    return {key: dict(mean=mean(row[key] for row in items),
                      sample_sd=stdev(row[key] for row in items))
            for key in ("P", "C", "R", "joint_minus_fixed_R")}


def consolidate(root):
    results = {}
    test_ids_by_task = {}
    provenance_by_seed_task = {}
    dataset = None
    for lam, seed, task in itertools.product(LAMBDAS, SEEDS, TASKS):
        path = root / f"lambda_{lam}" / f"seed{seed}" / task / "results.json"
        data = json.loads(path.read_bytes())
        if (data["protocol"] != "rq1_leave_one_task_out_v1" or data["smoke"]
                or (data["lambda_cost"], data["seed"], data["held_out_task"]) != (lam, seed, task)):
            raise ValueError(f"Incorrect fold metadata: {path}")
        fingerprint = (data["dataset_sha256"], data["prompt_order"], data["model_order"])
        if dataset is None:
            dataset = fingerprint
        if fingerprint != dataset:
            raise ValueError(f"Dataset or candidate order changed: {path}")
        ids = data["test_qids"]
        if ids != test_ids_by_task.setdefault(task, ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Test query IDs changed or are duplicated: {path}")
        splits = tuple(data[key] for key in
                       ("train_qids", "validation_qids", "test_qids", "cost_reference"))
        if splits != provenance_by_seed_task.setdefault((seed, task), splits):
            raise ValueError(f"Partition or cost reference changed across weights: {path}")
        if sum(map(len, splits[:3])) != len(set().union(*map(set, splits[:3]))):
            raise ValueError(f"Overlapping partitions or duplicate query IDs: {path}")
        metrics = {}
        for method in METHODS:
            summary = data["methods"][method]
            rows = summary["selections"]
            if ([row["qid"] for row in rows] != ids or any(row["task"] != task for row in rows)
                    or any(not math.isclose(row["R"], row["P"] - lam * row["C"], abs_tol=1e-8)
                           for row in rows)):
                raise ValueError(f"Inconsistent test selections for {method}: {path}")
            if method == "lite_best_fixed" and {row["prompt"] for row in rows} != {data["fixed_prompt"]}:
                raise ValueError(f"Fixed-prompt policy is inconsistent: {path}")
            metrics[method] = {key: mean(row[key] for row in rows) for key in ("P", "C", "R")}
            if any(not math.isclose(value, summary[key], abs_tol=1e-8)
                   for key, value in metrics[method].items()):
                raise ValueError(f"Inconsistent mean for {method}: {path}")
        results[lam, seed, task] = metrics

    output = {}
    for lam in LAMBDAS:
        by_task = {
            task: {method: {
                key: {"mean": mean(results[lam, seed, task][method][key] for seed in SEEDS),
                      "sample_sd": stdev(results[lam, seed, task][method][key] for seed in SEEDS)}
                for key in ("P", "C", "R")} for method in METHODS}
            for task in TASKS
        }
        gains_by_seed = {}
        for task in TASKS:
            gains = {seed: results[lam, seed, task]["lite_joint"]["R"]
                           - results[lam, seed, task]["lite_best_fixed"]["R"] for seed in SEEDS}
            gains_by_seed[task] = gains
            by_task[task]["joint_minus_fixed_R"] = dict(mean=mean(gains.values()),
                                                        sample_sd=stdev(gains.values()),
                                                        positive_seeds=sum(x > 0 for x in gains.values()))
        macro = [{key: mean(results[lam, seed, task]["lite_joint"][key] for task in TASKS)
                  for key in ("P", "C", "R")} for seed in SEEDS]
        macro_gains = [mean(gains_by_seed[task][seed] for task in TASKS) for seed in SEEDS]
        for row, gain in zip(macro, macro_gains):
            row["joint_minus_fixed_R"] = gain
        fixed_macro = [mean(results[lam, seed, task]["lite_best_fixed"]["R"] for task in TASKS)
                       for seed in SEEDS]
        output[str(lam)] = dict(by_task=by_task, macro_joint=summarize(macro),
                                macro_fixed_R=dict(mean=mean(fixed_macro), sample_sd=stdev(fixed_macro)),
                                macro_gain_by_seed=dict(zip(SEEDS, macro_gains)))
    return dict(protocol="rq2_leave_one_task_out_sweep_v1", dataset_sha256=dataset[0], regimes=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = consolidate(args.root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
