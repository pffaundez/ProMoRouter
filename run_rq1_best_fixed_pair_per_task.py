"""Evaluate a validation-selected fixed prompt--model pair per task in RQ1."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from router import graphrouter_joint as joint
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LAMBDAS, LOG_DIR, cost_bounds, rewards
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS


def run(args):
    source = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    require_complete_action_space(rows, PROMPTS, MODELS)
    qids = {r["qid"] for r in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    tr, va, te = load_or_create_splits(qids, args.split_manifest, args.seed)
    fit, val, test = ([r for r in rows if r["qid"] in part] for part in (tr, va, te))
    lo, hi = cost_bounds(fit)
    provenance = dict(
        seed=args.seed, dataset_sha256=hashlib.sha256(source).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(tr), validation_qids=sorted(va), test_qids=[r["qid"] for r in test],
        model_order=list(MODELS), prompt_order=list(PROMPTS),
        cost_reference=dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
    )
    reference_raw = args.reference.read_bytes()
    reference = json.loads(reference_raw)
    if reference.get("protocol") != "rq1_closed_pool_v2" or reference.get("smoke") is not False:
        raise ValueError("Expected the original full RQ1 reference")
    for key, value in provenance.items():
        if reference.get(key) != value:
            raise ValueError(f"Original RQ1 reference differs on {key}")

    val_values = joint.action_data(val, PROMPTS, MODELS, lo, hi - lo)
    val_indices = {}
    for index, row in enumerate(val):
        val_indices.setdefault(row["task"], []).append(index)
    missing = {row["task"] for row in test} - val_indices.keys()
    if missing:
        raise ValueError(f"No validation queries for test tasks: {sorted(missing)}")

    # Lock every task's policy using only validation outcomes.
    policies = {}
    for lam in LAMBDAS:
        validation_rewards = rewards(val_values, lam)
        policies[lam] = {}
        for task, indices in sorted(val_indices.items()):
            means = validation_rewards[indices].mean(0).flatten()
            action = int(means.argmax())
            prompt_index, model_index = divmod(action, len(MODELS))
            policies[lam][task] = dict(
                prompt=PROMPTS[prompt_index], model=MODELS[model_index],
                validation_queries=len(indices), validation_R=float(means[action]),
            )

    truth = joint.action_data(test, PROMPTS, MODELS, lo, hi - lo)
    regimes = {}
    for lam, policy in policies.items():
        scores = torch.zeros(truth.shape[:-1])
        for index, row in enumerate(test):
            choice = policy[row["task"]]
            scores[index, PROMPTS.index(choice["prompt"]), MODELS.index(choice["model"])] = 1
        metrics = summarize(test, scores, truth, MODELS, lam)
        original = reference["regimes"][str(lam)]["methods"]
        lite = original["flat_mlp"]
        fixed = original["fixed_pair"]
        for saved in (lite, fixed):
            if [r["qid"] for r in saved["selections"]] != provenance["test_qids"]:
                raise ValueError("Reference selections differ from the test query order")
        regimes[str(lam)] = dict(
            policy_by_task=policy, metrics=metrics,
            joint_minus_task_fixed={k: lite[k] - metrics[k] for k in ("P", "C", "R")},
            task_fixed_minus_global_fixed={k: metrics[k] - fixed[k] for k in ("P", "C", "R")},
        )

    return dict(**provenance, protocol="rq1_best_fixed_pair_per_task_v1", smoke=False,
                reference_sha256=hashlib.sha256(reference_raw).hexdigest(),
                regimes=regimes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split-manifest", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("Provide an existing split manifest and a new output file")
    result = run(args)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    for lam, regime in result["regimes"].items():
        print(f"lambda={lam} R={regime['metrics']['R']:.6f} "
              f"Joint minus task fixed={regime['joint_minus_task_fixed']['R']:+.6f}")
    print(args.output)


if __name__ == "__main__":
    main()
