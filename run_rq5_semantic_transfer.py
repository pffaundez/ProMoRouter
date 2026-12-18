"""Evaluate zero-shot Lite transfer into a disjoint three-model pool."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from audit_graphrouter_joint_fixed import paired
from router import graphrouter_joint as joint
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq2_lite_calibrated import DATASET, fit_lite
from run_unseen_6x3 import FOLDS, SEED, SUPPORT_SIZE, mlp_features, mlp_score, utility
from train_graphrouter_joint_episodic import state_hash
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table, select_support


def read_weights(path, seen, held):
    raw = path.read_bytes()
    header, *rows = csv.reader(raw.decode().splitlines())
    if header != ["source_model", *held] or [row[0] for row in rows] != list(seen):
        raise ValueError(f"{path}: model order does not match the fold")
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path}: unexpected matrix width")
    weights = [[float(value) for value in row[1:]] for row in rows]
    if any(not math.isfinite(value) or value < 0 for row in weights for value in row):
        raise ValueError(f"{path}: weights must be finite and nonnegative")
    if any(not math.isclose(sum(col), 1.0, abs_tol=1e-8) for col in zip(*weights)):
        raise ValueError(f"{path}: columns must sum to one")
    return weights, hashlib.sha256(raw).hexdigest()


def run(args):
    held = FOLDS[args.fold]
    seen = tuple(model for model in MODELS if model not in held)
    if len(seen) != 6 or len(held) != 3 or len(set(held)) != 3:
        raise ValueError("Expected a disjoint six-to-three fold")
    names = ("original", "anonymous", "uniform", "family")
    matrices = {
        name: read_weights(args.weights_dir / f"fold_{args.fold}_{name}_weights.csv", seen, held)
        for name in names
    }
    raw = (args.data_root / DATASET).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    qids = {row["qid"] for row in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    require_complete_action_space(rows, PROMPTS, MODELS)
    train, val, test_ids = load_or_create_splits(qids, args.split_manifest, SEED)
    excluded = select_support(train, SUPPORT_SIZE, SEED)
    fit, validation, test = (
        [row for row in rows if row["qid"] in ids]
        for ids in (train - excluded, val, test_ids)
    )
    if not args.smoke and tuple(map(len, (fit, validation, test))) != (549, 119, 121):
        raise ValueError("Unexpected split sizes")
    lo, hi = joint.cost_reference(fit, seen)
    tables = tuple(load_table(args.data_root / "router" / f"{name}_embeddings.pt")
                   for name in ("query", "task", "prompt", "model"))
    device = torch.device(args.device)
    lam = 0.5
    print(f"Fold {args.fold}: fitting Lite on {len(seen)} source models", flush=True)
    net, epoch = fit_lite(fit, validation, seen, tables, lo, hi - lo,
                          1 if args.smoke else 80, device, lam)
    checkpoint = state_hash(net.state_dict())
    with torch.inference_mode():
        direct = mlp_score(net, mlp_features(test, held, tables, device))
        source = mlp_score(net, mlp_features(test, seen, tables, device))
        scores = {"lite_direct": direct}
        for name, (weights, _) in matrices.items():
            scores[f"transfer_{name}"] = source @ source.new_tensor(weights)
    if state_hash(net.state_dict()) != checkpoint:
        raise RuntimeError("Frozen checkpoint changed")
    if any(value.shape != (len(test), len(PROMPTS), len(held))
           or not value.isfinite().all() for value in scores.values()):
        raise ValueError("Invalid destination scores")

    truth = joint.action_data(test, PROMPTS, held, lo, hi - lo)
    oracle = summarize(test, utility(truth, lam), truth, held, lam)
    metrics = {name: summarize(test, value, truth, held, lam) for name, value in scores.items()}
    for name, result in metrics.items():
        result["regret_R"] = oracle["R"] - result["R"]
        result["delta_R_vs_direct"] = paired(result, metrics["lite_direct"], SEED)
        result["delta_R_vs_uniform"] = paired(result, metrics["transfer_uniform"], SEED)
        print(f"{name}: R={result['R']:.6f}", flush=True)

    return dict(protocol="rq5_lite_semantic_transfer_v1", fold=args.fold, seed=SEED,
                lambda_cost=lam, smoke=args.smoke, support_actions=0,
                seen_models=seen, model_order=held, prompt_order=PROMPTS,
                test_qids=[row["qid"] for row in test],
                dataset_sha256=hashlib.sha256(raw).hexdigest(),
                split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
                weights_sha256={name: digest for name, (_, digest) in matrices.items()},
                cost_reference=dict(min=lo, max=hi, clipped=False),
                checkpoint_sha256=checkpoint, best_epoch=epoch,
                methods=metrics, oracle=oracle,
                candidate_scores={name: value.tolist() for name, value in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("Provide an existing split manifest and a new output path")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    result = run(args)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
