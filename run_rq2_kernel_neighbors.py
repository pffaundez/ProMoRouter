"""Evaluate frozen KRR and kNN routers under the RQ2 6-to-9 protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from audit_graphrouter_joint_fixed import paired
from router import graphrouter_joint as joint
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from router.support_curve import curve_scores, summarize_curve, support_orders
from run_rq1_closed_pool import LAMBDAS, rewards, validation_reward
from run_rq1_joint_baselines import normalized_queries
from run_rq2_lite_calibrated import DATASET
from run_unseen_6x3 import FOLDS, SEED, SUPPORT_SIZE
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table, select_support, vector


def kernel(x, y, bandwidth):
    return (-torch.cdist(x, y).square() / (2 * bandwidth ** 2)).exp()


def kernel_weights(x, targets, bandwidth, ridge):
    matrix = kernel(x, x, bandwidth)
    matrix.diagonal().fill_(1 + ridge)
    shape = targets.shape
    weights = torch.cholesky_solve(targets.flatten(1), torch.linalg.cholesky(matrix))
    return weights.reshape(shape)


def apply_kernel(similarity, weights):
    return (similarity @ weights.flatten(1)).reshape(len(similarity), *weights.shape[1:])


def nearest(x, references):
    return (x @ references.T).argsort(dim=1, descending=True, stable=True)


@torch.inference_mode()
def run(args):
    raw = (args.data_root / DATASET).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require_complete_action_space(rows, PROMPTS, MODELS)
    qids = {row["qid"] for row in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    train, val, test_ids = load_or_create_splits(qids, args.split_manifest, SEED)
    support_ids = select_support(train, SUPPORT_SIZE, SEED)
    fit, validation, test, support = (
        [row for row in rows if row["qid"] in ids]
        for ids in (train - support_ids, val, test_ids, support_ids)
    )
    if not args.smoke and tuple(map(len, (fit, validation, test, support))) != (549, 119, 121, 8):
        raise ValueError("Unexpected benchmark split sizes")

    held = FOLDS[args.fold]
    seen = tuple(model for model in MODELS if model not in held)
    seen_indices = [MODELS.index(model) for model in seen]
    held_indices = [MODELS.index(model) for model in held]
    lo, hi = joint.cost_reference(fit, seen)
    lam = args.lambda_cost
    embedding_dir = args.data_root / "router"
    queries = load_table(embedding_dir / "query_embeddings.pt")
    models = load_table(embedding_dir / "model_embeddings.pt")
    fit_x, val_x, test_x, support_x = [
        normalized_queries(group, queries, torch.device("cpu")).double()
        for group in (fit, validation, test, support)
    ]
    model_x = torch.stack([vector(models, model, MODELS) for model in MODELS]).double()
    if not model_x.isfinite().all() or (model_x.norm(dim=1) == 0).any():
        raise ValueError("Model descriptions require finite nonzero embeddings")
    model_x = torch.nn.functional.normalize(model_x, dim=1)
    transfer = ((model_x[held_indices] @ model_x[seen_indices].T) / 0.2).softmax(dim=1)

    fit_y, val_y = [joint.action_data(group, PROMPTS, seen, lo, hi - lo).double()
                    for group in (fit, validation)]
    fit_targets = fit_y[..., :2]
    base = {}
    settings = {}
    positive = torch.pdist(fit_x)
    positive = positive[positive > 0]
    scale = float(positive.median()) if positive.numel() else 1.0
    target_mean = fit_targets.mean(0)
    best = None
    for factor in (0.25, 0.5, 1.0, 2.0):
        bandwidth = scale * factor
        for ridge in (0.001, 0.01, 0.1, 1.0):
            weights = kernel_weights(fit_x, fit_targets - target_mean, bandwidth, ridge)
            scores = rewards(apply_kernel(kernel(val_x, fit_x, bandwidth), weights) + target_mean, lam)
            value = validation_reward(scores, val_y, lam)
            if best is None or value > best[0]:
                best = (value, bandwidth, ridge, weights)
    value, bandwidth, ridge, weights = best
    base["krr"] = tuple(rewards(apply_kernel(kernel(x, fit_x, bandwidth), weights) + target_mean, lam)
                        for x in (test_x, support_x))
    settings["krr"] = dict(bandwidth=bandwidth, ridge=ridge, validation_R=value,
                           residual_ridge=0.1)

    train_reward = rewards(fit_targets, lam)
    val_ids = nearest(val_x, fit_x)
    neighbors = sorted({min(k, len(fit)) for k in (1, 4, 8, 16, 32, 64)})
    validation_by_k = {
        k: validation_reward(train_reward[val_ids[:, :k]].mean(1), val_y, lam)
        for k in neighbors
    }
    best_k = max(neighbors, key=validation_by_k.__getitem__)
    base["knn"] = tuple(train_reward[nearest(x, fit_x)[:, :best_k]].mean(1)
                        for x in (test_x, support_x))
    settings["knn"] = dict(neighbors=best_k, validation_by_k=validation_by_k,
                           residual_max_neighbors=3)

    support_reward = rewards(joint.action_data(support, PROMPTS, held, lo, hi - lo).double(), lam)
    truth = joint.action_data(test, PROMPTS, MODELS, lo, hi - lo)
    orders = support_orders(support_ids) if args.support_curve else None
    methods, curves = {}, {}
    for name in ("krr", "krr_constant", "knn"):
        known_test, known_support = base["krr" if name == "krr_constant" else name]
        prior_test = known_test @ transfer.T
        residual = support_reward - known_support @ transfer.T
        zero = known_test.new_empty(len(test), len(PROMPTS), len(MODELS))
        zero[..., seen_indices] = known_test
        zero[..., held_indices] = prior_test

        def score_subset(ids):
            indices = [i for i, row in enumerate(support) if row["qid"] in ids]
            x, errors = support_x[indices], residual[indices]
            if name == "krr":
                # Shrink toward the transferred prior away from support.
                correction = apply_kernel(kernel(test_x, x, bandwidth),
                                          kernel_weights(x, errors, bandwidth, 0.1))
            elif name == "krr_constant":
                correction = errors.mean(0)
            else:
                local = nearest(test_x, x)[:, :min(3, len(x))]
                correction = errors[local].mean(1)
            scores = zero.clone()
            scores[..., held_indices] += correction
            return scores

        eight = score_subset(support_ids)
        if not torch.equal(zero[..., seen_indices], eight[..., seen_indices]):
            raise RuntimeError("Support changed seen scores")
        zero_metrics, eight_metrics = [summarize(test, x, truth, MODELS, lam) for x in (zero, eight)]
        for metrics in (zero_metrics, eight_metrics):
            metrics["held_out_counts"] = {m: metrics["model_counts"].get(m, 0) for m in held}
        known_metrics = summarize(test, known_test, truth[..., seen_indices, :], seen, lam)
        methods[name] = dict(
            weights_updated=False, support_actions=len(support) * len(PROMPTS) * len(held),
            zero_support=dict(metrics=zero_metrics, candidate_scores=zero.tolist()),
            eight_support=dict(metrics=eight_metrics, candidate_scores=eight.tolist()),
            known_pool=known_metrics,
            support_gain=paired(eight_metrics, zero_metrics, SEED),
            availability_gain_zero=paired(zero_metrics, known_metrics, SEED),
            availability_gain_eight=paired(eight_metrics, known_metrics, SEED),
        )
        if orders is not None:
            curves[name] = summarize_curve(curve_scores(orders, zero, eight, score_subset),
                                           truth, MODELS, held, lam)

    return dict(
        protocol="rq2_kernel_neighbors_v1", fold=args.fold, seed=SEED, lambda_cost=lam,
        smoke=args.smoke, device="cpu", dataset_sha256=hashlib.sha256(raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(train - support_ids), validation_qids=sorted(val),
        support_qids=sorted(support_ids), test_qids=[row["qid"] for row in test],
        held_out_models=held, seen_models=seen, model_order=MODELS, prompt_order=PROMPTS,
        cost_reference=dict(min=lo, max=hi, clipped=False), settings=settings,
        transfer_temperature=0.2, transfer_weights=transfer.tolist(),
        support_orders=orders, support_curves=curves, methods=methods,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--lambda-cost", choices=LAMBDAS, type=float, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-curve", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("An existing split manifest and a new output path are required")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
