"""Evaluate frozen Cross-Attention with support calibration in RQ2."""
import argparse
from copy import deepcopy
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
from router.support_curve import curve_scores, summarize_curve, support_orders
from run_rq1_closed_pool import LAMBDAS, MIN_DELTA, PATIENCE, rewards, validation_reward
from run_rq1_joint_baselines import CrossAttentionRouter, normalized_queries
from run_rq2_lite_calibrated import DATASET
from run_unseen_6x3 import FOLDS, SEED, SUPPORT_SIZE, mlp_epoch, mlp_features, mlp_score
from train_graphrouter_joint_episodic import state_hash
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table, select_support, vector

STRENGTHS = (0.0, 0.25, 0.5, 1.0)
MARGINS = (0.10, 0.05, 0.02, 0.0)
CALIBRATORS = ("local", "constant")


def fit_router(x, y, val_x, val_y, dims, lam, device, epochs):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = CrossAttentionRouter(dims).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.0001)
    target = rewards(y, lam).to(device)
    best, stale = -math.inf, 0
    for epoch in range(1, epochs + 1):
        mlp_epoch(net, optimizer, x, target, rng)
        value = validation_reward(mlp_score(net, val_x), val_y, lam)
        if value > best + MIN_DELTA:
            best, best_epoch, stale = value, epoch, 0
            weights = deepcopy(net.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch={epoch} validation_R={value:.5f} best={best:.5f}", flush=True)
        if stale >= PATIENCE:
            break
    if not math.isfinite(best):
        raise ValueError("No finite validation reward")
    net.load_state_dict(weights)
    return net.eval().requires_grad_(False), best_epoch


def corrections(similarity, errors):
    local_weights = (similarity / 0.2).softmax(dim=1)
    return {
        "local": torch.einsum("qs,spm->qpm", local_weights, errors),
        "constant": errors.mean(dim=0),
    }


def calibrated(scores, held_indices, correction, strength, margin):
    adjusted = scores.clone()
    known_indices = [i for i in range(scores.shape[-1]) if i not in held_indices]
    incumbent = scores[..., known_indices].flatten(1).amax(dim=1)
    challengers = scores[..., held_indices] + strength * correction - margin
    # Ties retain the incumbent, including a zero margin.
    eligible = challengers.flatten(1).amax(dim=1) > incumbent
    adjusted[..., held_indices] = torch.where(
        eligible[:, None, None], challengers,
        torch.nextafter(incumbent, torch.full_like(incumbent, -torch.inf))[:, None, None],
    )
    return adjusted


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
    lo, hi = joint.cost_reference(fit, seen)
    lam, device = args.lambda_cost, torch.device(args.device)
    root = args.data_root / "router"
    tables = (load_table(root / "query_embeddings.pt"), None,
              load_table(root / "prompt_embeddings.pt"), load_table(root / "model_embeddings.pt"))
    dims = (vector(tables[0], fit[0]["qid"], ()).numel(),
            vector(tables[2], PROMPTS[0], PROMPTS).numel(),
            vector(tables[3], MODELS[0], MODELS).numel())

    def features(group, pool):
        return mlp_features(group, pool, tables, device)

    def outcomes(group, pool, bounds):
        a, b = bounds
        return joint.action_data(group, PROMPTS, pool, a, b - a)

    def train_on(pool, bounds):
        return fit_router(features(fit, pool), outcomes(fit, pool, bounds),
                          features(validation, pool), outcomes(validation, pool, bounds),
                          dims, lam, device, 1 if args.smoke else 80)

    support_x, val_x, test_x = [
        normalized_queries(group, tables[0], torch.device("cpu"))
        for group in (support, validation, test)
    ]
    grid = {(strength, margin): {name: 0.0 for name in CALIBRATORS}
            for strength in STRENGTHS for margin in MARGINS}
    pseudo_splits = []
    for start in range(0, len(seen), 2):
        pseudo_held = seen[start:start + 2]
        pseudo_seen = tuple(model for model in seen if model not in pseudo_held)
        pseudo_idx = [seen.index(model) for model in pseudo_held]
        bounds = joint.cost_reference(fit, pseudo_seen)
        print(f"Pseudo-held-out models: {', '.join(pseudo_held)}", flush=True)
        net, epoch = train_on(pseudo_seen, bounds)
        scores = mlp_score(net, features(validation, seen))
        errors = rewards(outcomes(support, pseudo_held, bounds), lam) - mlp_score(
            net, features(support, pseudo_held),
        )
        truth = outcomes(validation, seen, bounds)
        for name, correction in corrections(val_x @ support_x.T, errors).items():
            for (strength, margin), totals in grid.items():
                adjusted = calibrated(scores, pseudo_idx, correction, strength, margin)
                totals[name] += validation_reward(adjusted, truth, lam) / 3
        pseudo_splits.append(dict(held_out_models=pseudo_held, best_epoch=epoch))

    settings = {name: max(grid, key=lambda pair: grid[pair][name]) for name in CALIBRATORS}
    print(f"Final fold {args.fold}, λ={lam:g}: {settings}", flush=True)
    net, epoch = train_on(seen, (lo, hi))
    checkpoint = state_hash(net.state_dict())
    scores = mlp_score(net, features(test, MODELS))
    seen_idx = [MODELS.index(model) for model in seen]
    held_idx = [MODELS.index(model) for model in held]
    residuals = rewards(outcomes(support, held, (lo, hi)), lam) - mlp_score(
        net, features(support, held),
    )
    orders = support_orders(support_ids) if args.support_curve else None
    predictions = {}
    for name, (strength, margin) in settings.items():
        def score_subset(ids):
            indices = [i for i, row in enumerate(support) if row["qid"] in ids]
            correction = corrections(test_x @ support_x[indices].T, residuals[indices])[name]
            return calibrated(scores, held_idx, correction, strength, margin)

        zero = calibrated(scores, held_idx, 0.0, 0.0, margin)
        eight = score_subset(support_ids)
        curve = curve_scores(orders, zero, eight, score_subset) if orders else None
        predictions[name] = zero, eight, curve

    if state_hash(net.state_dict()) != checkpoint:
        raise RuntimeError("Frozen base changed")
    truth = outcomes(test, MODELS, (lo, hi))
    known = summarize(test, scores[..., seen_idx], truth[..., seen_idx, :], seen, lam)
    methods, curves = {}, {}
    for name, (zero, eight, curve) in predictions.items():
        for values in (zero, eight):
            if not torch.isfinite(values).all() or not torch.equal(values[..., seen_idx], scores[..., seen_idx]):
                raise RuntimeError("Calibration changed known scores or produced nonfinite scores")
        metrics_zero, metrics_eight = [summarize(test, x, truth, MODELS, lam) for x in (zero, eight)]
        for metrics in (metrics_zero, metrics_eight):
            metrics["held_out_counts"] = {m: metrics["model_counts"].get(m, 0) for m in held}
        strength, margin = settings[name]
        method = f"cross_attention_{name}"
        methods[method] = dict(
            strength=strength, margin=margin, weights_updated=False,
            support_actions=len(support) * len(PROMPTS) * len(held),
            zero_support=dict(metrics=metrics_zero, candidate_scores=zero.tolist()),
            eight_support=dict(metrics=metrics_eight, candidate_scores=eight.tolist()),
            known_pool=known, support_gain=paired(metrics_eight, metrics_zero, SEED),
            availability_gain_zero=paired(metrics_zero, known, SEED),
            availability_gain_eight=paired(metrics_eight, known, SEED),
        )
        if curve is not None:
            curves[method] = summarize_curve(curve, truth, MODELS, held, lam)

    return dict(
        protocol="rq2_cross_attention_v1", fold=args.fold, seed=SEED, lambda_cost=lam,
        smoke=args.smoke, device=str(device), torch_version=torch.__version__,
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(train - support_ids), validation_qids=sorted(val),
        support_qids=sorted(support_ids), test_qids=[row["qid"] for row in test],
        held_out_models=held, seen_models=seen, model_order=MODELS, prompt_order=PROMPTS,
        cost_reference=dict(min=lo, max=hi, clipped=False), best_epoch=epoch,
        checkpoint_sha256=checkpoint, pseudo_holdouts=pseudo_splits,
        validation_grid=[dict(strength=s, margin=m, reward_by_method=values)
                         for (s, m), values in grid.items()],
        support_orders=orders, support_curves=curves, methods=methods,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--lambda-cost", choices=LAMBDAS, type=float, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--support-curve", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("An existing split manifest and a new output path are required")
    if args.device == "cuda:0" and not torch.cuda.is_available():
        parser.error("A visible CUDA device is required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
