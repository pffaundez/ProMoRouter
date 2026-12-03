"""Compare joint routing baselines against a frozen RQ1 Lite result."""

import argparse
import hashlib
import json
import random

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import train_router_edgegnn_qnorm as edge_gnn
from audit_graphrouter_joint_fixed import paired
from router.graphrouter_joint import action_data
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, LAMBDAS, cost_bounds, validation_reward
from run_unseen_6x3 import mlp_features
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table, vector


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RTRPredictor(nn.Module):
    """RTR prediction head with its own learned model and strategy embeddings."""

    def __init__(self, feature_dim, outputs):
        super().__init__()
        self.prompt_embedding = nn.Embedding(len(PROMPTS), 64)
        self.model_embedding = nn.Embedding(len(MODELS), 64)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + 128, 768),
            nn.ReLU(),
            nn.Linear(768, outputs),
        )

    def forward(self, features, prompt_ids, model_ids):
        return self.network(torch.cat((
            features, self.prompt_embedding(prompt_ids), self.model_embedding(model_ids),
        ), dim=-1))


def rtr_predictions(fit, validation, test, tables, lo, hi, args):
    device = torch.device(args.device)
    edge_gnn.set_seed(args.seed, deterministic=True)
    fit_x, val_x, test_x = [mlp_features(rows, MODELS, tables, device)
                            for rows in (fit, validation, test)]
    fit_y, val_y = [action_data(rows, PROMPTS, MODELS, lo, hi - lo).to(device)
                    for rows in (fit, validation)]
    fit_x = fit_x.flatten(0, 2)
    fit_y = fit_y.flatten(0, 2)
    quality = RTRPredictor(fit_x.shape[-1], 2).to(device)
    cost = RTRPredictor(fit_x.shape[-1], 1).to(device)
    optimizer = torch.optim.Adam(
        [*quality.parameters(), *cost.parameters()], lr=0.001,
    )
    rng = torch.Generator().manual_seed(args.seed)
    action_count = len(PROMPTS) * len(MODELS)

    def predict(features, indices):
        actions = indices % action_count
        prompts = actions // len(MODELS)
        models = actions % len(MODELS)
        logits = quality(features, prompts, models)
        costs = F.softplus(cost(features, prompts, models).squeeze(-1))
        return logits, costs

    @torch.no_grad()
    def score(features):
        flat = features.flatten(0, 2)
        logits, costs = predict(flat, torch.arange(len(flat), device=device))
        return (logits.softmax(-1)[:, 1].reshape(features.shape[:-1]),
                costs.reshape(features.shape[:-1]))

    best = {}
    stale = dict.fromkeys(LAMBDAS, 0)
    for epoch in range(1, (1 if args.smoke else 100) + 1):
        for batch in torch.randperm(len(fit_x), generator=rng).split(32):
            indices = batch.to(device)
            targets = fit_y[indices]
            logits, costs = predict(fit_x[indices], indices)
            soft_labels = torch.stack((1 - targets[:, 0], targets[:, 0]), dim=-1)
            loss = F.cross_entropy(logits, soft_labels) + F.mse_loss(costs, targets[:, 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        predicted_p, predicted_c = score(val_x)
        for lam in LAMBDAS:
            if stale[lam] >= args.patience:
                continue
            reward = validation_reward(predicted_p - lam * predicted_c, val_y, lam)
            if lam not in best or reward > best[lam][0] + 1e-6:
                best[lam] = (reward, epoch, deepcopy(quality.state_dict()), deepcopy(cost.state_dict()))
                stale[lam] = 0
            else:
                stale[lam] += 1
        if all(count >= args.patience for count in stale.values()):
            break

    predictions = {}
    for lam, (reward, epoch, quality_weights, cost_weights) in best.items():
        quality.load_state_dict(quality_weights)
        cost.load_state_dict(cost_weights)
        predicted_p, predicted_c = score(test_x)
        scores = (predicted_p - lam * predicted_c).cpu()
        if not torch.isfinite(scores).all():
            raise ValueError(f"Nonfinite RTR scores for lambda {lam}")
        predictions[lam] = (scores, dict(best_epoch=epoch, validation_R=reward))
    return predictions


def run(args):
    lite = json.loads(args.lite_result.read_text())
    path = args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl"
    rows = edge_gnn.load_router_queries(path)
    require_complete_action_space(rows, PROMPTS, MODELS)
    qids = {row["qid"] for row in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    train, val, test = load_or_create_splits(qids, args.split_manifest, args.seed)
    test_rows = [row for row in rows if row["qid"] in test]
    lo, hi = cost_bounds([row for row in rows if row["qid"] in train])
    provenance = {
        "protocol": "rq1_closed_pool_v2",
        "seed": args.seed,
        "smoke": args.smoke,
        "dataset_sha256": digest(path),
        "split_manifest_sha256": digest(args.split_manifest),
        "train_qids": sorted(train),
        "validation_qids": sorted(val),
        "test_qids": [row["qid"] for row in test_rows],
        "prompt_order": list(PROMPTS),
        "model_order": list(MODELS),
        "cost_reference": dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
    }
    for key, expected in provenance.items():
        if lite.get(key) != expected:
            raise ValueError(f"Lite result differs on {key}")

    tables = [load_table(args.data_root / "router" / f"{name}_embeddings.pt")
              for name in ("query", "task", "prompt", "model")]
    orders = (edge_gnn.TASK_TO_ID, edge_gnn.PROMPT_TO_ID, edge_gnn.MODEL_TO_ID)
    descriptions = [torch.stack([vector(table, key, list(order)) for key in order])
                    for table, order in zip(tables[1:], orders)]
    queries = tables[0]
    if not isinstance(queries, dict) or set(qids) - queries.keys():
        raise ValueError("Missing query embeddings")

    fit_rows, val_rows = ([row for row in rows if row["qid"] in qids]
                          for qids in (train, val))
    predictions = rtr_predictions(fit_rows, val_rows, test_rows, tables, lo, hi, args)
    test_truth = action_data(test_rows, PROMPTS, MODELS, lo, hi - lo)

    for row in rows:
        for action in row["action_edges"]:
            cost = (float(action["cost_proxy_money"]) - lo) / (hi - lo)
            action["cost_norm_query"] = cost
            for key, lam in edge_gnn.LAMBDA_CONFIGS:
                action[key] = float(action["performance"]) - lam * cost

    rng = random.Random(args.seed)
    random_actions = [rng.choice(row["action_edges"]) for row in test_rows]
    random_p = sum(float(action["performance"]) for action in random_actions) / len(test)
    random_c = sum(action["cost_norm_query"] for action in random_actions) / len(test)
    regimes = {}
    for key, lam in edge_gnn.LAMBDA_CONFIGS:
        edge_gnn.set_seed(args.seed, deterministic=True)
        result = edge_gnn.train_one_lambda(
            key, lam, rows, queries, *descriptions, args, torch.device(args.device),
        )
        if result["queries"] != len(test):
            raise ValueError("Edge-GNN evaluated an incomplete test split")
        saved = lite["regimes"][str(lam)]["methods"]
        lite_metrics = {key: saved["flat_mlp"][key] for key in ("P", "C", "R")}
        joint_metrics = {key: saved["joint_gnn"][key] for key in ("P", "C", "R")}
        rtr_scores, rtr_checkpoint = predictions[lam]
        rtr = summarize(test_rows, rtr_scores, test_truth, MODELS, lam)
        methods = {
            "rtr_adapted": {key: rtr[key] for key in ("P", "C", "R")},
            "lite": lite_metrics,
            "joint_gnn": joint_metrics,
            "edge_gnn": {key: result[key] for key in ("P", "C", "R")},
            "random_joint": dict(P=random_p, C=random_c, R=random_p - lam * random_c),
        }
        regimes[str(lam)] = {
            "methods": methods,
            "rtr": {**rtr_checkpoint, "selections": rtr["selections"],
                    "lite_vs_rtr": paired(saved["flat_mlp"], rtr, args.seed)},
            "lite_minus_baseline": {name: lite_metrics["R"] - result["R"]
                                    for name, result in methods.items() if name != "lite"},
        }
    return {**provenance, "protocol": "rq1_joint_baselines_v2",
            "external_baselines": {
                "rtr_adapted": "https://arxiv.org/abs/2505.19435",
                "coral": {"doi": "10.3389/frai.2026.1891737", "status": "not_evaluated",
                          "reason": "Evolved templates and latency require new interaction logs"},
            },
            "lite_result_sha256": digest(args.lite_result), "regimes": regimes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--lite-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(
        train_ratio=0.70, val_ratio=0.15, epochs=80, patience=18,
        query_batch_size=64, lr=0.0005, weight_decay=0.0001, hidden_dim=256,
        num_layers=2, dropout=0.10, grad_clip=5.0, edge_top_k=3,
        edge_threshold_quantile=None, full_prompt_model_lattice=False,
        listwise_alpha=0.10, ce_alpha=0.05, entropy_beta=0.005, temperature=0.10,
    )
    args = parser.parse_args()
    if args.output_dir.exists() or not args.split_manifest.is_file():
        parser.error("an existing split manifest and a new output directory are required")
    if args.smoke:
        args.epochs = 1
    if tuple(lam for _, lam in edge_gnn.LAMBDA_CONFIGS) != LAMBDAS:
        raise ValueError("Edge-GNN and RQ1 lambda grids differ")
    result = run(args)
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
