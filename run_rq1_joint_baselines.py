"""Compare existing joint baselines against a frozen RQ1 Lite result."""

import argparse
import hashlib
import json
import random

from pathlib import Path

import torch

import train_router_edgegnn_qnorm as edge_gnn
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, LAMBDAS, cost_bounds
from train_router_support_graph import MODELS, PROMPTS, load_table, vector


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        methods = {
            "lite": lite_metrics,
            "joint_gnn": joint_metrics,
            "edge_gnn": {key: result[key] for key in ("P", "C", "R")},
            "random_joint": dict(P=random_p, C=random_c, R=random_p - lam * random_c),
        }
        regimes[str(lam)] = {
            "methods": methods,
            "lite_minus_baseline": {name: lite_metrics["R"] - result["R"]
                                    for name, result in methods.items() if name != "lite"},
        }
    return {**provenance, "protocol": "rq1_joint_baselines_v1",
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
