"""Evaluate new RQ1 routers against frozen Lite results."""

import argparse
import hashlib
import json
import os

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from audit_graphrouter_joint_fixed import paired
from router.graphrouter_joint import action_data
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, LAMBDAS, MIN_DELTA, cost_bounds, rewards, validation_reward
from run_unseen_6x3 import mlp_epoch, mlp_features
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


def rtr_predictions(fit, validation, test, tables, lo, hi, args, *, lambdas=LAMBDAS, return_models=False):
    device = torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    fit_x, val_x = [mlp_features(rows, MODELS, tables, device)
                    for rows in (fit, validation)]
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
    stale = dict.fromkeys(lambdas, 0)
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
        for lam in lambdas:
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

    if return_models:
        if len(lambdas) != 1:
            raise ValueError('Returning RTR models requires exactly one cost regime')
        _, epoch, quality_weights, cost_weights = best[lambdas[0]]
        quality.load_state_dict(quality_weights)
        cost.load_state_dict(cost_weights)
        return quality.eval().requires_grad_(False), cost.eval().requires_grad_(False), epoch

    test_x = mlp_features(test, MODELS, tables, device)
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


class FactorialRouter(nn.Module):
    """Additive query preferences plus a query-conditioned low-rank interaction."""

    def __init__(self, feature_dims, interaction_rank):
        super().__init__()
        self.feature_dims = feature_dims
        self.rank = interaction_rank
        query_dim, prompt_dim, model_dim = feature_dims
        self.query = nn.Sequential(nn.Linear(query_dim, 64), nn.GELU())
        self.prompt_preference = nn.Linear(prompt_dim, 64)
        self.model_preference = nn.Linear(model_dim, 64)
        if self.rank:
            self.query_gate = nn.Linear(64, self.rank)
            self.prompt_factor = nn.Linear(prompt_dim, self.rank)
            self.model_factor = nn.Linear(model_dim, self.rank)

    def forward(self, features):
        query, prompt, model = features.split(self.feature_dims, dim=-1)
        query_state = self.query(query[..., :1, :1, :])
        prompt = prompt[..., :, :1, :]
        model = model[..., :1, :, :]
        scores = ((query_state * self.prompt_preference(prompt)).sum(-1)
                  + (query_state * self.model_preference(model)).sum(-1)) / 8
        if self.rank:
            factors = (self.query_gate(query_state).tanh() * self.prompt_factor(prompt)
                       * self.model_factor(model))
            scores = scores + factors.sum(-1) / self.rank ** 0.5
        return scores


class CrossAttentionRouter(nn.Module):
    """Condition the representation of each prompt–model pair on the query."""

    def __init__(self, feature_dims):
        super().__init__()
        self.feature_dims = feature_dims
        width = 128
        query_dim, prompt_dim, model_dim = feature_dims
        self.query_projection = nn.Linear(query_dim, width)
        self.prompt_projection = nn.Linear(prompt_dim, width)
        self.model_projection = nn.Linear(model_dim, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.scorer = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(width, 1),
        )

    def forward(self, features):
        query, prompt, model = features.split(self.feature_dims, dim=-1)
        shape = features.shape[:-1]
        q = self.query_projection(query).reshape(-1, 1, 128)
        tokens = torch.stack((self.prompt_projection(prompt), self.model_projection(model)), dim=-2)
        tokens = tokens.flatten(0, -3)
        context, _ = self.attention(q, tokens, tokens, need_weights=False)
        return self.scorer(q + context).reshape(shape)


def learned_predictions(fit, validation, test, tables, lo, hi, args, *, lambdas=LAMBDAS, return_model=False):
    device = torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if return_model and (args.experiment != "attention" or len(lambdas) != 1):
        raise ValueError("Returning the Cross-Attention checkpoint requires one cost regime")
    fit_x, val_x = [mlp_features(rows, MODELS, tables, device) for rows in (fit, validation)]
    if not return_model:
        test_x = mlp_features(test, MODELS, tables, device)
    dims = (vector(tables[0], fit[0]["qid"], ()).numel(),
            vector(tables[2], PROMPTS[0], PROMPTS).numel(),
            vector(tables[3], MODELS[0], MODELS).numel())
    fit_y, val_y = [action_data(rows, PROMPTS, MODELS, lo, hi - lo).to(device)
                    for rows in (fit, validation)]
    if args.experiment == "attention":
        variants = [("cross_attention", lambda: CrossAttentionRouter(dims), {"width": 128, "heads": 4})]
    else:
        variants = [
            ("additive", lambda: FactorialRouter(dims, 0), {"interaction_rank": 0}),
            ("factorial", lambda: FactorialRouter(dims, 8), {"interaction_rank": 8}),
        ]
    predictions = {}
    for lam in lambdas:
        train_reward = rewards(fit_y, lam)
        predictions[lam] = {}
        for name, make_model, config in variants:
            torch.manual_seed(args.seed)
            rng = torch.Generator().manual_seed(args.seed)
            net = make_model().to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.0001)
            best_reward, stale = -float("inf"), 0
            for epoch in range(1, (1 if args.smoke else 80) + 1):
                mlp_epoch(net, optimizer, fit_x, train_reward, rng)
                with torch.no_grad():
                    reward = validation_reward(net.eval()(val_x), val_y, lam)
                if reward > best_reward + MIN_DELTA:
                    best_reward, best_epoch, stale = reward, epoch, 0
                    weights = deepcopy(net.state_dict())
                else:
                    stale += 1
                if args.experiment == "attention" and (epoch == 1 or epoch % 5 == 0):
                    print(f"Cross-Attention lambda={lam:g} epoch={epoch} "
                          f"validation_R={reward:.5f} best={best_reward:.5f}", flush=True)
                if stale >= args.patience:
                    break
            if not torch.isfinite(torch.tensor(best_reward)):
                raise ValueError(f"No finite validation reward for {name}, lambda {lam}")
            net.load_state_dict(weights)
            if return_model:
                return net.eval().requires_grad_(False), best_epoch
            with torch.no_grad():
                scores = net.eval()(test_x).cpu()
            if not torch.isfinite(scores).all():
                raise ValueError(f"Nonfinite {name} scores for lambda {lam}")
            metadata = dict(best_epoch=best_epoch, validation_R=best_reward, **config)
            if args.experiment == "attention":
                metadata["parameters"] = sum(parameter.numel() for parameter in net.parameters())
                print(f"Cross-Attention lambda={lam:g}: selected epoch {best_epoch}", flush=True)
            predictions[lam][name] = scores, metadata
    return predictions


def normalized_queries(rows, query_table, device):
    vectors = torch.stack([vector(query_table, row["qid"], ()) for row in rows]).to(device)
    if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) == 0).any():
        raise ValueError("Routing requires finite nonzero query embeddings")
    return F.normalize(vectors, dim=-1)


@torch.inference_mode()
def neighbor_predictions(fit, validation, test, tables, lo, hi, args, *, lambdas=LAMBDAS):
    """Estimate each action's reward from cosine-nearest training queries."""
    device = torch.device(args.device)
    query_table = tables[0]

    fit_x = normalized_queries(fit, query_table, device)
    candidates = sorted({min(k, len(fit)) for k in (1, 4, 8, 16, 32, 64)})
    val_neighbors, test_neighbors = [
        (normalized_queries(rows, query_table, device) @ fit_x.T).argsort(dim=1, descending=True, stable=True)[:, :candidates[-1]]
        for rows in (validation, test)
    ]
    fit_y, val_y = [action_data(rows, PROMPTS, MODELS, lo, hi - lo).to(device)
                    for rows in (fit, validation)]
    predictions = {}
    for lam in lambdas:
        train_reward = rewards(fit_y, lam)
        validation_scores = train_reward[val_neighbors].cumsum(dim=1)
        validation_by_k = {
            k: validation_reward(validation_scores[:, k - 1] / k, val_y, lam)
            for k in candidates
        }
        best_k = max(candidates, key=validation_by_k.__getitem__)
        scores = train_reward[test_neighbors[:, :best_k]].mean(dim=1).cpu()
        predictions[lam] = {
            "knn": (scores, dict(neighbors=best_k, validation_R=validation_by_k[best_k],
                                 validation_by_k=validation_by_k))
        }
    return predictions


@torch.inference_mode()
def kernel_predictions(fit, validation, test, tables, lo, hi, args, *, lambdas=LAMBDAS):
    """Fit RBF kernel ridge predictors of performance and cost for each action."""
    device = torch.device(args.device)
    fit_x, val_x, test_x = [
        normalized_queries(rows, tables[0], device).double()
        for rows in (fit, validation, test)
    ]
    fit_y, val_y = [action_data(rows, PROMPTS, MODELS, lo, hi - lo).to(device)
                    for rows in (fit, validation)]
    # One solve per setting covers both targets for all 36 actions.
    targets = fit_y[..., :2].double().flatten(1)
    target_mean = targets.mean(0)
    centered = targets - target_mean
    pair_distances = torch.pdist(fit_x)
    nonzero = pair_distances[pair_distances > 0]
    scale = float(nonzero.median()) if nonzero.numel() else 1.0
    train_d2 = torch.cdist(fit_x, fit_x).square()
    train_d2.fill_diagonal_(0)
    val_d2 = torch.cdist(val_x, fit_x).square()
    best = {}
    validation_grid = []
    for multiplier in (0.25, 0.5, 1.0, 2.0):
        bandwidth = scale * multiplier
        gamma = 0.5 / bandwidth ** 2
        train_kernel = (-gamma * train_d2).exp()
        val_kernel = (-gamma * val_d2).exp()
        for ridge in (0.001, 0.01, 0.1, 1.0):
            system = train_kernel.clone()
            system.diagonal().add_(ridge)
            weights = torch.cholesky_solve(centered, torch.linalg.cholesky(system))
            val_outcomes = (val_kernel @ weights + target_mean).reshape(*val_y.shape[:-1], 2)
            metrics = {lam: validation_reward(rewards(val_outcomes, lam), val_y, lam)
                       for lam in lambdas}
            validation_grid.append(dict(bandwidth=bandwidth, ridge=ridge, rewards=metrics))
            for lam, metric in metrics.items():
                if lam not in best or metric > best[lam][0]:
                    best[lam] = (metric, bandwidth, ridge, weights)

    test_d2 = torch.cdist(test_x, fit_x).square()
    predictions = {}
    for lam, (metric, bandwidth, ridge, weights) in best.items():
        kernel = (-test_d2 / (2 * bandwidth ** 2)).exp()
        outcomes = (kernel @ weights + target_mean).reshape(len(test), len(PROMPTS), len(MODELS), 2)
        scores = rewards(outcomes, lam).cpu()
        if not torch.isfinite(scores).all():
            raise ValueError(f"Nonfinite KRR scores for lambda {lam}")
        predictions[lam] = {
            "krr": (scores, dict(bandwidth=bandwidth, ridge=ridge, validation_R=metric,
                                 validation_grid=validation_grid))
        }
    return predictions


def tree_predictions(fit, validation, test, tables, lo, hi, args):
    """Fit one shared query-action reward regressor per cost regime."""
    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError("The trees experiment requires xgboost >= 2.1, < 4") from error

    if args.device.startswith("cuda") and (not torch.cuda.is_available()
                                          or not xgb.build_info().get("USE_CUDA")):
        raise RuntimeError("The trees experiment requires a visible GPU and a CUDA XGBoost build")

    prompt_ids = torch.eye(len(PROMPTS))[:, None, :].expand(-1, len(MODELS), -1)
    model_ids = torch.eye(len(MODELS))[None, :, :].expand(len(PROMPTS), -1, -1)
    action_features = torch.cat((prompt_ids, model_ids), dim=-1).flatten(0, 1)
    action_count = len(action_features)

    def matrix(rows):
        queries = torch.stack([vector(tables[0], row["qid"], ()) for row in rows])
        if not torch.isfinite(queries).all():
            raise ValueError("Nonfinite query embeddings for trees")
        features = torch.cat((
            queries.repeat_interleave(action_count, dim=0),
            action_features.repeat(len(rows), 1),
        ), dim=1)
        return xgb.DMatrix(features.numpy(), nthread=4)

    fit_matrix, val_matrix, test_matrix = map(matrix, (fit, validation, test))
    fit_y, val_y = [action_data(rows, PROMPTS, MODELS, lo, hi - lo)
                    for rows in (fit, validation)]
    rounds = (1, 2) if args.smoke else (10, 20, 40, 80, 120, 160, 200)
    params = dict(objective="reg:squarederror", tree_method="hist", device=args.device,
                  max_depth=4, eta=0.05, max_bin=128, reg_lambda=1,
                  seed=args.seed, nthread=4)
    predictions = {}
    for lam in LAMBDAS:
        fit_matrix.set_label(rewards(fit_y, lam).flatten().numpy())
        booster = xgb.train(params, fit_matrix, num_boost_round=rounds[-1])
        actual_device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if args.device.startswith("cuda") and not actual_device.startswith("cuda"):
            raise RuntimeError(f"XGBoost used {actual_device} instead of CUDA")

        def predict(data, size, trees):
            estimates = booster.predict(data, iteration_range=(0, trees))
            return torch.from_numpy(estimates).reshape(size, len(PROMPTS), len(MODELS))

        validation_by_round = {
            trees: validation_reward(predict(val_matrix, len(validation), trees), val_y, lam)
            for trees in rounds
        }
        best_round = max(rounds, key=validation_by_round.__getitem__)
        scores = predict(test_matrix, len(test), best_round)
        if not torch.isfinite(scores).all():
            raise ValueError(f"Nonfinite tree scores for lambda {lam}")
        predictions[lam] = {
            "trees": (scores, dict(boosting_rounds=best_round,
                                  validation_R=validation_by_round[best_round],
                                  validation_by_round=validation_by_round,
                                  xgboost_version=xgb.__version__, device=actual_device)),
        }
        print(f"Trees lambda={lam:g}: {best_round} rounds selected on {actual_device}", flush=True)
    return predictions


def run(args):
    lite = json.loads(args.lite_result.read_text())
    path = args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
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

    embedding_dir = args.data_root / "router"
    queries = load_table(embedding_dir / "query_embeddings.pt")
    tables = (queries, None, None, None)
    if args.experiment in ("rtr", "factorial", "attention"):
        tables = (queries, None, load_table(embedding_dir / "prompt_embeddings.pt"),
                  load_table(embedding_dir / "model_embeddings.pt"))
    if not isinstance(queries, dict) or set(qids) - queries.keys():
        raise ValueError("Missing query embeddings")

    fit_rows, val_rows = ([row for row in rows if row["qid"] in qids]
                          for qids in (train, val))
    fit_predict = {"rtr": rtr_predictions, "factorial": learned_predictions, "attention": learned_predictions,
                   "knn": neighbor_predictions, "krr": kernel_predictions,
                   "trees": tree_predictions}[args.experiment]
    predictions = fit_predict(fit_rows, val_rows, test_rows, tables, lo, hi, args)
    test_truth = action_data(test_rows, PROMPTS, MODELS, lo, hi - lo)

    regimes = {}
    for lam in LAMBDAS:
        saved = lite["regimes"][str(lam)]["methods"]
        lite_metrics = {key: saved["flat_mlp"][key] for key in ("P", "C", "R")}
        joint_metrics = {key: saved["joint_gnn"][key] for key in ("P", "C", "R")}
        if args.experiment != "rtr":
            evaluated = {name: summarize(test_rows, scores, test_truth, MODELS, lam)
                         for name, (scores, _) in predictions[lam].items()}
            regimes[str(lam)] = {
                "methods": {"lite": lite_metrics, **{
                    name: {key: result[key] for key in ("P", "C", "R")}
                    for name, result in evaluated.items()
                }},
                "candidates": {
                    name: {**predictions[lam][name][1], "selections": result["selections"],
                           "candidate_vs_lite": paired(result, saved["flat_mlp"], args.seed)}
                    for name, result in evaluated.items()
                },
            }
            if args.experiment == "factorial":
                regimes[str(lam)]["factorial_vs_additive"] = paired(
                    evaluated["factorial"], evaluated["additive"], args.seed,
                )
            continue
        rtr_scores, rtr_checkpoint = predictions[lam]
        rtr = summarize(test_rows, rtr_scores, test_truth, MODELS, lam)
        methods = {
            "rtr_adapted": {key: rtr[key] for key in ("P", "C", "R")},
            "lite": lite_metrics,
            "joint_gnn": joint_metrics,
        }
        regimes[str(lam)] = {
            "methods": methods,
            "rtr": {**rtr_checkpoint, "selections": rtr["selections"],
                    "lite_vs_rtr": paired(saved["flat_mlp"], rtr, args.seed)},
            "lite_minus_baseline": {name: lite_metrics["R"] - result["R"]
                                    for name, result in methods.items() if name != "lite"},
        }
    if args.experiment != "rtr":
        return {**provenance, "protocol": f"rq1_{args.experiment}_v1",
                "lite_result_sha256": digest(args.lite_result), "regimes": regimes}
    return {**provenance, "protocol": "rq1_joint_baselines_v3",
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
    parser.add_argument("--experiment", choices=("rtr", "factorial", "knn", "krr", "trees", "attention"), default="rtr")
    parser.set_defaults(patience=18)
    args = parser.parse_args()
    if args.output_dir.exists() or not args.split_manifest.is_file():
        parser.error("an existing split manifest and a new output directory are required")
    result = run(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "results.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
