"""Benchmark one RQ1 router per process at lambda=0.5."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn.functional import softplus

from router import graphrouter_joint as graph
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, MIN_DELTA, PATIENCE, cost_bounds, fit_flat, rewards, validation_reward
from run_rq1_joint_baselines import rtr_predictions
from run_unseen_6x3 import fit_graph, mlp_features, mlp_score
from train_router_support_graph import MODELS, PROMPTS, TASKS, load_table, vector

LAM = 0.5
METHODS = ("lite", "rtr", "joint_gnn")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def start_phase(device):
    gc.collect()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def end_phase(start, device):
    synchronize(device)
    info = {"seconds": perf_counter() - start}
    if device.type == "cuda":
        info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        info["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return info


def fit_method(args, fit, val, tables, lo, hi, device):
    torch.manual_seed(args.seed)
    if args.method == "rtr":
        config = SimpleNamespace(device=args.device, seed=args.seed,
                                 patience=PATIENCE, smoke=args.smoke)
        quality, cost, epoch = rtr_predictions(
            fit, val, [], tables, lo, hi, config, lambdas=(LAM,), return_models=True,
        )
        return (quality, cost), epoch, None

    fit_y, val_y = [graph.action_data(group, PROMPTS, MODELS, lo, hi - lo)
                    for group in (fit, val)]
    if args.method == "lite":
        fit_x, val_x = [mlp_features(rows, MODELS, tables, device) for rows in (fit, val)]
        net, epoch = fit_flat(
            fit_x, rewards(fit_y, LAM).to(device),
            lambda model: validation_reward(mlp_score(model, val_x), val_y, LAM),
            1 if args.smoke else 80, args.seed, device,
        )
        return (net,), epoch, None

    visible = graph.make_visible(fit, PROMPTS, MODELS, fit_y, LAM)
    net, epoch = fit_graph(
        graph.graph_inputs(fit, [], PROMPTS, MODELS, tables, visible, device),
        fit_y, torch.ones(len(fit), dtype=torch.bool),
        lambda model: validation_reward(
            graph.evaluate_scores(model, fit, val, PROMPTS, MODELS, tables, visible, device),
            val_y, LAM,
        ),
        1 if args.smoke else 1000, device, lam=LAM, seed=args.seed, patience=PATIENCE,
        min_delta=MIN_DELTA, metric_name="reward",
    )
    return (net,), epoch, visible


def prepare_scorer(method, networks, fit, tables, visible, device):
    _, task_table, prompt_table, model_table = tables
    prompts = torch.stack([vector(prompt_table, p, PROMPTS) for p in PROMPTS]).to(device)
    model_count = len(MODELS)
    prompt_count = len(PROMPTS)

    if method == "joint_gnn":
        base_task, base_query, models, src, dst, attrs = graph.graph_inputs(
            fit, [], PROMPTS, MODELS, tables, visible, device,
        )
        base_src = torch.tensor(src, dtype=torch.long, device=device)
        base_dst = torch.tensor(dst, dtype=torch.long, device=device)
        base_attrs = torch.tensor(attrs, dtype=torch.float32, device=device).reshape(-1, 3)
        task_vectors = torch.stack([vector(task_table, task, TASKS) for task in TASKS]).to(device)

        def score(query, rows):
            n = len(rows)
            q = torch.cat((query[:, None, :].expand(-1, prompt_count, -1),
                           prompts[None, :, :].expand(n, -1, -1)), dim=-1).flatten(0, 1)
            task_ids = torch.tensor([TASKS.index(r["task"]) for r in rows], device=device)
            tasks = task_vectors[task_ids].repeat_interleave(prompt_count, dim=0)
            count = len(q)
            target_src = torch.arange(len(base_query), len(base_query) + count, device=device)
            target_dst = torch.arange(len(base_query) + count,
                                      len(base_query) + count + model_count, device=device)
            edges = torch.stack((
                torch.cat((base_src, target_src.repeat_interleave(model_count))),
                torch.cat((base_dst + count, target_dst.repeat(count))),
            ))
            attrs = torch.cat((base_attrs, base_attrs.new_zeros(count * model_count, 3)))
            visible_mask = torch.arange(edges.shape[1], device=device) < len(base_src)
            return networks[0](
                torch.cat((base_task, tasks)), torch.cat((base_query, q)), models, edges,
                edge_mask=~visible_mask, edge_can_see=visible_mask, edge_weight=attrs,
            ).reshape(n, prompt_count, model_count)

        return score

    models = torch.stack([vector(model_table, m, MODELS) for m in MODELS]).to(device)
    pairs = torch.cat((prompts[:, None, :].expand(-1, model_count, -1),
                       models[None, :, :].expand(prompt_count, -1, -1)), dim=-1)
    prompt_ids = torch.arange(prompt_count, device=device).repeat_interleave(model_count)
    model_ids = torch.arange(model_count, device=device).repeat(prompt_count)

    def score(query, rows):
        n = len(query)
        features = torch.cat((query[:, None, None, :].expand(-1, prompt_count, model_count, -1),
                              pairs[None, ...].expand(n, -1, -1, -1)), dim=-1)
        if method == "lite":
            return networks[0](features)
        flat = features.flatten(0, 2)
        p, m = prompt_ids.repeat(n), model_ids.repeat(n)
        quality = networks[0](flat, p, m).softmax(-1)[:, 1]
        cost = softplus(networks[1](flat, p, m).squeeze(-1))
        return (quality - LAM * cost).reshape(n, prompt_count, model_count)

    return score


@torch.inference_mode()
def measure(score, query, test, batch_size, repeats, device):
    def decide(start):
        end = min(start + batch_size, len(test))
        scores = score(query[start:end], test[start:end])
        return scores.flatten(1).argmax(1).cpu()

    for i in range(10):
        decide((i * batch_size) % len(test))
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    samples = []
    for _ in range(repeats):
        for i in range(0, len(test), batch_size):
            begin = perf_counter()
            decide(i)
            synchronize(device)
            samples.append(perf_counter() - begin)
    phase = end_phase(start, device)
    ordered = sorted(samples)
    phase.update(samples=len(samples), batch_size=batch_size,
                 queries_per_second=len(test) * repeats / sum(samples),
                 median_batch_ms=1000 * median(samples),
                 p95_batch_ms=1000 * ordered[math.ceil(0.95 * len(samples)) - 1])
    return phase


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    raw = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = {row["qid"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate query IDs")
    split = load_or_create_splits(ids, args.split_manifest, args.seed)
    fit, val, test = ([row for row in rows if row["qid"] in part] for part in split)
    lo, hi = cost_bounds(fit)
    tables = tuple(load_table(args.data_root / "router" / f"{name}_embeddings.pt")
                   for name in ("query", "task", "prompt", "model"))
    print(f"Fitting {args.method}, seed {args.seed}", flush=True)
    start = start_phase(device)
    nets, epoch, visible = fit_method(args, fit, val, tables, lo, hi, device)
    training = end_phase(start, device)

    query = torch.stack([vector(tables[0], row["qid"], ()) for row in test]).to(device)
    start = start_phase(device)
    score = prepare_scorer(args.method, nets, fit, tables, visible, device)
    preparation = end_phase(start, device)
    with torch.inference_mode():
        scores = score(query, test).cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite benchmark scores")
        if args.method == "joint_gnn":
            expected = graph.evaluate_scores(nets[0], fit, test, PROMPTS, MODELS, tables, visible, device)
            if not torch.allclose(scores, expected, rtol=1e-5, atol=1e-6):
                raise ValueError("Prepared GNN scoring diverged from the RQ1 implementation")
        batched_choices = scores.flatten(1).argmax(1)
        single_choices = torch.cat([
            score(query[i:i+1], test[i:i+1]).flatten(1).argmax(1).cpu()
            for i in range(len(test))
        ])
    training["best_epoch"] = epoch
    inference = [measure(score, query, test, size, args.repeats, device)
                 for size in (1, min(16, len(test)))]
    truth = graph.action_data(test, PROMPTS, MODELS, lo, hi - lo).flatten(1, 2)
    selected = truth[torch.arange(len(test)), batched_choices]
    return dict(
        protocol="rq1_router_benchmark_v1", method=args.method, seed=args.seed, lambda_cost=LAM,
        smoke=args.smoke, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        torch_version=str(torch.__version__), torch_cuda=torch.version.cuda,
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        cost_reference=dict(min=lo, max=hi, clipped=False),
        test_queries=len(test), actions=len(PROMPTS) * len(MODELS),
        parameter_count=sum(p.numel() for net in nets for p in net.parameters()),
        training=training, preparation=preparation, inference=inference,
        single_vs_batch_action_changes=int((single_choices != batched_choices).sum()),
        test_metrics=dict(P=float(selected[:, 0].mean()), C=float(selected[:, 1].mean()),
                          R=float(rewards(selected, LAM).mean())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file() or args.repeats < 1:
        parser.error("Provide a new output file, an existing split manifest and positive repeats")
    if not args.smoke and (args.device != "cuda:0" or os.getenv("CUDA_VISIBLE_DEVICES") != "3"):
        parser.error("Run the benchmark with CUDA_VISIBLE_DEVICES=3 and --device cuda:0")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
