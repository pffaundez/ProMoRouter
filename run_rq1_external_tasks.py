"""Replay RQ1 training and evaluate the frozen policies on external tasks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from audit_graphrouter_joint_fixed import paired
from router.graphrouter_joint import action_data
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, LAMBDAS, PATIENCE, cost_bounds, fit_flat, rewards, validation_reward
from run_rq1_joint_baselines import (
    kernel_predictions, learned_predictions, neighbor_predictions, rtr_predictions,
)
from run_rq1_lite_fixed_prompt import fit_best_prompt
from run_unseen_6x3 import mlp_features, mlp_score
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table

BASELINES = dict(rtr=rtr_predictions, knn=neighbor_predictions,
                 krr=kernel_predictions, attention=learned_predictions)


def read_log(raw, *, require_outcomes=True):
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("An interaction log must contain unique queries")
    if require_outcomes:
        require_complete_action_space(rows, PROMPTS, MODELS)
    return rows


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    source_raw = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    target_raw = (args.route_queries or args.external_log).read_bytes()
    source = read_log(source_raw)
    target = read_log(target_raw, require_outcomes=args.route_queries is None)
    source_qids = {r["qid"] for r in source}
    tasks = sorted({r["task"] for r in target})
    if len(tasks) not in (2, 3) or set(tasks) & {r["task"] for r in source}:
        raise ValueError("Supply two or three distinct external tasks")
    if source_qids & {r["qid"] for r in target}:
        raise ValueError("Source and external query IDs must be disjoint")
    tr, va, te = load_or_create_splits(source_qids, args.split_manifest, args.seed)
    fit, val, test = ([r for r in source if r["qid"] in ids] for ids in (tr, va, te))
    combined = test + target
    lo, hi = cost_bounds(fit)
    lam = args.lambda_cost
    provenance = dict(
        seed=args.seed, smoke=args.smoke, dataset_sha256=hashlib.sha256(source_raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(tr), validation_qids=sorted(va), test_qids=[r["qid"] for r in test],
        prompt_order=list(PROMPTS), model_order=list(MODELS),
        cost_reference=dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
    )
    reference = json.loads(args.reference.read_bytes())
    if reference.get("protocol") != "rq1_closed_pool_v2" or any(
        reference.get(k) != v for k, v in provenance.items()
    ):
        raise ValueError("Joint Lite reference does not match the source training protocol")
    ref = reference["regimes"][str(lam)]

    root = args.data_root / "router"
    source_queries = load_table(root / "query_embeddings.pt")
    external_queries = load_table(args.external_query_embeddings)
    if not isinstance(source_queries, dict) or not isinstance(external_queries, dict):
        raise ValueError("Query embeddings must be keyed by query ID")
    external_ids = {row["qid"] for row in target}
    if not external_ids <= external_queries.keys():
        raise ValueError("Missing external query embeddings")
    queries = {**source_queries, **{qid: external_queries[qid] for qid in external_ids}}
    tables = (queries, None, load_table(root / "prompt_embeddings.pt"),
              load_table(root / "model_embeddings.pt"))
    fit_x, val_x, evaluation_x = [mlp_features(part, MODELS, tables, device)
                                  for part in (fit, val, combined)]
    fit_y, val_y = [action_data(part, PROMPTS, MODELS, lo, hi - lo) for part in (fit, val)]
    net, epoch = fit_flat(
        fit_x, rewards(fit_y, lam).to(device),
        lambda model: validation_reward(mlp_score(model, val_x), val_y, lam),
        1 if args.smoke else 80, args.seed, device,
    )
    joint_scores = mlp_score(net, evaluation_x)
    original_scores = torch.tensor(ref["learned_candidate_scores"]["flat_mlp"])
    replay_scores = joint_scores[:len(test)]
    if not torch.equal(replay_scores.flatten(1).argmax(1), original_scores.flatten(1).argmax(1)):
        raise ValueError("Joint Lite replay changed original test decisions. Check embeddings and runtime.")
    print(f"Joint Lite replay verified on {len(test)} original test queries", flush=True)

    prompt_idx, fixed, fixed_validation = fit_best_prompt(
        fit_x, val_x, fit_y, val_y, lam, args, device,
    )
    fixed_scores = torch.full_like(joint_scores, -torch.inf)
    fixed_scores[:, prompt_idx] = mlp_score(fixed, evaluation_x[:, prompt_idx])
    predictions = {
        "lite_joint": joint_scores,
        "lite_best_fixed": fixed_scores,
    }
    settings = dict(
        lite_joint=dict(best_epoch=epoch, original_best_epoch=ref["best_epochs"]["flat_mlp"],
                        max_source_score_difference=float((replay_scores - original_scores).abs().max())),
        lite_best_fixed=dict(prompt=PROMPTS[prompt_idx], validation=fixed_validation),
    )
    del fit_x, val_x, evaluation_x, net, fixed
    for name in args.baselines:
        print(f"Reconstructing {name} on the original RQ1 split", flush=True)
        config = SimpleNamespace(device=args.device, seed=args.seed, smoke=args.smoke,
                                 patience=PATIENCE, experiment=name)
        output = BASELINES[name](fit, val, combined, tables, lo, hi, config, lambdas=(lam,))[lam]
        if name == "rtr":
            output = {"rtr_adapted": output}
        for method, (scores, metadata) in output.items():
            predictions[method], settings[method] = scores, metadata

    # These outcomes are read for scoring only, after every policy is fixed.
    source_truth = action_data(test, PROMPTS, MODELS, lo, hi - lo)
    original_replay = {
        name: {k: metrics[k] for k in ("P", "C", "R")}
        for name, scores in predictions.items()
        for metrics in [summarize(test, scores[:len(test)], source_truth, MODELS, lam)]
    }
    # For optional baseline references, check exact source decisions, not only mean reward.
    for path in args.baseline_reference:
        saved = json.loads(path.read_bytes())
        if any(saved.get(k) != v for k, v in provenance.items()):
            raise ValueError(f"Baseline reference does not match source protocol: {path}")
        regime = saved["regimes"][str(lam)]
        candidates = dict(regime.get("candidates", {}))
        if "rtr" in regime:
            candidates["rtr_adapted"] = regime["rtr"]
        for name, entry in candidates.items():
            if name not in predictions:
                continue
            replay = summarize(test, predictions[name][:len(test)], source_truth, MODELS, lam)
            choice = lambda m: [(r["qid"], r["prompt"], r["model"]) for r in m["selections"]]
            if choice(replay) != choice(entry):
                raise ValueError(f"Baseline replay changed original decisions: {name}")
            settings[name]["source_decisions_verified"] = True

    if args.route_queries is not None:
        selections = {}
        requests = {}
        for name, scores in predictions.items():
            decisions = []
            for row, index in zip(target, scores[len(test):].flatten(1).argmax(1).tolist()):
                prompt_idx, model_idx = divmod(index, len(MODELS))
                choice = dict(qid=row["qid"], task=row["task"], prompt=PROMPTS[prompt_idx],
                              model=MODELS[model_idx])
                decisions.append(choice)
                key = (choice["qid"], choice["prompt"], choice["model"])
                requests[key] = dict(choice, query_text=row["query_text"])
            selections[name] = decisions
        return dict(**provenance, protocol="rq3_external_routes_v1", lambda_cost=lam,
                    queries_sha256=hashlib.sha256(target_raw).hexdigest(),
                    external_embeddings_sha256=hashlib.sha256(
                        args.external_query_embeddings.read_bytes()).hexdigest(),
                    settings=settings, source_replay=original_replay,
                    selections=selections, requests=list(requests.values()))

    by_task = {}
    for task in tasks:
        indices = [i for i, row in enumerate(target) if row["task"] == task]
        group = [target[i] for i in indices]
        truth = action_data(group, PROMPTS, MODELS, lo, hi - lo)
        methods = {name: summarize(group, scores[[len(test) + i for i in indices]],
                                   truth, MODELS, lam)
                   for name, scores in predictions.items()}
        by_task[task] = dict(methods=methods, lite_minus={
            name: paired(methods["lite_joint"], metrics, args.seed)
            for name, metrics in methods.items() if name != "lite_joint"
        })
    macro = {name: {k: mean(fold["methods"][name][k] for fold in by_task.values())
                    for k in ("P", "C", "R")} for name in predictions}
    return dict(
        **provenance, protocol="rq1_external_tasks_zero_shot_v1", lambda_cost=lam,
        device=str(device), torch_version=str(torch.__version__),
        external_dataset_sha256=hashlib.sha256(target_raw).hexdigest(),
        external_embeddings_sha256=hashlib.sha256(args.external_query_embeddings.read_bytes()).hexdigest(),
        settings=settings, source_replay=original_replay, by_task=by_task, task_macro=macro,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split-manifest", "reference",
                 "external-query-embeddings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--external-log", type=Path)
    inputs.add_argument("--route-queries", type=Path)
    parser.add_argument("--baseline-reference", type=Path, nargs="*", default=[])
    parser.add_argument("--baselines", choices=tuple(BASELINES), nargs="*",
                        default=list(BASELINES))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lambda-cost", type=float, choices=LAMBDAS, default=0.5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.prompt = "best"
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("Provide an existing source split manifest and a new output file")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
