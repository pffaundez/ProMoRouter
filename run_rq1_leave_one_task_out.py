"""Evaluate joint and fixed-prompt Lite on a completely held-out task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

TASKS = ("gsm8k", "hotpotqa", "squad", "alpaca")
LAMBDAS = (0.1, 0.5, 0.9)


def partition(rows, held_task, seed):
    groups = {task: [] for task in TASKS}
    qids = set()
    for row in rows:
        if row["qid"] in qids or row["task"] not in groups:
            raise ValueError(f"Duplicate query or unexpected task: {row['qid']}")
        qids.add(row["qid"])
        groups[row["task"]].append(row)
    if any(len(group) < 2 for group in groups.values()):
        raise ValueError("Every task needs at least two queries")
    fit, validation = [], []
    for task in TASKS:
        if task == held_task:
            continue
        group = sorted(groups[task], key=lambda row: row["qid"])
        random.Random(f"{seed}:{task}").shuffle(group)
        count = max(1, round(0.15 * len(group)))
        validation.extend(group[:count])
        fit.extend(group[count:])
    return fit, validation, sorted(groups[held_task], key=lambda row: row["qid"])


def run(args):
    import torch

    from audit_graphrouter_joint_fixed import paired
    from router.graphrouter_joint import action_data
    from router.data_validation import require_complete_action_space
    from run_rq1_closed_pool import LOG_DIR, cost_bounds, fit_flat, rewards, validation_reward
    from run_rq1_lite_fixed_prompt import fit_best_prompt
    from run_unseen_6x3 import mlp_features, mlp_score
    from train_graphrouter_joint_unseen import summarize
    from train_router_support_graph import MODELS, PROMPTS, load_table

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    raw = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require_complete_action_space(rows, PROMPTS, MODELS)
    fit, val, test = partition(rows, args.held_task, args.seed)
    lo, hi = cost_bounds(fit)
    tables = (load_table(args.data_root / "router/query_embeddings.pt"), None,
              load_table(args.data_root / "router/prompt_embeddings.pt"),
              load_table(args.data_root / "router/model_embeddings.pt"))
    fit_x, val_x, test_x = [mlp_features(part, MODELS, tables, device)
                            for part in (fit, val, test)]
    fit_y, val_y = [action_data(part, PROMPTS, MODELS, lo, hi - lo)
                    for part in (fit, val)]
    lam = args.lambda_cost
    epochs = 1 if args.smoke else 80
    print(f"Held-out {args.held_task}: {len(fit)} fit, {len(val)} validation, {len(test)} test",
          flush=True)
    net, epoch = fit_flat(
        fit_x, rewards(fit_y, lam).to(device),
        lambda model: validation_reward(mlp_score(model, val_x), val_y, lam),
        epochs, args.seed, device,
    )
    joint_scores = mlp_score(net, test_x)
    print(f"Joint Lite checkpoint: epoch {epoch}", flush=True)

    prompt_idx, fixed_net, fixed_validation = fit_best_prompt(
        fit_x, val_x, fit_y, val_y, lam, args, device,
    )
    fixed_scores = mlp_score(fixed_net, test_x[:, prompt_idx])
    if not torch.isfinite(joint_scores).all() or not torch.isfinite(fixed_scores).all():
        raise ValueError("Nonfinite test scores")
    truth = action_data(test, PROMPTS, MODELS, lo, hi - lo)
    prompt_slice = slice(prompt_idx, prompt_idx + 1)

    def evaluate_fixed(scores):
        masked = torch.full(truth.shape[:-1], -torch.inf, dtype=scores.dtype)
        masked[:, prompt_slice] = scores
        return summarize(test, masked, truth, MODELS, lam)

    joint = summarize(test, joint_scores, truth, MODELS, lam)
    fixed = evaluate_fixed(fixed_scores.unsqueeze(1))
    oracle_joint = summarize(test, rewards(truth, lam), truth, MODELS, lam)
    oracle_fixed = evaluate_fixed(rewards(truth[:, prompt_slice], lam))
    comparison = paired(joint, fixed, args.seed)
    print(f"Fixed prompt: {PROMPTS[prompt_idx]}, joint − fixed R: {comparison['gain']:+.5f}",
          flush=True)
    return dict(
        protocol="rq1_leave_one_task_out_v1", held_out_task=args.held_task,
        seed=args.seed, lambda_cost=lam, smoke=args.smoke, device=str(device),
        torch_version=str(torch.__version__), dataset_sha256=hashlib.sha256(raw).hexdigest(),
        train_qids=[row["qid"] for row in fit], validation_qids=[row["qid"] for row in val],
        test_qids=[row["qid"] for row in test], prompt_order=PROMPTS, model_order=MODELS,
        cost_reference=dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
        joint_best_epoch=epoch, fixed_prompt=PROMPTS[prompt_idx], fixed_validation=fixed_validation,
        methods=dict(lite_joint=joint, lite_best_fixed=fixed,
                     oracle_joint=oracle_joint, oracle_selected_prompt=oracle_fixed),
        joint_minus_fixed=comparison,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-task", choices=TASKS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lambda-cost", type=float, choices=LAMBDAS, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    args.prompt = "best"
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
