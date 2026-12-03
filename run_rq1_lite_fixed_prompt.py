"""Matched model-only Lite control with a preset or validation-selected prompt."""
import argparse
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
from run_rq1_closed_pool import (
    LAMBDAS, LOG_DIR, cost_bounds, fit_flat, rewards, validation_reward,
)
from run_unseen_6x3 import mlp_features, mlp_score
from train_graphrouter_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table


def fit_best_prompt(fit_x, val_x, fit_values, val_values, lam, args, device):
    evidence = {}
    best_reward = -math.inf
    candidates = PROMPTS if args.prompt == "best" else (args.prompt,)
    for prompt in candidates:
        i = PROMPTS.index(prompt)
        val_truth = val_values[:, i]
        val_features = val_x[:, i]

        def evaluate(net):
            return validation_reward(mlp_score(net, val_features), val_truth, lam)

        net, epoch = fit_flat(
            fit_x[:, i], rewards(fit_values[:, i], lam).to(device),
            evaluate, 1 if args.smoke else 80, args.seed, device,
        )
        score = evaluate(net)
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite validation reward for {prompt}")
        evidence[prompt] = dict(best_epoch=epoch, validation_R=score)
        if score > best_reward:
            best_reward, selected, best_net = score, i, net
    return selected, best_net, evidence


def run(args):
    device = torch.device(args.device)
    data_path = args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl"
    raw = data_path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    qids = {row["qid"] for row in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    require_complete_action_space(rows, PROMPTS, MODELS)
    tr, va, te = load_or_create_splits(qids, args.split_manifest, args.seed)
    fit, val, test = ([row for row in rows if row["qid"] in ids] for ids in (tr, va, te))
    lo, hi = cost_bounds(fit)
    span = hi - lo
    provenance = dict(
        seed=args.seed, dataset_sha256=hashlib.sha256(raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(tr), validation_qids=sorted(va), test_qids=[row["qid"] for row in test],
        prompt_order=list(PROMPTS), model_order=list(MODELS),
        cost_reference=dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
    )
    reference = json.loads(args.reference.read_text()) if args.reference else None
    if reference is not None:
        if reference["protocol"] != "rq1_closed_pool_v2" or reference["smoke"] != args.smoke:
            raise ValueError("Expected a matched RQ1 Joint Lite result")
        for key, value in provenance.items():
            if reference[key] != value:
                raise ValueError(f"Reference mismatch: {key}")

    tables = tuple(load_table(args.data_root / "router" / f"{key}_embeddings.pt")
                   for key in ("query", "task", "prompt", "model"))
    fit_values = joint.action_data(fit, PROMPTS, MODELS, lo, span)
    val_values = joint.action_data(val, PROMPTS, MODELS, lo, span)
    fit_x, val_x, test_x = (mlp_features(part, MODELS, tables, device)
                            for part in (fit, val, test))
    predictions = {}
    for lam in LAMBDAS:
        i, net, evidence = fit_best_prompt(fit_x, val_x, fit_values, val_values, lam, args, device)
        scores = mlp_score(net, test_x[:, i])
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite test scores")
        predictions[str(lam)] = i, scores, evidence
        print(f"lambda={lam}: fixed prompt {PROMPTS[i]} (mode={args.prompt})", flush=True)

    truth = joint.action_data(test, PROMPTS, MODELS, lo, span)
    regimes = {}
    for key, (i, scores, evidence) in predictions.items():
        metrics = summarize(test, scores, truth[:, i], MODELS, float(key))
        for row in metrics["selections"]:
            row["prompt"] = PROMPTS[i]
        metrics["prompt_counts"] = {PROMPTS[i]: len(test)}
        metrics["mean_weighted_token_proxy"] = lo + span * metrics["C"]
        result = dict(selected_prompt=PROMPTS[i], validation=evidence,
                      metrics=metrics, candidate_scores=scores.tolist())
        if reference is not None:
            baseline = reference["regimes"][key]["methods"]["flat_mlp"]
            if [row["qid"] for row in baseline["selections"]] != provenance["test_qids"]:
                raise ValueError("Joint Lite predictions are misaligned")
            result["joint_minus_fixed"] = paired(baseline, metrics, args.seed)
        regimes[key] = result
    return dict(protocol="rq1_lite_fixed_prompt_v1", smoke=args.smoke,
                device=str(device), torch_version=torch.__version__, prompt_mode=args.prompt,
                **provenance, regimes=regimes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Existing joint RQ1 JSON for this seed")
    parser.add_argument("--prompt", choices=("best", *PROMPTS), default="best",
                        help="Fix a specific prompt or select one using validation reward")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("An existing split manifest and a new output path are required")
    if not args.smoke and (args.device != "cuda:0" or args.reference is None):
        parser.error("The benchmark requires a CUDA device and the matching --reference")
    if args.device == "cuda:0" and not torch.cuda.is_available():
        parser.error("A working CUDA device is required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
