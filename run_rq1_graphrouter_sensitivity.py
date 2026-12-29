"""Run the GraphRouter Direct edge-mask sensitivity check on one RQ1 split."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import train_graphrouter_unseen as direct
from router import graphrouter_joint as joint
from router.data_validation import require_complete_action_space
from router.graphrouter_official import EncoderDecoderNet
from router.splits import load_or_create_splits
from run_rq1_closed_pool import DIRECT, LAMBDAS, LOG_DIR, MIN_DELTA, cost_bounds, validation_reward
from train_router_support_graph import MODELS, PROMPTS, load_table

EPOCHS = 1000
MASKS_PER_STEP = 32


def fit_edge_masked(inputs, fit_values, validate, lam, seed, epochs, device):
    task, query, models, src, dst, attrs = inputs
    edges = torch.tensor([src, dst], dtype=torch.long, device=device)
    attributes = torch.tensor(attrs, dtype=torch.float32, device=device)
    _, labels = joint.best_action_labels(fit_values.unsqueeze(1), lam)
    labels = labels.to(device)
    if labels.numel() != edges.shape[1]:
        raise ValueError("Training labels and Direct edges are misaligned")

    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = EncoderDecoderNet(query.shape[1], models.shape[1], 8, 3).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
    history = []
    best_reward = float("-inf")
    for epoch in range(1, epochs + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for _ in range(MASKS_PER_STEP):
            predict = torch.rand(len(labels), generator=rng) >= 0.5
            if not predict.any():
                predict[0] = True
            predict = predict.to(device)
            scores = net(task, query, models, edges, edge_mask=predict,
                         edge_can_see=~predict, edge_weight=attributes)
            loss = F.binary_cross_entropy(scores.flatten(), labels[predict])
            (loss / MASKS_PER_STEP).backward()
            loss_sum += loss.detach()
        optimizer.step()
        metric = validate(net)
        history.append(dict(epoch=epoch, train_bce=float(loss_sum / MASKS_PER_STEP),
                            validation_reward=metric))
        if metric > best_reward + MIN_DELTA:
            best_reward, best_epoch = metric, epoch
            best_state = deepcopy(net.state_dict())
        if epoch == 1 or epoch % 25 == 0:
            print(f"lambda={lam} epoch={epoch}/{epochs} validation_R={metric:.6f} "
                  f"best_epoch={best_epoch}", flush=True)

    net.load_state_dict(best_state)
    return net.eval().requires_grad_(False), best_epoch, history


def run(args):
    device = torch.device(args.device)
    source = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    require_complete_action_space(rows, PROMPTS, MODELS)
    qids = {r["qid"] for r in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    tr, va, te = load_or_create_splits(qids, args.split_manifest, args.seed)
    fit, val, test = ([r for r in rows if r["qid"] in part] for part in (tr, va, te))
    lo, hi = cost_bounds(fit)
    provenance = dict(
        seed=args.seed, dataset_sha256=hashlib.sha256(source).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        train_qids=sorted(tr), validation_qids=sorted(va), test_qids=[r["qid"] for r in test],
        model_order=list(MODELS), prompt_order=list(PROMPTS),
        cost_reference=dict(field="cost_proxy_money", min=lo, max=hi, clipped=False),
    )
    reference_raw = args.reference.read_bytes()
    reference = json.loads(reference_raw)
    if reference.get("protocol") != "rq1_closed_pool_v2" or reference.get("smoke") is not False:
        raise ValueError("Expected the original full RQ1 reference")
    for key, value in provenance.items():
        if reference.get(key) != value:
            raise ValueError(f"Original RQ1 reference differs on {key}")

    root = args.data_root / "router"
    tables = tuple(load_table(root / f"{name}_embeddings.pt") for name in ("query", "task", "model"))
    fit_values, val_values = [joint.action_data(part, PROMPTS, MODELS, lo, hi - lo)[:, DIRECT]
                              for part in (fit, val)]
    lam = args.lambda_cost
    visible = direct.make_visible(fit, MODELS, fit_values, lam)
    inputs = direct.graph_inputs(fit, [], MODELS, tables, visible, device)

    def score(net, targets):
        return direct.evaluate_scores(net, fit, targets, MODELS, tables, visible, device)

    epochs = 1 if args.smoke else EPOCHS
    net, best_epoch, history = fit_edge_masked(
        inputs, fit_values, lambda net: validation_reward(score(net, val), val_values, lam),
        lam, args.seed, epochs, device,
    )
    scores = score(net, test)
    truth = joint.action_data(test, PROMPTS, MODELS, lo, hi - lo)[:, DIRECT]
    result = direct.summarize(test, scores, truth, MODELS, lam)
    original = reference["regimes"][str(lam)]
    comparisons = {}
    if not args.smoke:
        for name in ("graphrouter_direct", "fixed_model_direct", "smallest_llm_direct"):
            baseline = original["methods"][name]
            if [r["qid"] for r in baseline["selections"]] != provenance["test_qids"]:
                raise ValueError(f"Test query order differs for {name}")
            comparisons[name] = {k: result[k] - baseline[k] for k in ("P", "C", "R")}

    return dict(
        **provenance, protocol="rq1_graphrouter_direct_edge_mask_v1", smoke=args.smoke,
        lambda_cost=lam, reference_sha256=hashlib.sha256(reference_raw).hexdigest(),
        device=str(device), torch_version=str(torch.__version__),
        training=dict(epochs=epochs, mask_unit="edge", mask_rate=0.5,
                      masks_per_step=MASKS_PER_STEP, learning_rate=0.0003,
                      weight_decay=0.0001, min_delta=MIN_DELTA,
                      checkpoint_metric="validation_reward", context="train_only"),
        original_best_epoch=original["best_epochs"]["graphrouter_direct"], best_epoch=best_epoch,
        best_validation_reward=history[best_epoch - 1]["validation_reward"],
        history=history, metrics=result, candidate_scores=scores.tolist(),
        difference_vs_reference=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split-manifest", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lambda-cost", type=float, choices=LAMBDAS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch and set smoke in the output")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("Provide an existing split manifest and a new output file")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
