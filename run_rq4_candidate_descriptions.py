"""Measure ranking sensitivity to candidate descriptions in frozen RQ1 routers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from torch.nn.functional import cosine_similarity

from audit_graphrouter_joint_fixed import paired
from router import graphrouter_joint as graph
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq1_closed_pool import LOG_DIR, PATIENCE, cost_bounds, rewards
from run_rq1_joint_baselines import learned_predictions
from run_rq1_router_benchmark import fit_method
from run_unseen_6x3 import mlp_features, mlp_score
from scripts.build_node_description_embeddings import TextEmbedder
from train_graphrouter_joint_unseen import summarize
from train_router_support_graph import MODELS, PROMPTS, load_table, vector

LAM = 0.5
METHODS = ("lite", "attention", "joint_gnn")
AXES = {"prompt": (2, PROMPTS), "model": (3, MODELS)}
VARIANTS = {"paraphrase", "structured", "enriched"}


def description_tables(root, config, original, device):
    yield "original", original, {}
    if not config or config.keys() - AXES.keys():
        raise ValueError("Descriptions must specify prompt, model, or both")
    metadata = json.loads((root / "node_description_embedding_metadata.json").read_bytes())
    encoder_name = metadata["encoder"]
    backend = metadata.get("backend", "sentence_transformers")
    if encoder_name.startswith("deterministic_hash_"):
        encoder = TextEmbedder("hash", encoder_name, device, int(encoder_name.rsplit("_", 1)[1]))
    else:
        encoder = TextEmbedder(backend, encoder_name, device, 384)
    for axis, variants in config.items():
        slot, pool = AXES[axis]
        if variants.keys() != VARIANTS:
            raise ValueError(f"{axis} requires paraphrase, structured, and enriched")
        pack = torch.load(root / f"{axis}_embeddings.pt", map_location="cpu", weights_only=True)
        texts = pack.get("texts") if isinstance(pack, dict) else None
        if not isinstance(texts, dict) or not set(pool) <= texts.keys():
            raise ValueError(f"Original {axis} pack must include the descriptions")
        saved = torch.stack([vector(original[slot], key, pool) for key in pool])
        rebuilt = encoder.encode([texts[key] for key in pool], batch_size=32)
        if saved.shape != rebuilt.shape or not torch.allclose(saved, rebuilt, atol=1e-4, rtol=2e-3):
            raise ValueError(f"Cannot reproduce original {axis} embeddings with {encoder_name}")
        for name, descriptions in sorted(variants.items()):
            if set(descriptions) != set(pool) or any(
                not isinstance(text, str) or not text.strip() for text in descriptions.values()
            ):
                raise ValueError(f"Provide a nonempty {axis} description for each candidate: {name}")
            features = encoder.encode([descriptions[key] for key in pool], batch_size=32)
            tables = list(original)
            tables[slot] = dict(zip(pool, features))
            summary = dict(axis=axis, encoder=encoder_name,
                           mean_cosine_to_original=float(cosine_similarity(saved, features).mean()),
                           texts=descriptions)
            yield f"{axis}_{name}", tuple(tables), summary


def ranking(scores, truth):
    """Compare prompts at fixed model and models at fixed prompt."""
    out = {}
    for axis, s, r in (
        ("prompt", scores.transpose(1, 2), truth.transpose(1, 2)),
        ("model", scores, truth),
    ):
        a, b = torch.triu_indices(s.shape[-1], s.shape[-1], offset=1)
        observed = r[..., a] - r[..., b]
        predicted = s[..., a] - s[..., b]
        correct = (observed * predicted > 0).float() + 0.5 * (predicted == 0).float()
        bins = {}
        for label, valid in (
            ("all_non_ties", observed.abs() > 1e-7),
            ("small_gap", (observed.abs() > 1e-7) & (observed.abs() < 0.05)),
            ("large_gap", observed.abs() >= 0.05),
        ):
            n = int(valid.sum())
            bins[label] = dict(pairs=n, accuracy=float(correct[valid].mean()) if n else None)
        out[axis] = bins
    return out


def evaluate(rows, scores, truth):
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite candidate scores")
    metrics = summarize(rows, scores, truth, MODELS, LAM)
    oracle = rewards(truth, LAM).flatten(1).amax(1)
    return dict(metrics=metrics, ranking=ranking(scores, rewards(truth, LAM)),
                mean_regret=mean(float(r) - x["R"] for r, x in zip(oracle, metrics["selections"])))


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    raw = (args.data_root / LOG_DIR / "router_bipartite_qnorm_complete.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require_complete_action_space(rows, PROMPTS, MODELS)
    qids = {r["qid"] for r in rows}
    if len(qids) != len(rows):
        raise ValueError("Duplicate query IDs")
    split = load_or_create_splits(qids, args.split_manifest, args.seed)
    fit, val, test = ([r for r in rows if r["qid"] in ids] for ids in split)
    lo, hi = cost_bounds(fit)
    root = args.data_root / "router"
    original = tuple(load_table(root / f"{name}_embeddings.pt")
                     for name in ("query", "task", "prompt", "model"))
    config_raw = args.descriptions.read_bytes()
    variants = list(description_tables(root, json.loads(config_raw), original, args.encoder_device))
    print(f"Fitting {args.method}, seed {args.seed} on original descriptions", flush=True)
    visible = None
    if args.method == "attention":
        options = SimpleNamespace(device=args.device, seed=args.seed, patience=PATIENCE,
                                  smoke=args.smoke, experiment="attention")
        net, epoch = learned_predictions(
            fit, val, [], original, lo, hi, options, lambdas=(LAM,), return_model=True,
        )
    else:
        nets, epoch, visible = fit_method(args, fit, val, original, lo, hi, device)
        net = nets[0]
    net.eval().requires_grad_(False)

    def evaluate_split(group):
        truth = graph.action_data(group, PROMPTS, MODELS, lo, hi - lo)
        output = {}
        for name, tables, _ in variants:
            if args.method == "joint_gnn":
                scores = graph.evaluate_scores(net, fit, group, PROMPTS, MODELS, tables, visible, device)
            else:
                scores = mlp_score(net, mlp_features(group, MODELS, tables, device))
            output[name] = evaluate(group, scores, truth)
            if name != "original":
                before = output["original"]["metrics"]
                after = output[name]["metrics"]
                output[name]["vs_original"] = paired(after, before, args.seed)
                output[name]["changed_actions"] = sum(
                    (a["prompt"], a["model"]) != (b["prompt"], b["model"])
                    for a, b in zip(before["selections"], after["selections"])
                )
        for axis in AXES:
            rich, structured = f"{axis}_enriched", f"{axis}_structured"
            if rich in output:
                output[rich]["vs_structured"] = paired(
                    output[rich]["metrics"], output[structured]["metrics"], args.seed,
                )
        return output

    return dict(
        protocol="rq4_candidate_descriptions_v1", seed=args.seed, method=args.method,
        lambda_cost=LAM, smoke=args.smoke, device=str(device), best_epoch=epoch,
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        split_manifest_sha256=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        descriptions_sha256=hashlib.sha256(config_raw).hexdigest(),
        original_pack_sha256={axis: hashlib.sha256((root / f"{axis}_embeddings.pt").read_bytes()).hexdigest()
                              for axis in AXES},
        cost_reference=dict(min=lo, max=hi, clipped=False), prompt_order=PROMPTS, model_order=MODELS,
        variants={name: meta for name, _, meta in variants},
        validation=evaluate_split(val), test=evaluate_split(test),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    for name in ("data-root", "split-manifest", "descriptions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.split_manifest.is_file():
        parser.error("Provide an existing split manifest and a new output file")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
