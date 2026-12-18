"""Audit model-description transfer on RQ5 folds and known-only validation."""
import argparse
import csv
import json
from pathlib import Path
import re

import torch

from inspect_rq5_transfer import transfer_matrices
from prepare_rq4_model_descriptions import FIELDS
from router import graphrouter_joint as joint
from router.data_validation import require_complete_action_space
from router.splits import load_or_create_splits
from run_rq2_lite_calibrated import DATASET
from run_unseen_6x3 import FOLDS, SEED, SUPPORT_SIZE
from scripts.build_node_description_embeddings import TextEmbedder
from train_router_support_graph import MODELS, PROMPTS, load_table, select_support, vector


def descriptions(texts):
    families, anonymous = {}, {}
    aliases = r"\b(?:Qwen\s*2\.5|Llama\s*3\.1|Llama|CodeLlama|Mistral(?:AI)?|Mixtral|Yi|Meta|01-ai)\b"
    for model in MODELS:
        match = FIELDS.fullmatch(" ".join(texts[model].split()))
        if match is None:
            raise ValueError(f"Unexpected original description for {model}")
        _, family, size, details = match.groups()
        families[model] = family
        details = re.sub(r"\s+from the (?:Qwen2\.5|Llama 3\.1) family", "", details,
                         flags=re.IGNORECASE)
        details = re.sub(aliases, "models", details, flags=re.IGNORECASE)
        if re.search(aliases, size, flags=re.IGNORECASE):
            raise ValueError(f"Family identifier in size field for {model}")
        anonymous[model] = f"Model size: {size}. Description: {details}"
    return families, anonymous


def matrices(source, target, original, anonymous, families):
    result = {}
    for name, embeddings in (("original", original), ("anonymous", anonymous)):
        cosine, weights = transfer_matrices(
            [embeddings[m] for m in source], [embeddings[m] for m in target],
            len(source), 0.2,
        )
        result[f"{name}_cosine"] = cosine
        result[f"{name}_weights"] = weights
    columns = []
    for model in target:
        same = [families[m] == families[model] for m in source]
        columns.append([hit / sum(same) for hit in same] if any(same)
                       else [1 / len(source)] * len(source))
    result["family_weights"] = list(zip(*columns))
    result["uniform_weights"] = [[1 / len(source)] * len(target) for _ in source]
    return result


def diagnostic(truth, seen, original, anonymous, families):
    rows = []
    pairs = torch.triu_indices(len(PROMPTS), len(PROMPTS), offset=1)
    for index, model in enumerate(seen):
        indices = [i for i in range(len(seen)) if i != index]
        source = [seen[i] for i in indices]
        available = truth[:, :, indices]
        target = truth[:, :, index]
        for name, weights in matrices(source, [model], original, anonymous, families).items():
            if not name.endswith("_weights"):
                continue
            model_weights = truth.new_tensor(weights).reshape(1, 1, len(source), 1)
            predicted = (available * model_weights).sum(dim=2)
            for metric, actual, scores in (
                ("P", target[..., 0], predicted[..., 0]),
                ("R", target[..., 0] - 0.5 * target[..., 1],
                 predicted[..., 0] - 0.5 * predicted[..., 1]),
            ):
                delta = actual[:, pairs[0]] - actual[:, pairs[1]]
                estimate = scores[:, pairs[0]] - scores[:, pairs[1]]
                valid = delta.abs() > 1e-8
                picked = actual.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)
                correct = (delta.sign() == estimate.sign()) & valid
                tied = (estimate.abs() <= 1e-8) & valid
                rows.append(dict(model=model, method=name, metric=metric,
                                 pairs=int(valid.sum()),
                                 credit=float((correct & ~tied).sum()) + 0.5 * int(tied.sum()),
                                 mean_selected=float(picked.mean()),
                                 mean_regret=float((actual.max(dim=1).values - picked).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder-device", default="cpu")
    args = parser.parse_args()
    root = args.data_root / "router"
    path = root / "model_embeddings.pt"
    pack = torch.load(path, map_location="cpu", weights_only=True)
    families, texts = descriptions(pack["texts"])
    table = load_table(path)
    saved = torch.stack([vector(table, m, MODELS) for m in MODELS])
    metadata = json.loads((root / "node_description_embedding_metadata.json").read_text())
    name = metadata["encoder"]
    backend = "hash" if name.startswith("deterministic_hash_") else metadata.get("backend", "sentence_transformers")
    encoder = TextEmbedder(backend, name, args.encoder_device, saved.shape[1])
    rebuilt = encoder.encode([pack["texts"][m] for m in MODELS], batch_size=32).cpu()
    if saved.shape != rebuilt.shape or not torch.allclose(saved, rebuilt.to(saved), atol=1e-4, rtol=2e-3):
        raise ValueError("Cannot reproduce original embeddings with the recorded encoder")
    original = dict(zip(MODELS, saved.tolist()))
    features = encoder.encode([texts[m] for m in MODELS], batch_size=32)
    anonymous = dict(zip(MODELS, features.tolist()))

    if not args.split_manifest.is_file():
        parser.error("Provide the original split manifest")
    data = [json.loads(line) for line in (args.data_root / DATASET).read_text().splitlines() if line.strip()]
    require_complete_action_space(data, PROMPTS, MODELS)
    train, val, _ = load_or_create_splits({row["qid"] for row in data}, args.split_manifest, SEED)
    fit_ids = train - select_support(train, SUPPORT_SIZE, SEED)
    fit = [row for row in data if row["qid"] in fit_ids]
    validation = [row for row in data if row["qid"] in val]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(encoder=name, anonymous_texts=texts, families=families, folds={})
    for fold, held in FOLDS.items():
        seen = [model for model in MODELS if model not in held]
        for key, matrix in matrices(seen, held, original, anonymous, families).items():
            path = args.output_dir / f"fold_{fold}_{key}.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source_model", *held])
                writer.writerows([model, *row] for model, row in zip(seen, matrix))
        lo, hi = joint.cost_reference(fit, seen)
        truth = joint.action_data(validation, PROMPTS, seen, lo, hi - lo).double()
        report["folds"][fold] = diagnostic(truth, seen, original, anonymous, families)
        print(f"Fold {fold}: wrote matrices and scored six pseudo-held models")
    (args.output_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
