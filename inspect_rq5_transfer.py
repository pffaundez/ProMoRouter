"""Inspect the 6-by-3 cosine similarity and transfer weights for RQ5."""
import argparse
import csv
import math
from pathlib import Path


def transfer_matrices(source, target, neighbors, temperature):
    def unit(embedding):
        norm = math.hypot(*embedding)
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Expected finite, nonzero model embeddings")
        return [value / norm for value in embedding]

    source, target = list(map(unit, source)), list(map(unit, target))
    cosine = [
        [math.fsum(a * b for a, b in zip(left, right, strict=True))
         for right in target]
        for left in source
    ]
    weights = [[0.0] * len(target) for _ in source]
    for column, scores in enumerate(zip(*cosine)):
        selected = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:neighbors]
        peak = scores[selected[0]]
        values = [math.exp((scores[row] - peak) / temperature) for row in selected]
        total = math.fsum(values)
        for row, value in zip(selected, values):
            weights[row][column] = value / total
    return cosine, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    if not 1 <= args.neighbors <= 6:
        parser.error("--neighbors must be between 1 and 6")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive")

    from run_unseen_6x3 import FOLDS
    from train_router_support_graph import MODELS, load_table, vector

    table = load_table(args.data_root / "router" / "model_embeddings.pt")
    embeddings = {name: vector(table, name, MODELS).tolist() for name in MODELS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold, held in FOLDS.items():
        seen = [name for name in MODELS if name not in held]
        cosine, weights = transfer_matrices(
            [embeddings[name] for name in seen], [embeddings[name] for name in held],
            args.neighbors, args.temperature,
        )
        print(f"\nFold {fold}: neighbors={args.neighbors}, temperature={args.temperature}")
        for kind, matrix in (("cosine", cosine), ("weights", weights)):
            path = args.output_dir / f"fold_{fold}_{kind}.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source_model", *held])
                writer.writerows([name, *row] for name, row in zip(seen, matrix))
            print(f"\n{kind} — {path}")
            print(f"{'source_model':20}" + "".join(f"{name:>18}" for name in held))
            for name, row in zip(seen, matrix):
                print(f"{name:20}" + "".join(f"{value:18.4f}" for value in row))


if __name__ == "__main__":
    main()
