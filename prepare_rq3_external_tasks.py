"""Prepare the two frozen-router RQ3 evaluation sets and their embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BBH_URL = (
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/"
    "bbh/logical_deduction_five_objects.json"
)
MMLU_REVISION = "fbe3e0e126ff71e5be08477d51d7482acc708062"
MMLU_TEST_FILE = "professional_law/test/0000.parquet"
ENCODER = "intfloat/e5-large-v2"
FINAL_INSTRUCTION = "End your response with the letter of the selected option on its own line."


def make_queries(bbh, mmlu):
    rows = []
    for i, example in enumerate(bbh):
        target = example["target"]
        if target not in ("(A)", "(B)", "(C)", "(D)", "(E)"):
            raise ValueError(f"Unexpected BBH gold option at row {i}")
        rows.append(dict(qid=f"rq3-bbh-{i:04d}", task="bbh_logical_deduction",
                         query_text=example["input"], answer=target[1]))
    for i, example in enumerate(mmlu):
        choices = example["choices"]
        answer = example["answer"]
        if len(choices) != 4 or answer not in range(4):
            raise ValueError(f"Unexpected MMLU row {i}")
        options = "\n".join(f"({letter}) {choice}" for letter, choice in zip("ABCD", choices))
        rows.append(dict(qid=f"rq3-mmlu-law-{i:04d}", task="mmlu_professional_law",
                         query_text=f"{example['question']}\n\nOptions:\n{options}",
                         answer="ABCD"[answer]))
    if {r["task"] for r in rows} != {"bbh_logical_deduction", "mmlu_professional_law"}:
        raise ValueError("Both evaluation sets must be nonempty")
    for row in rows:
        row["query_text"] = f"{row['query_text'].rstrip()}\n\n{FINAL_INSTRUCTION}"
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    parser.add_argument("--bbh-json", type=Path, help="Reuse an archived BBH input snapshot")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    import torch

    if args.bbh_json:
        bbh_raw = args.bbh_json.read_bytes()
    else:
        with urlopen(BBH_URL, timeout=60) as response:
            bbh_raw = response.read()
    mmlu_path = hf_hub_download(
        repo_id="cais/mmlu", repo_type="dataset", revision=MMLU_REVISION,
        filename=MMLU_TEST_FILE,
    )
    mmlu = load_dataset("parquet", data_files={"test": mmlu_path}, split="test")
    rows = make_queries(json.loads(bbh_raw)["examples"], mmlu)
    encoder = SentenceTransformer(ENCODER, device=args.device)
    vectors = encoder.encode([r["query_text"] for r in rows], convert_to_tensor=True,
                             normalize_embeddings=True, show_progress_bar=True)
    public = [{k: row[k] for k in ("qid", "task", "query_text")} for row in rows]
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in public).encode()
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "bbh_snapshot.json").write_bytes(bbh_raw)
    (args.output_dir / "queries.jsonl").write_bytes(raw)
    (args.output_dir / "answers.json").write_text(
        json.dumps({r["qid"]: r["answer"] for r in rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save({r["qid"]: v.cpu() for r, v in zip(rows, vectors)},
               args.output_dir / "query_embeddings.pt")
    manifest = dict(bbh_source=BBH_URL, bbh_sha256=hashlib.sha256(bbh_raw).hexdigest(),
                    mmlu_revision=MMLU_REVISION, mmlu_test_file=MMLU_TEST_FILE,
                    queries_sha256=hashlib.sha256(raw).hexdigest(),
                    encoder=ENCODER, normalize_embeddings=True,
                    counts={t: sum(r["task"] == t for r in rows) for t in sorted({r["task"] for r in rows})})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest["counts"])


if __name__ == "__main__":
    main()
