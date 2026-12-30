"""Recover GSM8K and HotpotQA references by matching logged Direct questions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import string

DATASETS = {"gsm8k": ("openai/gsm8k", "main"), "hotpotqa": ("hotpotqa/hotpot_qa", "distractor")}
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
FINAL = re.compile(r"(?im)^\s*(?:final(?: answer)?)\s*:\s*")
PUNCTUATION = str.maketrans("", "", string.punctuation)


def canonical(text):
    return " ".join(text.split())


def tokens(text):
    cleaned = text.lower().translate(PUNCTUATION)
    return re.sub(r"\b(a|an|the)\b", " ", cleaned).split()


def score(task, response, gold):
    if task == "gsm8k":
        prediction = NUMBER.findall(response.replace(",", ""))
        reference = NUMBER.findall(gold.rsplit("####", 1)[-1].replace(",", ""))
        return float(bool(prediction and reference and prediction[-1] == reference[-1]))
    pred, target = tokens(response), tokens(gold)
    if pred != target and (pred in (["yes"], ["no"], ["noanswer"])
                           or target in (["yes"], ["no"], ["noanswer"])):
        return 0.0
    overlap = sum((Counter(pred) & Counter(target)).values())
    return 2 * overlap / (len(pred) + len(target)) if overlap else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")

    from datasets import load_dataset

    raw = args.log.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    questions = defaultdict(set)
    for row in rows:
        if row["task"] in DATASETS and row["prompt"] == "direct":
            questions[row["task"], row["qid"]].add(canonical(row["user_text"]))
    references = {}
    diagnostics = {}
    for task, (repo, config) in DATASETS.items():
        data = load_dataset(repo, config, split="train")
        index = defaultdict(set)
        for example in data:
            index[canonical(example["question"])].add(example["answer"])
        unmatched, ambiguous = [], []
        for (row_task, qid), texts in sorted(questions.items()):
            if row_task != task:
                continue
            if len(texts) != 1:
                ambiguous.append(qid)
                continue
            text = next(iter(texts))
            candidates = index.get(text, set())
            if not candidates:
                unmatched.append(qid)
            elif len(candidates) != 1:
                ambiguous.append(qid)
            else:
                references[qid] = dict(task=task, question=text, answer=next(iter(candidates)))
        diagnostics[task] = dict(repo=repo, config=config, split="train",
                                 dataset_fingerprint=getattr(data, "_fingerprint", None),
                                 unmatched=unmatched, ambiguous=ambiguous,
                                 matched=sum(x["task"] == task for x in references.values()))

    statistics = defaultdict(Counter)
    examples = []
    example_counts = Counter()
    for row in rows:
        qid = row["qid"]
        observed = (row.get("performance") or {}).get("primary")
        response = row.get("response")
        if qid not in references or row.get("failed") or observed is None or not isinstance(response, str):
            continue
        task, prompt = row["task"], row["prompt"]
        gold = references[qid]["answer"]
        markers = list(FINAL.finditer(response))
        final = response[markers[-1].end():] if markers else response
        raw_score = score(task, response, gold)
        final_score = score(task, final, gold)
        summary = statistics[f"{task}/{prompt}"]
        summary["rows"] += 1
        summary["raw_agrees"] += abs(raw_score - observed) < 1e-6
        summary["final_agrees"] += abs(final_score - observed) < 1e-6
        summary["final_marker"] += bool(markers)
        summary["final_differs_from_raw"] += abs(final_score - raw_score) >= 1e-6
        key = (task, prompt)
        if observed <= 0.1 and example_counts[key] < 5:
            examples.append(dict(qid=qid, task=task, prompt=prompt, model=row["model"],
                                 response=response, logged_P=observed, raw_P=raw_score,
                                 final_P=final_score))
            example_counts[key] += 1

    result = dict(log_sha256=hashlib.sha256(raw).hexdigest(),
                  match_rule="exact question after whitespace normalization; unique gold text",
                  score_variants="diagnostic candidates, not a reconstruction of the original scorer",
                  diagnostics=diagnostics, references=references,
                  agreement_by_prompt=dict(statistics), low_scoring_examples=examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    for task, report in diagnostics.items():
        print(task, "matched", report["matched"], "unmatched", len(report["unmatched"]),
              "ambiguous", len(report["ambiguous"]))
    print(args.output)


if __name__ == "__main__":
    main()
