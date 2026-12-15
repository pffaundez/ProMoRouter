"""Sample shared external queries for the RQ3 pilot without rerouting."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routes", "answers", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    raw = args.routes.read_bytes()
    routes = json.loads(raw)
    answers = json.loads(args.answers.read_bytes())
    if routes.get("protocol") != "rq3_external_routes_v1":
        parser.error("Expected external RQ3 routes")
    by_task = defaultdict(set)
    for row in routes["requests"]:
        by_task[row["task"]].add(row["qid"])
    if len(by_task) != 2 or any(len(ids) < 100 for ids in by_task.values()):
        parser.error("Expected two tasks with at least 100 queries each")
    rng = random.Random(2026)
    chosen = {task: sorted(rng.sample(sorted(ids), 100))
              for task, ids in sorted(by_task.items())}
    keep = {qid for ids in chosen.values() for qid in ids}
    selections = {name: [r for r in rows if r["qid"] in keep]
                  for name, rows in routes["selections"].items()}
    if any(len(rows) != len(keep) or {r["qid"] for r in rows} != keep
           for rows in selections.values()):
        parser.error("Every method must cover the same pilot queries exactly once")
    requests = [r for r in routes["requests"] if r["qid"] in keep]
    pilot_answers = {qid: answers[qid] for qid in sorted(keep)}
    metadata = dict(sample_seed=2026, queries_per_task=100, query_ids=chosen,
                    source_routes_sha256=hashlib.sha256(raw).hexdigest(),
                    actions_by_model=dict(Counter(r["model"] for r in requests)))
    routes.update(requests=requests, selections=selections, pilot=metadata)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in (("routes_seed1.json", routes), ("answers.json", pilot_answers)):
        (args.output_dir / name).write_text(json.dumps(data, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    print(f"{len(keep)} queries, {len(requests)} unique actions")
    print(json.dumps(metadata["actions_by_model"], indent=2))


if __name__ == "__main__":
    main()
