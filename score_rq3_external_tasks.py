"""Evaluate logged generations for the actions requested by the RQ3 router."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean

FINAL_OPTION = re.compile(r"(?:Final(?: answer)?\s*:\s*)?(?:\(([A-E])\)|([A-E])[.)]?)",
                          re.IGNORECASE)


def option(response):
    lines = response.strip().splitlines()
    if not lines:
        return None
    match = FINAL_OPTION.fullmatch(lines[-1].strip())
    return (match[1] or match[2]).upper() if match else None


def key(row):
    return row["qid"], row["prompt"], row["model"]


def evaluate(routes, answers, generations):
    if routes.get("protocol") != "rq3_external_routes_v1":
        raise ValueError("Expected output from --route-queries")
    requested = {key(row) for row in routes["requests"]}
    available = {}
    for row in generations:
        action = key(row)
        if action in available:
            raise ValueError(f"Duplicate outcome for {action}")
        available[action] = row
    if missing := requested - available.keys():
        raise ValueError(f"Missing {len(missing)} selected actions, including {min(missing)}")
    if set(answers) != {qid for qid, _, _ in requested}:
        raise ValueError("Answer keys do not match routed queries")

    lam = routes["lambda_cost"]
    lo, hi = (routes["cost_reference"][k] for k in ("min", "max"))
    if not all(map(math.isfinite, (lo, hi))) or hi <= lo:
        raise ValueError("Invalid source cost reference")
    by_task = {}
    for method, decisions in routes["selections"].items():
        tasks = {}
        for choice in decisions:
            row = available[key(choice)]
            cost = float(row["cost_proxy_money"])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"Invalid cost for {key(choice)}")
            selected = option(row["response"])
            p = float(selected == answers[choice["qid"]])
            c = (cost - lo) / (hi - lo)
            tasks.setdefault(choice["task"], []).append((p, c, p - lam * c, selected is None))
        for task, values in tasks.items():
            p, c, reward, invalid = zip(*values)
            by_task.setdefault(task, {})[method] = dict(
                queries=len(values), P=mean(p), C=mean(c), R=mean(reward),
                unparsed_answers=sum(invalid),
            )
    return dict(protocol="rq3_external_scores_v1", seed=routes["seed"],
                lambda_cost=lam, cost_reference=routes["cost_reference"],
                queries_sha256=routes["queries_sha256"], by_task=by_task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("routes", "answers", "generations", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with args.generations.open(encoding="utf-8") as file:
        result = evaluate(json.loads(args.routes.read_bytes()),
                          json.loads(args.answers.read_bytes()),
                          (json.loads(line) for line in file if line.strip()))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
