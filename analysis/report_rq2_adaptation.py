"""Replay RQ2 decisions offline against the original interaction log."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

EPS = 1e-7


def read_runs(path):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            return [json.loads(archive.read(n)) for n in archive.namelist()
                    if Path(n).name == "results.json"]
    paths = sorted(path.rglob("results.json")) if path.is_dir() else [path]
    return [json.loads(p.read_bytes()) for p in paths]


def endpoints(run):
    if run["protocol"] == "unseen_6x3_v1":
        for name in ("joint_gnn", "graphrouter_direct"):
            yield name, run["support_contrasts"][name]["zero_support"], run["methods"][name], None
    elif run["protocol"] == "rq2_lite_frozen_calibration_v1":
        yield "lite_calibrated", run["zero_support"], run["eight_support"], None
    else:
        for name, result in run["methods"].items():
            yield name, result["zero_support"], result["eight_support"], result.get("margin")


def replay(run, name, zero, eight, margin, rows):
    lo, hi = (run["cost_reference"][key] for key in ("min", "max"))
    prompts = ["direct"] if name == "graphrouter_direct" else run["prompt_order"]
    actions = [(p, m) for p in prompts for m in run["model_order"]]
    held = set(run["held_out_models"])
    new = [i for i, (_, m) in enumerate(actions) if m in held]
    known = [i for i, (_, m) in enumerate(actions) if m not in held]
    cases = []
    for j, qid in enumerate(run["test_qids"]):
        scores = [[s for p in e["candidate_scores"][j] for s in p] for e in (zero, eight)]
        if any(len(s) != len(actions) or not all(map(math.isfinite, s)) for s in scores):
            raise ValueError(f"Invalid scores: {name}/{qid}")
        table = {(e["prompt"], e["model"]): e for e in rows[qid]["action_edges"]}
        truth = [float(table[a]["performance"]) - run["lambda_cost"] *
                 (float(table[a]["cost_proxy_money"]) - lo) / (hi - lo) for a in actions]
        choice = [max(range(len(actions)), key=s.__getitem__) for s in scores]
        for endpoint, i in zip((zero, eight), choice):
            saved = endpoint["metrics"]["selections"][j]
            if ((saved["qid"], saved["prompt"], saved["model"]) != (qid, *actions[i])
                    or not math.isclose(saved["R"], truth[i], abs_tol=EPS)):
                raise ValueError(f"Replay mismatch: {name}/{qid}")
        incumbent = max(known, key=scores[1].__getitem__)
        challenger = max(new, key=scores[1].__getitem__)
        ko, no = max(truth[i] for i in known), max(truth[i] for i in new)
        r0, r8 = (truth[i] for i in choice)
        cases.append(dict(qid=qid, R0=r0, R8=r8, R6=truth[incumbent],
                          R6_at_zero=truth[max(known, key=scores[0].__getitem__)],
                          uses_new=choice[1] in new, availability_gain=r8-truth[incumbent],
                          support_gain=r8-r0, oracle_uplift=max(0.0, no-ko),
                          capture=choice[1] in new and r8 > ko + EPS,
                          oracle_regret=max(ko, no)-r8,
                          gap=scores[1][challenger]-scores[1][incumbent]))
    curve = []
    if margin is not None:
        # Rejected scores were capped at save time. Replay only stricter gates.
        for extra in (0.0, 0.01, 0.02, 0.05, 0.10, 0.20):
            accepted = [c for c in cases if c["uses_new"] and c["gap"] > extra]
            curve.append(dict(margin=margin+extra, coverage=len(accepted)/len(cases),
                              gain=sum(c["availability_gain"] for c in accepted)/len(cases)))
    return dict(summary=summarize(cases), by_query=cases, stricter_gate_curve=curve)


def summarize(cases):
    switches = [c["availability_gain"] for c in cases if c["uses_new"]]
    return dict(
        **{k: mean(c[k] for c in cases) for k in ("R0", "R8", "R6", "R6_at_zero",
            "availability_gain", "support_gain", "oracle_uplift", "oracle_regret")},
        new_selections=len(switches), opportunities=sum(c["oracle_uplift"] > EPS for c in cases),
        captures=sum(c["capture"] for c in cases), beneficial=sum(x > EPS for x in switches),
        harmful=sum(x < -EPS for x in switches), tied=sum(abs(x) <= EPS for x in switches),
        positive_contribution=sum(max(0, x) for x in switches)/len(cases),
        negative_contribution=sum(min(0, x) for x in switches)/len(cases),
    )


def conditional_intervals(folds):
    # Resample the same query position across folds to preserve dependence.
    rng = random.Random(1)
    intervals = {}
    for metric in ("availability_gain", "support_gain"):
        values = [mean(c[metric] for c in group) for group in
                  zip(*(fold["by_query"] for fold in folds.values()))]
        draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
        intervals[metric] = [draws[49], draws[1949]]
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interaction-log", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--lambda-cost", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.interaction_log.read_bytes()
    dataset_hash = hashlib.sha256(raw).hexdigest()
    rows = {}
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            if row["qid"] in rows:
                raise ValueError("Duplicate query in interaction log")
            rows[row["qid"]] = row

    matched, report = {}, {}
    for path in args.results:
        for run in read_runs(path):
            lam, fold = run["lambda_cost"], run["fold"]
            if args.lambda_cost is not None and lam != args.lambda_cost:
                continue
            if run["dataset_sha256"] != dataset_hash:
                raise ValueError(f"Interaction log hash mismatch: {path}")
            keys = ("seed", "smoke", "split_manifest_sha256", "train_qids", "validation_qids",
                    "support_qids", "test_qids", "seen_models", "held_out_models",
                    "model_order", "prompt_order", "cost_reference")
            contract = tuple(run[k] for k in keys)
            if matched.setdefault(fold, contract) != contract:
                raise ValueError(f"Incompatible protocol: {fold}")
            for name, zero, eight, margin in endpoints(run):
                folds = report.setdefault(str(lam), {}).setdefault(name, {"folds": {}})["folds"]
                if fold in folds:
                    raise ValueError(f"Duplicate result: {lam}/{name}/{fold}")
                folds[fold] = replay(run, name, zero, eight, margin, rows)
    if not report:
        raise ValueError("No matching results")
    for lam, methods in report.items():
        for name, m in methods.items():
            folds = m["folds"]
            qids = {tuple(c["qid"] for c in f["by_query"]) for f in folds.values()}
            if len(qids) != 1:
                raise ValueError("Aggregate requires the same test queries per fold")
            a = m["aggregate"] = summarize([c for f in folds.values() for c in f["by_query"]])
            m["conditional_query_bootstrap_95_ci"] = conditional_intervals(folds)
            if "B" in folds and len(folds) > 1:
                m["without_fold_B"] = summarize(
                    [c for key, f in folds.items() if key != "B" for c in f["by_query"]]
                )
            print(f"{lam} {name:25} R(8)={a['R8']:.5f} "
                  f"availability={a['availability_gain']:+.5f} support={a['support_gain']:+.5f} "
                  f"folds={','.join(sorted(folds))}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dict(dataset_sha256=dataset_hash, regimes=report), file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
