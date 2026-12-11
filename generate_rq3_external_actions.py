"""Generate and log only the prompt–model actions selected for RQ3."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path

import yaml

from analysis.add_query_normalized_lambda_rewards import MODEL_PRICES, get_token_cost_proxy

ROOT = Path(__file__).resolve().parent


def action(row):
    return row["qid"], row["prompt"], row["model"]


def load_requests(raw, models, templates):
    routes = json.loads(raw)
    if routes.get("protocol") != "rq3_external_routes_v1":
        raise ValueError("Expected output from run_rq1_external_tasks.py --route-queries")
    requests = routes["requests"]
    keys = {action(row) for row in requests}
    selected = {action(row) for rows in routes["selections"].values() for row in rows}
    if not keys or len(keys) != len(requests) or keys != selected:
        raise ValueError("Requests must cover the selected actions exactly once")
    for row in requests:
        if (row["model"] not in models or row["model"] not in MODEL_PRICES
                or row["prompt"] not in routes["prompt_order"]
                or row["prompt"] not in templates or not row["query_text"].strip()):
            raise ValueError(f"Unknown or incomplete request: {action(row)}")
    return requests


def render(tokenizer, template, query):
    prompt = template.format(subquery=query, context_block="")
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        )
    return tokenizer.encode(prompt)


def generate(args, rows, models, templates, provenance):
    import vllm

    manifest = dict(provenance, vllm_version=vllm.__version__, model=args.model,
                    hf_id=models[args.model]["hf_id"], max_new_tokens=args.max_new_tokens,
                    tensor_parallel_size=args.tensor_parallel_size,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    temperature=0.0, seed=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+", encoding="utf-8") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        seen = set()
        expected = {action(row) for row in rows}
        for line in file:
            record = json.loads(line)
            key = action(record)
            if record["generation"] != manifest or key not in expected or key in seen:
                raise ValueError(f"Existing output is incompatible at {key}")
            seen.add(key)
        pending = [row for row in rows if action(row) not in seen]
        print(f"{args.model}: {len(seen)} complete, {len(pending)} pending", flush=True)
        if not pending:
            return

        llm = vllm.LLM(model=manifest["hf_id"], tensor_parallel_size=args.tensor_parallel_size,
                       gpu_memory_utilization=args.gpu_memory_utilization,
                       max_model_len=4096, seed=0)
        tokenizer = llm.get_tokenizer()
        sampling = vllm.SamplingParams(temperature=0, max_tokens=args.max_new_tokens)
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            inputs = [{"prompt_token_ids": render(tokenizer, templates[row["prompt"]], row["query_text"])}
                      for row in batch]
            if any(len(x["prompt_token_ids"]) + args.max_new_tokens > 4096 for x in inputs):
                raise ValueError("A request exceeds the configured context window")
            outputs = llm.generate(inputs, sampling, use_tqdm=False)
            if len(outputs) != len(batch):
                raise RuntimeError("vLLM returned an incomplete batch")
            for row, output in zip(batch, outputs):
                completion = output.outputs[0]
                cost = dict(tokens_in=len(output.prompt_token_ids), tokens_out=len(completion.token_ids))
                record = {k: row[k] for k in ("qid", "task", "prompt", "model")}
                record.update(response=completion.text, cost=cost, finish_reason=completion.finish_reason,
                              generation=manifest)
                record["cost_proxy_money"] = get_token_cost_proxy(record)
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{args.model}: {min(start + len(batch), len(pending))}/{len(pending)} new", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Limit to this many actions for a separate smoke log")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    models_raw = (ROOT / "configs/model_descriptions.json").read_bytes()
    templates_raw = (ROOT / "configs/prompt_templates.yaml").read_bytes()
    raw = args.routes.read_bytes()
    models = json.loads(models_raw)
    templates = yaml.safe_load(templates_raw)["templates"]
    rows = load_requests(raw, models, templates)
    if args.model is not None:
        rows = [row for row in rows if row["model"] == args.model]
    if not rows or min(args.batch_size, args.tensor_parallel_size, args.max_new_tokens) < 1:
        parser.error("Choose a selected model and positive generation limits")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    if args.dry_run:
        print(json.dumps(dict(Counter(row["model"] for row in rows)), indent=2))
        return
    if args.model is None or args.output is None:
        parser.error("Generation requires --model and --output")
    generate(args, rows, models, templates, dict(
        routes_sha256=hashlib.sha256(raw).hexdigest(),
        templates_sha256=hashlib.sha256(templates_raw).hexdigest(),
        model_config_sha256=hashlib.sha256(models_raw).hexdigest(),
        prices=MODEL_PRICES[args.model],
    ))


if __name__ == "__main__":
    main()
