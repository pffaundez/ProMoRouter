"""Generate and log only the prompt–model actions selected for RQ3."""
import argparse
from collections import Counter
from collections.abc import Mapping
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
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        )
    else:
        encoded = tokenizer.encode(prompt)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    if not encoded or any(not isinstance(token, int) for token in encoded):
        raise ValueError("Expected token IDs for one rendered query")
    return list(encoded)


def transformers_backend(hf_id, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype="auto", device_map="auto",
    ).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise ValueError(f"No padding or EOS token for {hf_id}")
    embeddings = model.get_input_embeddings()
    device = embeddings.weight.device
    if device.type == "meta":
        # Accelerate materializes offloaded embeddings on the execution device.
        execution_device = getattr(getattr(embeddings, "_hf_hook", None), "execution_device", None)
        if execution_device is None:
            execution_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(execution_device)

    @torch.inference_mode()
    def predict(inputs):
        width = max(map(len, inputs))
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in inputs], device=device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in inputs],
                            device=device)
        results = model.generate(
            input_ids=ids, attention_mask=mask, do_sample=False,
            num_beams=1, max_new_tokens=max_new_tokens, pad_token_id=pad,
            return_dict_in_generate=False,
        )
        for prompt, tokens in zip(inputs, results[:, width:].tolist(), strict=True):
            for i, token in enumerate(tokens):
                if token in eos_ids:
                    tokens = tokens[:i + 1]
                    break
            reason = "stop" if tokens and tokens[-1] in eos_ids else "length"
            yield tokenizer.decode(tokens, skip_special_tokens=True), len(prompt), len(tokens), reason

    return tokenizer, predict


def generate(args, rows, models, templates, provenance):
    if args.backend == "vllm":
        import vllm
        backend_settings = dict(vllm_version=vllm.__version__,
                                tensor_parallel_size=args.tensor_parallel_size,
                                gpu_memory_utilization=args.gpu_memory_utilization)
    else:
        import torch
        import transformers
        backend_settings = dict(backend="transformers", transformers_version=transformers.__version__,
                                torch_version=str(torch.__version__), batch_size=args.batch_size)

    manifest = dict(provenance, **backend_settings, model=args.model,
                    hf_id=models[args.model]["hf_id"], max_new_tokens=args.max_new_tokens,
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

        if args.backend == "transformers":
            tokenizer, predict = transformers_backend(manifest["hf_id"], args.max_new_tokens)
        else:
            llm = vllm.LLM(model=manifest["hf_id"], tensor_parallel_size=args.tensor_parallel_size,
                           gpu_memory_utilization=args.gpu_memory_utilization,
                           max_model_len=4096, seed=0)
            tokenizer = llm.get_tokenizer()
            sampling = vllm.SamplingParams(temperature=0, max_tokens=args.max_new_tokens)

            def predict(inputs):
                requests = [{"prompt_token_ids": ids} for ids in inputs]
                for output in llm.generate(requests, sampling, use_tqdm=False):
                    completion = output.outputs[0]
                    yield (completion.text, len(output.prompt_token_ids),
                           len(completion.token_ids), completion.finish_reason)

        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            inputs = [render(tokenizer, templates[row["prompt"]], row["query_text"]) for row in batch]
            if any(len(ids) + args.max_new_tokens > 4096 for ids in inputs):
                raise ValueError("A request exceeds the configured context window")
            predictions = list(predict(inputs))
            if len(predictions) != len(batch):
                raise RuntimeError("Generation returned an incomplete batch")
            for row, (response, tokens_in, tokens_out, finish_reason) in zip(batch, predictions):
                cost = dict(tokens_in=tokens_in, tokens_out=tokens_out)
                record = {k: row[k] for k in ("qid", "task", "prompt", "model")}
                record.update(response=response, cost=cost, finish_reason=finish_reason,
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
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="Limit to this many actions for a separate smoke log")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 8 if args.backend == "transformers" else 128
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
