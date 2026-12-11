"""Build the model-only RQ4 description manifest from the RQ1 embedding pack."""
import argparse
import json
from pathlib import Path
import re

PARAPHRASES = {
    "mistral-7b": "This small, instruction-tuned 7B general-purpose model is relatively inexpensive. It suits brief instruction following, factual QA, and light reasoning, though larger models may be more reliable on demanding multi-step problems.",
    "qwen2.5-7b": "This compact general-purpose model in the Qwen2.5 family is instruction-tuned and cost-efficient. For a 7B model, it often performs well on mathematics, multilingual text, instruction following, and structured reasoning.",
    "llama3.1-8b": "An instruction-tuned 8B Llama 3.1 model for general use. It offers low to moderate cost for general QA, summarization-style answers, and instruction following, with less capacity than larger models.",
    "qwen2.5-14b": "A medium-sized instruction-tuned member of Qwen2.5. When 7B models are insufficient, it offers a quality–cost compromise for mathematical reasoning, QA, and general instruction following.",
    "yi-34b": "A general-purpose 34B model designed for chat. It offers greater capability at higher cost than compact 7B and 14B models and targets tougher instructions, reasoning, and QA that benefit from stronger language understanding.",
    "codellama-34b": "This instruction-tuned 34B model specializes in generating and reasoning about code. It can handle programming prompts well, with potentially weaker suitability for unrelated factual QA, mathematical word problems, or instruction following.",
    "mixtral-8x7b": "An instruction-tuned sparse mixture with eight 7B experts. It offers higher capacity than small dense models and can perform well on reasoning, QA, and instruction following with efficient sparse activation.",
    "llama3.1-70b": "A large instruction-tuned Llama 3.1 model with 70B parameters. Compared with smaller Llama models, it is expected to handle complex reasoning, multi-hop QA, and instructions better at substantially higher inference cost.",
    "qwen2.5-72b": "A large instruction-tuned Qwen2.5 model with 72B parameters. It offers high quality at high cost for demanding reasoning, math, QA, and instruction following when smaller models may fall short.",
}

BLOCK = re.compile(r"^### `([^\n]+)`\s+Model identifier: `([^`]+)`\.\s+```text\n(.*?)\n```",
                   re.MULTILINE | re.DOTALL)
FIELDS = re.compile(r"Language model: (.+?)\. Family: (.+?)\. Size: (.+?)\. Description: (.+)")


def prepare(original, docs):
    section = docs.split("## LLM descriptions", 1)[1].split("## Reproducibility", 1)[0]
    documented = {key: (checkpoint, text) for key, checkpoint, text in BLOCK.findall(section)}
    if set(documented) != set(PARAPHRASES):
        raise ValueError("Expected nine documented model descriptions")

    variants = {"paraphrase": {}, "structured": {}, "enriched": {}}
    for key, (checkpoint, text) in documented.items():
        reference = " ".join(text.split())
        observed = original.get(key)
        if not isinstance(observed, str) or " ".join(observed.split()) != reference:
            raise ValueError(f"Original embedding-pack text differs from the documented text for {key}")
        match = FIELDS.fullmatch(reference)
        if not match:
            raise ValueError(f"Unexpected description format for {key}")
        name, family, size, description = match.groups()
        structured = f"Model: {name}\nFamily: {family}\nSize: {size}\nDescription: {description}"
        variants["paraphrase"][key] = (
            f"{name} belongs to the {family} family and has size {size}. {PARAPHRASES[key]}"
        )
        variants["structured"][key] = structured
        variants["enriched"][key] = f"{structured}\nHugging Face checkpoint: {checkpoint}"
    return {"model": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    pack = torch.load(args.data_root / "router/model_embeddings.pt",
                      map_location="cpu", weights_only=True)
    texts = pack.get("texts") if isinstance(pack, dict) else None
    if not isinstance(texts, dict):
        parser.error("The original model embedding pack must include a texts mapping")
    docs = Path(__file__).resolve().parent / "docs/rq2-prompts-and-descriptions.md"
    try:
        result = prepare(texts, docs.read_text(encoding="utf-8"))
    except (ValueError, IndexError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
