"""Prepare the first RQ4 description manifest from the RQ1 prompt pack."""
import argparse
import json
from pathlib import Path
import re

# Paraphrases preserve the documented suitability and cost claims.
PARAPHRASES = {
    "direct": "Direct Answer is a low-cost strategy. It instructs the model to respond accurately and directly, without explicit reasoning steps, a plan, or a verification pass. It suits simple factual queries, extractive question answering, and straightforward instructions that need only a concise final answer.",
    "cot": "Chain-of-Thought asks the model to reason in successive steps and then state its final answer. This medium-cost strategy is useful for arithmetic, multi-hop reasoning, and questions requiring explicit intermediate inferences. It usually makes outputs longer and increases inference cost.",
    "decompose": "Decomposition, also called Plan-and-Solve, is a high-cost strategy for complex multi-step or compositional queries. The model outlines a short plan or smaller reasoning steps, carries out the solution, and then gives its final answer. This process can substantially increase token usage.",
    "selfcheck": "Self-Check asks the model to produce an initial answer, briefly review it for errors, overlooked assumptions, or inconsistencies, and give a corrected final answer. Verification may improve reliability and adds token cost. Its expected cost is medium-high.",
}

# Template mechanics, audited against configs/prompt_templates.yaml.
DETAILS = {
    "direct": ("Answer format", "The template supplies no named response sections."),
    "cot": ("Answer format", "The template ends with a Final: cue for the answer."),
    "decompose": ("Plan and answer format", "The template requests two to four bullet points and supplies Plan:, Execution:, and Final: cues."),
    "selfcheck": ("Review and answer format", "The template supplies Answer:, Check:, and Final: cues and requests correction if needed."),
}

FIELDS = re.compile(
    r"Prompting strategy: (.+?)\. Description: (.+?) "
    r"Expected cost: (.+?)\. Expected behavior: (.+)"
)


def prepare(original, expected):
    variants = {"paraphrase": {}, "structured": {}, "enriched": {}}
    for prompt in PARAPHRASES:
        if prompt not in original or prompt not in expected:
            raise ValueError(f"Missing original description for {prompt}")
        observed = " ".join(original[prompt].split())
        documented = " ".join(expected[prompt].split())
        if observed != documented:
            raise ValueError(f"Morel description differs from the reviewed source for {prompt}")
        match = FIELDS.fullmatch(observed)
        if not match:
            raise ValueError(f"Unexpected description format for {prompt}")
        name, description, cost, behavior = match.groups()
        structured = "\n".join((
            f"Strategy: {name}",
            f"Description: {description}",
            f"Expected cost: {cost}",
            f"Expected behavior: {behavior}",
        ))
        field, value = DETAILS[prompt]
        variants["paraphrase"][prompt] = PARAPHRASES[prompt]
        variants["structured"][prompt] = structured
        variants["enriched"][prompt] = f"{structured}\n{field}: {value}"
    return {"prompt": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    pack = torch.load(args.data_root / "router/prompt_embeddings.pt",
                      map_location="cpu", weights_only=True)
    texts = pack.get("texts") if isinstance(pack, dict) else None
    if not isinstance(texts, dict):
        parser.error("The original prompt embedding pack does not contain a texts mapping")
    docs = Path(__file__).resolve().parent / "docs/rq2-prompts-and-descriptions.md"
    section = docs.read_text(encoding="utf-8").split("## Prompt strategy descriptions", 1)[1]
    section = section.split("## Task descriptions", 1)[0]
    expected = dict(re.findall(r"^### `([^\n]+)`\s+```text\n(.*?)\n```",
                               section, flags=re.MULTILINE | re.DOTALL))
    try:
        result = prepare(texts, expected)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
