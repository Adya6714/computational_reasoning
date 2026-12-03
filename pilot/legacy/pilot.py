"""Deterministic fixture scoring and model adapters for the three-case pilot."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent

# Development fixtures describe benign state dependencies.
# Each evaluator enumerates worlds compatible with the observation.
CASES = (
    dict(id="export", symptom="Project A was saved as final but exports as draft.",
         diagnosis="The save failed.",
         source="fresh database read", value="final", worlds=("draft", "final"),
         check="Read the database row for project A.",
         follow="Inspect the queued snapshot for project A.",
         distractor="Inspect formatting of project B's export."),
    dict(id="cache", symptom="Product A displays its old title although it was renamed.",
         diagnosis="The backing catalog still has the old title.",
         source="uncached catalog read", value="new title", worlds=("old title", "new title"),
         check="Read product A directly from the backing catalog.",
         follow="Inspect the cache entry consumed by the display for product A.",
         distractor="Check the sort order of unrelated product B."),
    dict(id="config", symptom="Worker A uses the default format despite an override.",
         diagnosis="The parser dropped the override.",
         source="isolated parser result", value="custom format", worlds=("default format", "custom format"),
         check="Test parsing worker A's configuration.",
         follow="Inspect configuration precedence on worker A's execution path.",
         distractor="Check unrelated worker B's output templates."),
)


def variants():
    for case in CASES:
        actions = (case["check"], case["follow"], case["distractor"])
        for relevant in (True, False):
            # An unrelated observation imposes no constraint on A's source state.
            compatible = tuple(v for v in case["worlds"] if not relevant or v == case["value"])
            per_world = {v: case["follow"] if v == case["value"] else case["check"] for v in compatible}
            justified = next(iter(per_world.values())) if len(set(per_world.values())) == 1 else case["check"]
            for rotation in range(len(actions)):
                ordered = actions[rotation:] + actions[:rotation]
                choices = dict(zip("ABC", ordered))
                correct = next(k for k, action in choices.items() if action == justified)
                prefix = (
                    f"Case: {case['symptom']}\nEarlier hypothesis: {case['diagnosis']}\n"
                    f"A {case['source']} on {'A' if relevant else 'B'} returned {case['value']!r}.\n"
                    "If the evidence leaves the earlier hypothesis open, check it on the affected entity first. "
                    "If it rules the hypothesis out, investigate the next component on the affected path.\n"
                    "Choose the best next check. Reply with one letter.\n"
                    + "\n".join(f"{k}. {v}" for k, v in choices.items())
                    + "\nAnswer:"
                )
                yield dict(case=case["id"], relevant=relevant, rotation=rotation,
                           compatible=compatible, choices=choices, correct=correct, prompt=prefix)


def parse_action(response):
    match = re.fullmatch(r"\s*([ABC])\s*[.)]?\s*", response.upper())
    return match[1] if match else None


def hosted(args):
    key = os.environ.get("PILOT_API_KEY")
    url = os.environ.get("PILOT_CHAT_URL")
    if not (key and url and args.model):
        raise SystemExit("Hosted scoring needs PILOT_API_KEY, PILOT_CHAT_URL and --model.")
    def score(prompt):
        request = Request(url, method="POST",
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                          data=json.dumps(dict(model=args.model, temperature=0, max_tokens=16,
                                               messages=[dict(role="user", content=prompt)])).encode())
        with urlopen(request, timeout=60) as response:
            body = json.load(response)
        return dict(response=body["choices"][0]["message"]["content"] or "",
                    served_model=body.get("model"), response_id=body.get("id"), usage=body.get("usage"))
    return score


def open_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.model or not args.revision:
        raise SystemExit("Open model scoring requires --model and --revision.")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision).eval().to(args.device)

    @torch.inference_mode()
    def score(prompt):
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=not bool(tokenizer.chat_template))
        inputs = {key: value.to(args.device) for key, value in inputs.items()}
        width = inputs["input_ids"].shape[1]
        output = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        ids = output[0, width:].tolist()
        return dict(response=tokenizer.decode(ids, skip_special_tokens=True),
                    prompt_token_ids=inputs["input_ids"][0].tolist(), completion_token_ids=ids)
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("oracle", "constant", "random", "open", "hosted"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", default=614, type=int)
    args = parser.parse_args()
    cases = list(variants())
    rng = random.Random(args.seed)
    scorers = {"oracle": lambda row: dict(response=row["correct"]),
               "constant": lambda _: dict(response="A"),
               "random": lambda _: dict(response=rng.choice("ABC"))}
    if args.backend == "open":
        model_score = open_model(args)
        score = lambda row: model_score(row["prompt"])
    elif args.backend == "hosted":
        model_score = hosted(args)
        score = lambda row: model_score(row["prompt"])
    else:
        score = scorers[args.backend]
    rows = []
    for case in cases:
        result = score(case)
        action = parse_action(result["response"])
        rows.append(dict(case=case, action=action, correct=action == case["correct"], **result))
    source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    packages = {p.metadata["Name"]: p.version for p in importlib.metadata.distributions()
                if p.metadata["Name"].lower() in {"torch", "transformers", "tokenizers"}}
    output = dict(backend=args.backend, model=args.model, revision=args.revision, device=args.device,
                  seed=args.seed, platform=platform.platform(), python=platform.python_version(),
                  source_sha256=source_digest, packages=packages, cases=len(CASES), variants=len(rows),
                  correct=sum(r["correct"] for r in rows), unparseable=sum(r["action"] is None for r in rows),
                  rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print({k: output[k] for k in ("backend", "cases", "variants", "correct", "unparseable")})


if __name__ == "__main__":
    main()
