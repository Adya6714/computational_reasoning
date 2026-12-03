# Computational Reasoning pilot

This is a development harness for benign software state tracking. Three hand-authored decision fixtures exercise source relevance, entity binding and downstream diagnosis. They are illustrative scenarios. The final benchmark is a curated, revision-pinned subset of public [SWE-Bench Pro](https://proceedings.mlr.press/v306/deng26f.html) with independently verified next-action labels. Benchmark scores require real issues and runnable grading. Keep the three fixtures out of the final evaluation.

## Model decisions and execution order

1. Use EleutherAI Pythia-70M-deduped at revision `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` for the CPU smoke test. Pin dependencies. Use greedy decoding and preserve the raw token IDs. Weak competence is expected and limits interpretation.
2. Use the same frozen cases for a hosted open-weight Qwen3-4B pilot. Pin the Hugging Face commit hash in the deployment. A chat endpoint can measure behavior. Host that same revision in a PyTorch worker for activation access and export the model, tokenizer and environment metadata.
3. Retain Qwen3-4B for the final primary study if it passes clean-execution, action-parseability, event-yield and time gates. Select a separately pretrained family using development data for replication. Freeze checkpoints and decoding before the held-out runs. Closed APIs, if later added, support behavioral comparison.

```bash
python pilot.py oracle --out results/oracle-new.json
python pilot.py constant --out results/constant-new.json
python pilot.py random --seed 614 --out results/random-new.json
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python pilot.py open --model EleutherAI/pythia-70m-deduped \
    --revision e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
    --device cpu --out results/pythia.json
# Set PILOT_CHAT_URL to the complete chat-completions endpoint and
# PILOT_API_KEY using the host's secret manager.
python pilot.py hosted --model Qwen/Qwen3-4B --out results/qwen-hosted.json
```

For the hosted check, verify that the served model matches the deployed revision. The adapter targets chat-completions endpoints accepting temperature and max_tokens. The record stores the served model name and response ID. Set the Qwen chat template to non-thinking mode on the server for this deliberately short letter task. The hosted stage requires authorized credentials and quota. Output files use exclusive creation to protect previous results.

## Three questions and the oracle

| Case | Observed symptom | Relevant observation justifies | Identical observation from B justifies |
|---|---|---|---|
| Export | A saved as final exports a draft | Inspect A's queued snapshot | Verify the database row for A |
| Cache | A displays the old title after renaming | Inspect A's consumed cache entry | Verify the backing catalog for A |
| Configuration | Worker A uses its default format | Inspect precedence on A's execution path | Test parsing A's config |

Each base question has two observations and three label rotations, for eighteen prompts. The fixture evaluator enumerates source states compatible with the observation under the stated decision rule. It checks affected state first when unresolved. Synthetic world enumeration is an instrument check. Real issue admission requires independent execution as described below. Strict scoring counts missing and ambiguous output as unparseable and incorrect while preserving the full text. One prediction per format is exploratory. The unit is the base case.

## Reproducible evidence for the final study

Use a fixed issue revision, tool transcript, and observable decision boundary. Execute two candidate worlds with different affected-component states. Verify that both reproduce the observed symptom and that the diagnostic tool observation distinguishes them. For a negative control, find the same observation about an unrelated dependency. Accept equivalent justified actions. Require two independent readers to adjudicate ambiguous actions using only visible information. Reserve future reports, resolution and hidden tests for grading. Restrict fixtures to ordinary functional defects and exclude vulnerability reproductions. Group all variants by source issue when splitting development and confirmation.

### Competing explanations

| Explanation | Comparison | Expected discriminating evidence |
|---|---|---|
| Answer position drives behavior | Rotate all three labels; compare always-A | Action identity stays stable across rotations |
| A recent log wins regardless of meaning | Match log value and position across affected and unrelated entities | Action follows the relevant dependency |
| Lexical overlap or project naming drives behavior | Swap and rename entity IDs, balance wording, hold out templates | Effect follows the entity's role |
| Intervention injects the answer | Use same-state donors requiring a different downstream action | Recipient composes the donated evidence with its own program |
| Intervention perturbs output generically | Self patch, unrelated sites and several norm-matched random draws | Targeted signed contrast exceeds the prespecified controls and reverses with donor direction |
| A probe tracks generic confidence | Compare frozen source score with a matched generic probe, visible trace and earlier token probabilities | Additional held-out predictive value after an observed wrong diagnosis |
| A result depends on one seed, issue or model | Cluster by issue, hold out families, independently replicate; pair training runs by initialization | Direction and uncertainty survive independent units |

### Mechanistic protocol for the GPU worker

- Validate exact replay and hook output on known copy, update and redundant routes. Measure self-patch parity within a predeclared numerical tolerance for the chosen dtype. Use deterministic algorithms where available and record any nondeterministic kernels.
- Before analyzing held-out issues, choose corruption pairs, candidate sites, intervention direction, the primary action contrast and a minimum meaningful effect. The primary statistic is the signed change in target-versus-rival action log odds, differenced between matched relevant and irrelevant decisions. Record probability effects and freely generated actions. Score complete actions with a fixed terminal boundary. Single-letter prompts in this pilot measure prompt-following behavior.
- Capture the baseline and donors once per checkpoint and tokenized prefix. Use aligned intervention sites. Run donor reversal, sham, irrelevant and random effects on the same base cases. Match perturbation norm to the targeted activation displacement. Do not select seeds or layers on the held-out results. Allocate confirmatory compute after measuring variance, eligible-event yield and inference cost.
- For natural trajectory prediction, freeze a prefix-only score before observing the next action. Compare log loss against same-cutoff baselines. Publish exclusions and confidence intervals clustered by issue and family. For training claims, retain paired seeds as independent training units. Measure new errors as well as successes for repair.
- Store the issue revision, environment digest, prompt and token IDs, model/tokenizer commits, seed, packages, device and precision, outputs, timing, hook locations, cached tensor hashes and candidate action scores. Cached records support regrading and probe fitting. New interventions, branches and checkpoints need new model passes.

The behavioral adapters are implemented here. Model hooks, real issue environments, trajectory collection, and final statistical analyses are the next engineering milestones. The earlier Pythia arithmetic run used a different protocol and cannot stand in for this smoke test.

## Evidence behind the design

- Zhang and Nanda show how metric and corruption choices can change activation patching conclusions. Hence frozen contrasts, matched corruptions and free-action reporting. [ICLR 2024](https://arxiv.org/abs/2309.16042)
- Geiger et al. study causal abstractions via interchange interventions. Hence an explicit competing computation and donor/recipient predictions. [Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997)
- Biderman et al. describe Pythia as a suite for controlled training and scaling analysis. Hence the pinned CPU checkpoint as an instrument check. [ICML 2023](https://arxiv.org/abs/2304.01373)
- TrajDebug already traces coding-agent errors. Our confirmatory question concerns prospective prediction from an independently established dependency-specific causal measurement. [EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.437/)

## Run status

Oracle 18/18, always-A 6/18, seed-614 random 10/18. Replaying the random run produced a byte-identical file. This seed's score is one draw; uniform random selection has expected accuracy 1/3. These checks validate scoring and provenance across three clustered development items. The workspace lacked PyTorch and Transformers, and the checkpoint network request timed out. No model output has been substituted for those pending runs.
