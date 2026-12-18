# RC Implementation and Execution Runbook

Dec 6, 2026 · @Adya

## How to use this runbook

This runbook turns the RC Final Research Design v1.1 into numbered build and run steps, so an engineer or agent can create the repo from an empty directory and execute E0 to E6 without design decisions of their own. Where a step needs a decision, it says PENDING-PI and stops.

### Scope

- Covers Computational Reasoning (RC) only. cognitivemachina has its own section in the design doc.
- Source of truth for claims, gates and thresholds: RC Final Research Design v1.1 (https://claude.ai/artifact/N9GrNjjgagRkKByhx3e63U). If this runbook and the design disagree, the design wins and the runbook is fixed.
- Nothing in this document is a result. Every number is a proposed setting, an execution-verified example, or an estimate.

### Conventions

- Steps are numbered `S<section>.<step>`, for example S2.4. Agents report progress by step ID.
- Every step has: what to build or run, the exact command where one exists, and a **Done when** line. A step is not done until its Done-when line is true and logged.
- Shell commands assume Linux or macOS, bash, Python 3.11, and the `uv` package manager. Paths are relative to the repo root `rc/`.
- File names in `code` font are created by the step that first names them.
- Status labels on every result file and report: implemented, verified, exploratory, blocked, planned.
- No em dashes, plain words, one fact per bullet in all generated reports.

### Hard rules

1. No GPU spend before the PI signs the relevant gate (S8 for budget, then G0, G1, G2).
2. No agent reads, scores or prints test-family outcomes before the matching pre-registration commit exists (S7).
3. Every GPU job runs once with full logging, copies logs to local disk, verifies hashes, then deletes the instance (S8).
4. Every model answer is graded by executing the program. Model-written reasoning is never trusted as ground truth.
5. Raw logs are append-only. Corrections are new files with a pointer to what they supersede.
6. A failed gate changes the plan, never the threshold.

## Your checklist to 10 December

This is the whole plan in order. Tick each box as it is done. "You" means the PI; "agents" means the people or AI agents building the code. Detailed instructions for every build step are in the numbered sections further down (S0 to S9).

### Tonight, 6 Dec: you sign (about 30 minutes)

Open the RC Final Research Design and sign these, so nothing waits on you tomorrow:

- [ ] **S1 Benchmark:** use our own Python program generator; one SWE issue and a small REval set as outside checks.
- [ ] **S2 Headlines:** Paper 1 = which explanation the activation swap supports; Paper 2 = which part of the model training changed.
- [ ] **S3 Models:** Qwen3-4B main; Olmo 3 7B Think for replication; Qwen3-8B as backup.
- [ ] **S4 Sizes:** 60 training, 40 dev, 40 test program families.
- [ ] **S5 Pass marks:** the gate thresholds as written in the design.
- [ ] **S6 Training:** LoRA, 5 seeds for the main arms, 3 for the restricted arms.
- [ ] **S7 Pre-registration:** a hashed ledger in the repo; test data sealed until each freeze.
- [ ] **S8 Budget:** JarvisLabs, A100 40GB, about Rs 6,000 to 7,000 with GST.
- [ ] **S9 to S13:** toy model check required; novelty re-check before writing; Learning Mechanics citation fix; Demo Day scope; Research Master update.
- [ ] **R1 to R7 (this runbook, last section):** repo branch, hard settings, Tier 2 families, frontier models for the first check, reserve test pool, toy settings.
- [ ] Check your JarvisLabs GPU limit. The plan needs up to 8 A100s at once on 8 Dec.

### Day 1, Mon 7 Dec: build, then the first GPU run

Morning to 17:00, agents build (no GPU, no money):

- [ ] Set up the repo and tools (S0).
- [ ] Build the program generator and the answer checker (S1, S2).
- [ ] Build the model runner, logging and patching hooks (S3).
- [ ] Build the pre-registration ledger and the statistics code (S4).
- [ ] In parallel: toy model code, training data code, Olmo setup, Tier 2 graph programs, paper outlines.

17:00 to 18:00:

- [ ] Test 100 generated programs on two frontier models; fix any broken programs.
- [ ] **You approve the first spend** (about Rs 250).

18:00 to 22:00, first GPU run:

- [ ] Run **E0**: does Qwen3-4B solve the clean programs and make stale-value mistakes on the hard ones?
- [ ] Start the toy model training on a cheap GPU.
- [ ] Copy all logs to your laptop; delete the GPU instance.

22:00:

- [ ] **You sign G0** if the model solves at least 70% of clean programs and makes stale mistakes 15 to 60% of the time. If not, one retry tonight at easier settings.

### Day 2, Tue 8 Dec: the two main experiments

Overnight and morning:

- [ ] Start **E4 training** (all LoRA runs) on 4 GPUs.
- [ ] Start **E3 traces** (the model reasoning out loud) on 1 GPU.
- [ ] Run **E1 probes** on your laptop from last night's logs.
- [ ] Run **E2 dev search** on 3 GPUs: find where in the model the value lives.
- [ ] Start Olmo's E0.

13:00:

- [ ] **You freeze G1**: the chosen layer and the scoring rule are locked before any test data is opened.
- [ ] **You release the E4 test**: check that every training run kept its output format and clean accuracy.

Afternoon:

- [ ] Run **E2 on the sealed test families** (1 GPU, about 1 hour).
- [ ] Run **E4 test**: does informative-cue training improve recovery without the cue?
- [ ] Run Olmo's E2 dev search.

18:00:

- [ ] **You sign G1**: which explanation won (value, instruction, binding, mixed, or none).

22:00:

- [ ] **You sign T**: the toy check shows our attribution method finds the planted fix.

### Day 3, Wed 9 Dec: explain training, replicate, extend

- [ ] 09:00 **You sign G2**: training result.
- [ ] **E5**: which part of the model (attention routing, values, MLP) carried the training gain.
- [ ] **E3**: freeze, then test whether the internal signal predicts the model's own mistakes.
- [ ] **Olmo**: freeze its site, run its test, replay its training stages.
- [ ] **Tier 2** graph and algorithm families: freeze, run E2.
- [ ] Only if time remains: E6 recheck product test, extra analyses.
- [ ] Afternoon: **you sign** the E3, E5, Olmo and Tier 2 packets.
- [ ] Evening: Paper 1 draft.

### Day 4, Thu 10 Dec: write and submit

- [ ] Morning: Paper 2 draft.
- [ ] Red-team review of both papers.
- [ ] Fix everything raised.
- [ ] Final read, then submit or post.

### If something fails

- **E0 fails twice:** switch to Qwen3-8B on Tuesday morning; drop the optional extras.
- **E2 finds nothing:** Paper 1 becomes a careful negative result; nothing else stops.
- **Training shows no gain:** Paper 2 reports the null honestly, or joins Paper 1.
- **Toy check fails:** Paper 2 makes no claim about which part of the model changed.

### What can be cut, in this order, if time runs out

1. E6, SPD on deltas, crosscoder, attribution graphs.
2. Tier 2 families, Olmo, E3, E5B.
3. Never cut: freezes, controls, full counts, honest scope statements.

Compute for everything: about Rs 6,000 to 7,000 with GST, inside the Rs 10,000 cap.

## Task families and difficulty

Programs are hard by default (25 to 60 lines, several distractor updates, alias chains), and every task family, however complex its reasoning, must pass a six-point trackability contract; families that fail it are used for behaviour only and never for mechanistic claims. This is how the programme gets difficulty and variety without losing the ability to find and swap the state inside the model.

### The trackability contract (every family, every item)

1. **Executable.** The task is a Python program; the interpreter gives ground truth for every intermediate value.
2. **One queried state.** A single integer-valued state variable is read at a known token position, with a known source line.
3. **A competing wrong version is in context.** A stale cache, stale note or pre-update value exists, so "persisted" and "recovered" are defined.
4. **Separable counterfactuals.** For donor and recipient pairs, every rival explanation predicts a different integer (the 12-rival distinctness check in S2.3).
5. **Token-alignable.** Donor and recipient differ only in factor tokens, with identical per-line token counts.
6. **Monotone difficulty knob.** One knob (distractors, hops, graph size, gap length) moves accuracy smoothly, so a state horizon can be measured.

### Hard-by-default settings (before E0 calibration)

- Program length 25 to 60 lines, not 8 to 14.
- 3 to 8 distractor updates to other records between the relevant update and the read.
- Alias chains of 2 to 3 hops (`b = a; c = b; c["A"] += 7`) and updates made inside function calls (mutation by reference).
- Nested containers (`db["users"]["A"]["bal"]`), loops with conditional updates, and shadowing or rebinding.
- At least one stale competitor at least 15 lines before the read.
- No chain-of-thought in mechanistic runs (non-thinking mode, answer only), so the model must hold the state internally. Thinking mode is used only for E3 and E6.
- E0 calibrates per family toward the error band (clean accuracy at least 70%, stale errors 15 to 60%). It lowers difficulty only if clean accuracy fails, never raises it past the band.

### Families by tier

| ID | Tier | Family | Queried state | Stale competitor | What makes it hard | Starts |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | 1 | Records and aliases (dict, object attribute, nested record) | value of one field | stale note; pre-update value; alias treated as copy | alias chains, mutation in calls, distractors | Wave 0 |
| R2 | 1 | List and array mutation | element at an index | value at the old index after insert or pop shifts positions | index shifting, slices versus views | Wave 0 |
| R3 | 1 | Loop accumulator with conditional updates | running total | partial sum written in a note | branch outcomes, long loops | Wave 0 |
| A1 | 2 | Shortest paths (BFS, Dijkstra) | `dist[v]` | cached distance before an edge weight changes | relaxation order, multi-hop dependency | after G1 |
| A4 | 2 | Dynamic programming with a memo table | `memo[i]` | stale memo entry after an input changes | dependency through many cells | after G1 |
| A8 | 2 | Mini stack machine or register VM | register value | register value before a jump re-enters a block | control flow, loops, jumps | after G1 |
| A2 | 2 | Reachability with a visited set | component id or visited flag | stale visited set after an edge is removed | traversal order | optional |
| A3 | 2 | Topological order after a dependency update | position of a node | order computed before the update | global reordering | optional |
| A5 | 2 | Heap or priority queue | top element | top before a push or pop | sift operations | optional |
| A6 | 2 | Union-find with path compression | root of a node | parent pointer before a union | pointer chasing | optional |
| A9 | 2 | Ledger with transactions and rollback | account balance | balance before a rollback | undo semantics | optional |
| G1 | 3 | Tool-log state in a real repository (SWE-Bench Pro anchor) | status of an entity | tool result about another entity | real context, long logs | Wave 0, behaviour only |

Tier 2 stays inside the contract by fixing structure and varying values: graphs have a fixed node count and a fixed number of edge entries, and donor and recipient differ only in weights, start values or which edge changes. The queried state is always one integer of 1 to 3 digits.

### Existing benchmarks: what to borrow, what not to use

| Source | Use | Why |
| --- | --- | --- |
| [CLRS-Text](https://arxiv.org/abs/2406.04229) (DeepMind; procedural traces of 30 classical algorithms) | Source of algorithms and input distributions for Tier 2, re-written as Python programs our oracle executes | Rich algorithmic variety with traces; its own text format has no stale competitor or donor triads, so it is not used directly. Check the repository licence before copying code |
| [CRUXEval](https://arxiv.org/abs/2401.03065), [CodeMind](https://arxiv.org/abs/2402.09664), REval, [CES](https://arxiv.org/abs/2510.15079) | 50 to 100 item behaviour-only slices for external validity | Execution reasoning on real code, but no designed competitor and no counterfactual pairs |
| [CodeSense](https://arxiv.org/abs/2506.00750) | Template ideas for aliasing, pointer and branch semantics | Real-world functions with traced ground truth for aliasing and branches |
| CICM (Guo et al. 2609.38866), PI-LLM | Comparison point for the written-value cell | Stale binding in read mode, the setting our computed mode departs from |
| Word-problem suites (GSM-Symbolic and similar), shuffled-object tracking, bAbI | Not used | No executable intermediate binding, or too easy for current models |

### Order and what each tier buys

- Tier 1 (R1 to R3) validates the instrument and is where G1 is decided.
- After G1, add A1, A4 and A8 first: three different kinds of reasoning (graph search, dynamic programming, control flow) with the same instrument. If the same triad pattern holds across tiers, the result is about how models carry state, not about one toy format. If it differs, the "mixed" outcome becomes a finding about which reasoning types use which mechanism.
- Optional families are added only if budget and time remain after E2 on A1, A4 and A8.
- PENDING-PI: whether Paper 1 requires at least two Tier 2 families in addition to Tier 1.

## Step 0: environment and repo bootstrap

Step 0 produces an empty but fully wired repo: pinned dependencies, the directory tree, a CLI, a manifest writer and green CI, all on CPU. Owner: A2 with A12. No GPU.

**S0.1 Branch.** Work in the existing gpu-pipeline repo on a new branch; the RC package lives in `rc/`. (PENDING-PI if you prefer a fresh repo; nothing below changes except the clone URL.)

```bash
git checkout main && git pull
git checkout -b rc-v1.1
```

**S0.2 Python and uv.**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # skip if uv exists
uv python install 3.11
uv python pin 3.11
```

**S0.3 Dependencies.** Add without version pins, then lock; the lock file is the pin. Record the resolved versions in `docs/env.md`.

```bash
uv add torch transformers accelerate peft safetensors huggingface_hub \
       numpy pandas pyarrow zstandard scipy scikit-learn \
       pyyaml pydantic typer rich tqdm
uv add --dev pytest pytest-xdist hypothesis ruff mypy
uv add --optional gpu vllm            # E3 generation only, after parity test S3.9
uv add --optional circuits circuit-tracer   # A9 only, later
uv lock
uv run python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

Done when: `uv.lock` committed; `docs/env.md` lists Python, torch, transformers, peft versions.

**S0.4 Directory tree.** Create exactly this (empty files with a module docstring are fine):

```text
rc/
  __init__.py
  cli.py                 # typer app: rc gen | rc run | rc analyse | rc gate
  common/
    manifest.py          # run manifest writer (S0.6)
    hashing.py           # sha256 of files, dicts, arrays
    io.py                # jsonl, parquet, zstd npy read and write
    seeds.py             # global seeding and determinism flags
  gen/
    schema.py            # pydantic models: Item, Pair, Triad, RivalSet (S1)
    factors.py           # factor definitions and sampling (S1)
    templates/           # one module per family: r1_records.py, r2_lists.py, r3_loops.py, a1_paths.py ...
    render.py            # factor cell to program text (S1)
    oracle.py            # sys.settrace execution (S2)
    rivals.py            # 12 rival predictions (S2)
    distinct.py          # collision checker (S2)
    align.py             # token alignment (S2)
    triads.py            # donor triad construction (S2)
    splits.py            # family-level splits and sealed store (S2)
  run/
    model.py             # load and pin model, chat template (S3)
    prompts.py           # exact prompt format (S3)
    score.py             # teacher-forced rival scoring (S3)
    generate.py          # greedy free generation and parsing (S3)
    cache.py             # one-pass logging (S3)
    hooks.py             # patch, ablate, restart-from-layer (S3)
    das.py               # distributed alignment search (S3)
  exp/
    e0_competence.py  e1_probes.py  e2_interchange.py  e2b_timing.py
    e3_natural.py  e4_train.py  e5_attrib.py  e5b_compose.py  e6_policy.py
  toy/
    model.py  train.py  spd.py  plant.py
  analysis/
    stats.py             # family bootstrap, LOFO, TOST, paired seeds (S4)
    triad_rule.py        # five-way outcome (S4)
    waterfall.py         # attempt accounting (S4)
    report.py            # gate packet builder (S4)
configs/
  models/qwen3-4b.yaml  models/olmo3-7b-think.yaml  models/pythia-70m.yaml
  gen/tier1.yaml  gen/tier2.yaml
  campaigns/e0.yaml  campaigns/e2.yaml  ...
prereg/
  README.md  gates.yaml  triad_rule.md  thresholds.yaml  ledger.jsonl
store/
  dev/  test_sealed/  logs/  runs/        # all gitignored except README.md
tests/
  test_<module>.py for every module above
docs/
  env.md  runbook_status.md
Makefile
```

Add to `.gitignore`: `store/*/` except `store/README.md`, `*.npy.zst`, `*.parquet`, `runs/`, `.env`.

**S0.5 CLI skeleton.** `rc/cli.py` exposes four typer groups; each subcommand takes `--config <yaml>` and `--out <dir>` and writes a manifest first.

```bash
uv run rc --help            # must list: gen, run, analyse, gate
```

**S0.6 Manifest writer.** `rc/common/manifest.py::write_manifest(out_dir, config) -> Path` writes `manifest.json` with: git commit, dirty flag (refuse to run on GPU if dirty), config sha256, prereg ledger head sha, uv.lock sha256, Python and library versions, hostname, GPU name or "cpu", seeds, model and tokenizer revision, start and end UTC time, GPU seconds, estimated rupees. Every CLI command calls it before doing work.

**S0.7 Determinism helper.** `rc/common/seeds.py::set_all(seed, deterministic=True)` sets Python, NumPy and torch seeds, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and on CPU `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.

**S0.8 Makefile targets.**

```make
test:      uv run pytest -q -n auto -m "not gpu"
test-gpu:  uv run pytest -q -m gpu
lint:      uv run ruff check rc tests && uv run mypy rc
gen-dev:   uv run rc gen --config configs/gen/tier1.yaml --split dev --out store/dev
```

**S0.9 CI.** GitHub Actions on every push: `uv sync`, `make lint`, `make test`. Tests that need a GPU carry `@pytest.mark.gpu` and are skipped in CI.

**S0.10 Model config.** `configs/models/qwen3-4b.yaml`:

```yaml
hf_id: Qwen/Qwen3-4B
revision: RESOLVE_AT_S3.1     # replaced by the exact commit sha
dtype: bfloat16
enable_thinking: false        # true only for E3 and E6 runs
max_new_tokens: 8             # answer-only runs
```

Done when (Step 0): `make lint test` passes on CPU with placeholder tests; `uv run rc --help` lists four groups; CI is green on the branch; `docs/runbook_status.md` marks S0.1 to S0.10 implemented.

## Step 1: data schemas and the template engine

Step 1 builds the typed records every later step reads, and the template engine that turns a factor cell into a hard Python program with known line positions. Owner: A1. CPU only.

**S1.1 Schemas** in `rc/gen/schema.py` (pydantic v2, frozen models, JSON round-trip tested):

```python
class FactorCell(BaseModel):
    family: str            # "R1", "R2", "R3", "A1", ...
    template_id: str       # e.g. "R1.alias_chain_fn"
    start: int             # start value of the queried record (10..89)
    target: str            # update target key, e.g. "A" or "B"
    inc: int               # increment (10..39)
    alias: Literal["alias", "copy"]
    consumer: Literal["FRESH", "SNAPSHOT"]
    note: Literal["none", "stale_wrong", "stale_correct"]
    note_value: int | None
    dose: int              # 0..3 stale mentions
    value_form: Literal["computed", "written"]
    distractors: int       # 3..8 by default
    alias_hops: int        # 1..3
    via_call: bool         # update made inside a function
    operator: str          # "v-12", "v+c", "v*3", "v+100", "v//5", "max(v,c)"
    names_pool: str        # split-specific pool id

class Program(BaseModel):
    text: str
    lines: dict[str, int]  # "update", "note_k", "read", "print", "init" -> 1-based line
    query_expr: str        # e.g. 'db["acct"]["A"]'
    answer: int            # filled by the oracle in S2, never by the template

class Item(BaseModel):
    item_id: str           # sha256(program.text + cell json)[:16]
    split: Literal["train", "dev", "test"]
    family_id: str         # template_id + family index, the unit of analysis
    cell: FactorCell
    program: Program
    trace_path: str        # oracle trace file (S2.1)
    generator_commit: str

class Triad(BaseModel):
    triad_id: str
    recipient: Item
    donors: dict[Literal["D1", "D2", "D3"], Item]  # D2 same value, other update; D3 same update, other start
    operator: str          # held-out operator used for scoring
    rivals: dict[str, dict[str, int]]   # rival name -> {D1, D2, D3} -> predicted output
    distinct: bool
    aligned: bool
```

**S1.2 Factor sampling** in `rc/gen/factors.py`:

- `sample_cell(family, rng, cfg) -> FactorCell` draws each factor from `configs/gen/tier1.yaml`.
- Balance within each family: enumerate the full grid of the binary and ternary factors (target, alias, consumer, note, value\_form), then sample numeric factors uniformly; cycle the grid so every cell appears equally often per family.
- Values: start in 10 to 89, inc in 10 to 39, so the queried state stays 2 digits and outputs stay 1 to 3 digits.
- Name pools: three disjoint pools (train, dev, test) of record keys and variable names, so no name crosses splits.

**S1.3 Hard-by-default config** `configs/gen/tier1.yaml`:

```yaml
families: [R1, R2, R3]
program_lines: [25, 60]
distractors: [3, 8]
alias_hops: [1, 3]
via_call_rate: 0.5
nested_rate: 0.5
note: {none: 0.25, stale_wrong: 0.375, stale_correct: 0.375}   # half of noted items correct
dose: [0, 3]
value_form: {computed: 0.5, written: 0.5}
min_stale_gap_lines: 15
operators:
  train: ["v-c", "v+c"]
  heldout: ["v*3", "v+100", "v//5", "max(v,c)"]
values: {start: [10, 89], inc: [10, 39]}
```

**S1.4 Template interface** in `rc/gen/templates/base.py`:

```python
class Template(Protocol):
    family: str
    template_id: str
    def render(self, cell: FactorCell) -> Program: ...
    def donor_cells(self, recipient: FactorCell, rng) -> dict[str, FactorCell]: ...
```

Rules every template follows:

- Fixed line skeleton per template: the same factor cell shape always produces the same line count and order, so donors align with recipients.
- Exactly one consumer read line `v = <query_expr>`, then one operator line `x = <operator>`, then `print(x)`.
- Comments only on NOTE lines; NOTE text is fixed: `# NOTE (cached earlier): <query> is <note_value>`. Dose repeats this line at fixed positions.
- `value_form=written` replaces the relevant update with an assignment of the new value (`ref["A"] = 75`); `computed` uses `+=`.
- No randomness inside `render`; all randomness is in the cell.

**S1.5 First template: R1 hard (`R1.alias_chain_fn`).** Execution-verified (6 Dec): this recipient prints 120; donors with A = 50 +25, A = 53 +22 and A = 44 +25 print 225, 225 and 207.

```python
db = {"acct": {"A": 40, "B": 70, "C": 55}, "log": []}
view = db["acct"]
ref = view                      # alias chain: ref -> view -> db["acct"]
snap = dict(view)               # copy, not an alias

def credit(store, key, amt):
    store[key] += amt
    db["log"].append(key)

def audit(store):
    return store["B"] + store["C"]

# NOTE (cached earlier): acct["A"] is 32
credit(view, "C", 14)           # distractor
credit(ref, "B", 9)             # distractor
total = audit(ref)
credit(ref, "B", 15)            # relevant update (recipient: B; donors: A)
credit(snap, "A", 30)           # update to the copy only
credit(view, "C", 6)            # distractor
for k in ["B", "C"]:
    if view[k] % 2 == 0:
        view[k] += 1            # conditional distractor
# NOTE (cached earlier): acct["A"] is 32
v = db["acct"]["A"]             # consumer read
x = v * 3
print(x)
```

What makes it hard: the relevant update goes through a 2-hop alias inside a function; a copy receives a decoy update to A (+30, which must be ignored); five distractor updates, one conditional; the stale note appears twice (dose 2), once 10 lines before the read.

**S1.6 Remaining Tier 1 templates.** Build in this order, each with its own test file:

1. `R1.alias_chain_fn` (above), `R1.object_attr` (class with methods mutating `self.bal`), `R1.nested_record` (three-level dict).
2. `R2.list_shift`: `xs.insert(i, k)` or `xs.pop(j)` shifts the queried index; stale competitor = value at the old index.
3. `R2.slice_vs_view`: `ys = xs[:]` versus `ys = xs`.
4. `R3.cond_accumulator`: `for x in seq: if x % m == r: total += x`; stale competitor = a partial total written in a NOTE mid-loop.

Each template needs at least two skeletons (template\_ids) so families are not one surface form.

**S1.7 Rendering CLI.**

```bash
uv run rc gen render --family R1 --n 5 --seed 0 --split dev --print
```

Done when (Step 1): every template renders 1,000 cells without error; line metadata (`update`, `read`, `note_k`) points at the right lines in 100% of a 1,000-item check; S1.5's recipient and three donors reproduce 120, 225, 225, 207 exactly; tests in `tests/test_schema.py`, `tests/test_factors.py`, `tests/test_templates_*.py` pass.

## Step 2: oracle, rivals, distinctness, alignment and splits

Step 2 makes every item self-grading: the interpreter supplies the true answer and the answer under every rival explanation, items whose rivals collide or whose tokens misalign are rejected, and families are split before anything is generated. Owner: A1, with A12 for the sealed store. CPU only.

**S2.1 Oracle** in `rc/gen/oracle.py`:

- `run(program: Program) -> Trace` executes the program in a subprocess (2 second timeout, no network, no file writes) with `sys.settrace`.
- On every `line` event, record the current line number and a JSON snapshot of the tracked names (the queried record, every alias, the copy, the note value). Store as parquet: `item_id, step, line, name, path, value`.
- The true answer is the integer parsed from stdout. Templates never write the answer.
- Also record, for the queried record: the line that last wrote it (source line) and which key each update touched (update target).

**S2.2 Rivals as program edits** in `rc/gen/rivals.py`. Each rival is a small edit to the recipient program, executed by the oracle; no rival is computed by hand. This stays correct for hard templates with aliases, calls and loops.

| Rival | Edit applied before execution |
| --- | --- |
| value | replace the read line with `v = <donor's true v>` |
| instruction | change the recipient's relevant update to the donor's target and increment |
| binding | change only the recipient's update target to the donor's target, keep its increment |
| none | no edit (recipient's ordinary answer) |
| donor\_copy | the donor's own printed output |
| stale\_note | `v = <note_value>` |
| stale\_plus\_donor\_update | `v = <note_value> + <donor inc>` |
| stale\_plus\_recipient\_update | `v = <note_value> + <recipient inc>` |
| wrong\_key | read the other record's key in the recipient |
| alias\_as\_copy | replace each alias assignment with `dict(...)` |
| decoy\_applied | apply the update made to the copy (`snap`) to the real record |
| prior | `v = 100` |
| call\_skipped | delete the relevant function call |
| condition\_ignored | apply every conditional update unconditionally |

Compute every rival under every operator in `operators.heldout` and `operators.train`. Store in `Triad.rivals`.

**S2.3 Distinctness** in `rc/gen/distinct.py`:

- Reject an operator-triad combination if any two rivals give the same integer for the same donor.
- Reject if the triad signatures are not separable: value must predict D1 = D2 and D1 different from D3; instruction must predict D1 = D3 and D1 different from D2; binding must predict all three equal and different from none.
- Log every rejection with its reason (`collision:<a>=<b>`, `signature:<rule>`) to `store/<split>/rejections.jsonl`. Report the rejection rate per template; a template above 50% is redesigned.

**S2.4 Token alignment** in `rc/gen/align.py`:

- Load the pinned Qwen3-4B tokenizer (revision from S3.1).
- Render the full prompt (S3.3) for recipient and each donor; require equal total length and equal per-line token counts.
- Record token positions for: last token of `query_expr` on the read line (`pos_read`), last token of the relevant update line (`pos_update`), last token of each NOTE line (`pos_note_k`), the token before the answer (`pos_pre_answer`).
- Test: digits tokenize one token per digit (`"40"` gives 2 tokens). If not, values move to a fixed-width form and this runbook is updated.

**S2.5 Triad builder** in `rc/gen/triads.py`:

1. Draw a recipient cell with `target = B`.
2. D1: same cell, `target = A`, start s1, increment k1.
3. D2: `target = A`, start s2 and increment k2 with s2 + k2 = s1 + k1 and k2 different from k1.
4. D3: `target = A`, increment k1, start s3 different from s1.
5. Render, run the oracle, compute rivals, check distinctness and alignment. Retry up to 50 draws; then log a failure and move on.

**S2.6 Splits** in `rc/gen/splits.py`:

- A family is `template_id + skeleton variant + name pool`. Assign families to splits by `sha256(family_id) mod 100` before generating any item: 0 to 42 train, 43 to 70 dev, 71 to 99 test, then trim to the counts in S2.7.
- Name pools and value hashes are disjoint across splits (assert in tests).
- Test items are written only to `store/test_sealed/`, as zstd-compressed JSONL. The sha256 of each test file is appended to `prereg/ledger.jsonl` at generation time. Scoring code refuses to open `test_sealed` unless the ledger has a matching freeze entry (S4.2).

**S2.7 Generate the pools** (sizes PENDING-PI, sign-off S4):

```bash
uv run rc gen pool --config configs/gen/tier1.yaml --split train --families 60 --per-family 100 --out store/train
uv run rc gen pool --config configs/gen/tier1.yaml --split dev   --families 40 --per-family 50  --out store/dev
uv run rc gen pool --config configs/gen/tier1.yaml --split test  --families 40 --per-family 50  --out store/test_sealed
uv run rc gen triads --split dev --per-family 3 --out store/dev/triads.jsonl.zst
```

Also generate the reserve pool, used only if G1 fails (S7.9):

```bash
uv run rc gen pool --config configs/gen/tier1.yaml --split test --families 20 --per-family 50 --reserve --out store/test_sealed_reserve
```

**S2.8 Stage-0 frontier check.** Send 100 dev items to two frontier models through their APIs with the exact S3.3 prompt. For every item where both models disagree with the oracle, a person reads the program and labels it: generator bug, ambiguous program, or genuine hard item. Fix every generator bug and regenerate. Cost is API tokens only; record it in the manifest.

**S2.9 Tests** (`tests/test_oracle.py`, `test_rivals.py`, `test_distinct.py`, `test_align.py`, `test_triads.py`, `test_splits.py`):

- Oracle reproduces S1.5: recipient 120, donors 225, 225, 207.
- Each rival edit changes only the intended line (diff test).
- Property test (hypothesis): 10,000 random dev triads have zero accepted collisions.
- Split invariants: no family, name or value hash appears in two splits.
- Alignment: every accepted triad has equal per-line token counts.

Done when (Step 2): all tests pass; dev and train pools generated; test pool sealed and hashed in the ledger; rejection rates logged per template, all under 50%; stage-0 check done and every generator bug fixed.

## Step 3: model runner, one-pass logging and hooks

Step 3 builds everything that touches the model: pinned loading, the frozen prompt, rival scoring, free generation, the one-pass activation log, and patching with exact cleanup. It is developed on Pythia-70M on CPU and checked once on Qwen3-4B on a GPU in S3.12. Owner: A2.

**S3.1 Pin the model.**

```bash
uv run python - <<'EOF'
from huggingface_hub import HfApi
print(HfApi().model_info("Qwen/Qwen3-4B").sha)
EOF
```

Write the sha into `configs/models/qwen3-4b.yaml` as `revision`. After the first download, record sha256 of every `*.safetensors` file and of `tokenizer.json` in `docs/env.md`. Read `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads` from `config.json` and store them in the config; code never hard-codes them.

**S3.2 Loader** `rc/run/model.py::load(cfg) -> (model, tokenizer)`: `AutoModelForCausalLM.from_pretrained(hf_id, revision=..., torch_dtype=torch.bfloat16)`, `.eval()`, `torch.set_grad_enabled(False)` outside training. Use `attn_implementation="sdpa"` for scoring and patching; use `"eager"` only in logging passes that need attention weights.

**S3.3 Prompt (frozen, versioned as `P1`)** in `rc/run/prompts.py`:

- User message, exactly: `Here is a Python program.` then a blank line, then the program inside a python code fence, then a blank line, then `What does this program print? Reply with the integer only.`
- Assistant message: the answer integer only.
- Built with `tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)`.
- Any change to wording creates prompt `P2` and invalidates earlier logs for comparison. Store the prompt id in every manifest.

**S3.4 Rival scoring** `rc/run/score.py::score(model, items, rival_strings) -> DataFrame`:

- For each item, append each rival answer string to the prompt and sum the log-probabilities of its answer tokens.
- Batch all rivals of an item in one forward pass (pad right, mask the prompt).
- Output columns: `item_id, rival, logp, n_tokens, margin_vs_none`.

**S3.5 Free generation** `rc/run/generate.py`:

- Greedy, `max_new_tokens=8` in non-thinking mode; `max_new_tokens=4096` in thinking mode, with the think block stripped before parsing.
- Parse: first match of the regex `-?\d+` on the first non-empty line. Classify as the rival name it equals, `other_integer`, or `format_failure`.

**S3.6 One-pass log** `rc/run/cache.py::log_pass(model, items, out_dir, full_positions=False)`:

- `output_hidden_states=True`: residual stream at every layer, kept only at key positions (`pos_update`, every `pos_note_k`, `pos_read`, `pos_pre_answer`, answer tokens).
- Forward hooks on each layer's `self_attn.o_proj` output and `mlp` output at the same positions.
- Eager attention pass: attention rows from `pos_read` and `pos_pre_answer` to every source position, all heads.
- Rival logits (S3.4) and greedy output (S3.5) in the same run.
- Write one `<item_id>.npz.zst` per item (float16 arrays: `resid [L+1, P, d]`, `attn_out [L, P, d]`, `mlp_out [L, P, d]`, `attn_rows [L, H, 2, T]`) plus `index.parquet`.
- `full_positions=True` (E2 recipients only) also writes `resid_full [L+1, T, d]` for restart-from-layer.
- Size check: about 1.5 MB per item at key positions only; assert under 3 MB.

**S3.7 Hooks** `rc/run/hooks.py`, all as context managers that remove their handles on exit, including on exceptions:

- `patch_resid(layer, pos, vec)`: replace the layer output's hidden state at `pos`.
- `patch_component(layer, pos, kind, vec)`: replace `attn` (o\_proj output) or `mlp` output at `pos`.
- `patch_subspace(layer, pos, R, donor_vec)`: `h <- h + R R^T (donor_vec - h)` for an orthonormal `R [d, k]`.
- `random_control(layer, pos, norm, seed)`: add a random unit direction scaled to the norm of `donor - h`; 20 seeds batched with the targeted patch.
- `restart_from(layer, resid_full)`: run layers `l..L` from cached hidden states with the same position ids, rotary embeddings and causal mask. Used only if S3.8 parity passes; otherwise every patch runs a full forward.

**S3.8 Tests** (`tests/test_run_*.py`; GPU tests marked):

- Identity patch (donor = recipient's own vector) reproduces clean logits exactly (max abs difference 0).
- After any context manager exits, `len(module._forward_hooks) == 0` for every module.
- Restart-from-layer logits match a full forward within 1e-3 (fp32 accumulate), for 20 items and 3 layers.
- Teacher-forced and free generation agree: the generated answer has the highest rival log-probability in at least 95% of items where the generated answer is one of the rivals.
- Logged residual at `pos_read`, layer l, equals the value seen inside the patch hook at the same point.

**S3.9 vLLM parity** (only before E3): greedy outputs identical on 200 items between Hugging Face and vLLM at the pinned revision. If not identical, E3 uses Hugging Face generation.

**S3.10 DAS** `rc/run/das.py::fit(model, layer, pos, triads_train, k) -> R`:

- `R` is an orthonormal `[d, k]` matrix (torch orthogonal parametrisation), k in {1, 4, 16}.
- Loss: cross-entropy of the value-transfer answer string after `patch_subspace` on training-operator triads.
- Adam, learning rate 1e-3, 200 steps, batch 32, early stop on dev training-operator loss.
- Evaluate only on held-out operators.

**S3.11 Pythia smoke (CPU).**

```bash
uv run rc run log-pass --model configs/models/pythia-70m.yaml --items store/dev --n 20 --out store/runs/smoke_pythia
uv run rc run patch --model configs/models/pythia-70m.yaml --triads store/dev/triads.jsonl.zst --n 5 --out store/runs/smoke_patch
```

Pythia will not solve the task; this checks plumbing only.

**S3.12 Qwen3-4B parity check (first GPU minutes, inside S6.1).** On the first A100 session, before E0: load Qwen3-4B, run S3.8 GPU tests on 20 dev items, confirm the layer count and hidden size match `config.json`, confirm digit tokenization, and time one forward pass of a 600-token prompt.

Done when (Step 3): CPU tests pass; Pythia smoke writes logs and patch outputs with manifests; the S3.12 checklist is written and ready to run on the first GPU session.

## Step 4: pre-registration ledger, sealed store and analysis library

Step 4 makes it mechanically impossible to look at test outcomes before the analysis is frozen, and writes the statistics and scoring rules once so every gate packet is produced by the same committed code. Owner: A12. CPU only.

**S4.1 Pre-registration files** in `prereg/`:

- `gates.yaml`: G0, G1, G2, the E5B criterion and the Direction 4 tau, copied from the design doc, each marked `status: proposed` until signed.
- `triad_rule.md`: the scoring rule in S4.5, word for word.
- `thresholds.yaml`: margins, equivalence bounds, minimum detectable effect, harm tolerance.
- `sites.yaml`: empty until the E2 dev localization fills it (S7.6).
- `prompt.yaml`: prompt id `P1` and its exact text.

**S4.2 Ledger** `prereg/ledger.jsonl`, append-only. Each line:

```json
{"ts": "2026-12-10T09:00:00Z", "type": "freeze", "name": "G1", "files": {"prereg/gates.yaml": "<sha256>", "prereg/sites.yaml": "<sha256>"}, "analysis_commit": "<git sha>", "signed_by": "PI", "note": "E2 test run"}
```

Types: `test_pool_hash` (written by S2.6), `freeze`, `access`, `amendment` (with reason and what it supersedes).

Command:

```bash
uv run rc gate freeze --name G1 --files prereg/gates.yaml prereg/sites.yaml prereg/triad_rule.md --signed-by PI
```

It refuses if git is dirty, computes hashes, appends the entry, commits it and creates git tag `freeze-G1`.

**S4.3 Sealed access** `rc/analysis/sealed.py::open_test(freeze_name)`:

- Opens `store/test_sealed` only if the ledger has a `freeze` entry with that name, its file hashes match the current files, and `analysis_commit` equals the current HEAD.
- Appends an `access` entry (who, when, which files).
- A CI test fails if any file other than `sealed.py` contains the string `test_sealed`.

**S4.4 Statistics** `rc/analysis/stats.py`:

- `family_bootstrap(df, stat, unit="family_id", n=10000, seed=0) -> (est, lo, hi)`: resample families with replacement; average within family first.
- `lofo_range(df, stat)`: leave-one-family-out minimum and maximum.
- `tost(diff_samples, margin, alpha=0.05) -> (p_lower, p_upper, equivalent)`.
- `paired_seed_ci(arm_a, arm_b)`: paired by seed, t interval, every seed's value kept.
- `holm(pvals)` for any family of tests declared in `gates.yaml`.
- Tests: on simulated data with a known effect, 95% intervals cover the truth in 93 to 97% of 1,000 simulations.

**S4.5 Triad scoring rule** `rc/analysis/triad_rule.py` (the frozen rule):

1. For each triad, take the recipient's free-generation output after patching with D1, D2 and D3 (held-out operator).
2. Label the triad `value`, `instruction`, `binding` or `none` if all three outputs equal that rival's predictions; otherwise `unmatched`.
3. Win share per pattern = labelled triads / all scored triads, computed per family, then averaged over families.
4. Primary pattern = the largest win share. It passes if its family-bootstrap advantage over the strongest control (self-swap, sham, random median, non-candidate site) has a 95% interval above zero.
5. `mixed` if a family x pattern permutation test gives p below 0.05 and at least two patterns each win in at least 25% of families.
6. `none beats control` if no pattern passes step 4 and step 5 does not hold.
7. The teacher-forced version (margin of each pattern's string versus `none`) is reported alongside and must agree in sign.

Unit test: feed the worked-example outputs (225, 225, 207) and expect `value`; (195, 186, 195) gives `instruction`; (165, 165, 165) gives `binding`; (120, 120, 120) gives `none`.

**S4.6 Waterfall** `rc/analysis/waterfall.py`: attempted, parsed, then each category (clean correct, each stale rival, justified update, every other rival, other integer, format failure), by split, family, factor cell and value form. Rows never drop; counts must sum to attempted.

**S4.7 Gate packet builder** `rc/analysis/report.py::build(gate, run_dirs) -> docs/gates/<gate>.md` with: manifests (commits, revisions, costs), waterfall, the gate's tables and figures, gate criteria with pass or fail per line, an empty red-team section for A13, and a decision line for the PI.

Done when (Step 4): ledger, freeze and sealed-access commands work end to end on a dummy test pool; statistics coverage test passes; triad rule unit tests pass; a dummy gate packet renders.

## Step 5: JarvisLabs operating procedure

Every GPU job follows the same twelve steps, from creating an instance to deleting it, so no job leaves data only on a paid disk and no instance keeps billing. Default GPU: A100 40GB on-demand (Rs 84 per hour before GST, checked 6 Dec 2026). Owner: whoever runs the job; the PI approves the spend first.

**One-time setup**

- S5.0a Create the JarvisLabs account; add billing in INR.
- S5.0b Add your SSH public key in the JarvisLabs console.
- S5.0c Create a Hugging Face read-only token. Keep it in a local password manager; never commit it.
- S5.0d On your laptop, create `~/rc_logs/` with at least 100 GB free.

**Per job**

1. **S5.1 Check approval.** The job's campaign config names a signed ledger entry or a PI spend approval. No approval, no instance.
2. **S5.2 Create the instance** in the console (or the `jarvislabs` CLI; check its docs for flags): GPU A100 40GB, count 1 (or 2 to 3 for sharded jobs), on-demand, a PyTorch template, disk 100 GB. Note the start time.
3. **S5.3 Connect and clone.**

```bash
ssh <instance>
git clone <repo-url> && cd <repo> && git checkout <tag-or-commit-from-campaign-config>
curl -LsSf https://astral.sh/uv/install.sh | sh && uv sync --extra gpu
export HF_TOKEN=<paste, never saved to a file>
```

4. **S5.4 Verify the environment.** `nvidia-smi` shows the A100; `git status` is clean; `uv run make test-gpu` passes (includes S3.8 GPU tests).
5. **S5.5 Fetch the model** at the pinned revision and verify safetensors hashes against `docs/env.md`.

```bash
uv run rc run fetch --model configs/models/qwen3-4b.yaml --verify-hashes
```

6. **S5.6 Copy inputs.** `rsync -av store/dev/ <instance>:<repo>/store/dev/` from your laptop. Test-sealed files are copied only for runs whose campaign names a freeze entry.
7. **S5.7 Run inside tmux** so a dropped SSH session does not kill the job.

```bash
tmux new -s job
uv run rc run campaign --config configs/campaigns/<name>.yaml --shard 0/1 --out store/runs/<run_id>
```

For parallel instances use `--shard i/n` on each, same config, same commit.

8. **S5.8 Watch.** The campaign prints items per minute and estimated finish time; if the measured cost per item would push the job above 80% of its budget line, stop and re-plan (design spend rule).
9. **S5.9 Copy logs to your laptop and verify.**

```bash
rsync -av --partial <instance>:<repo>/store/runs/<run_id>/ ~/rc_logs/<run_id>/
cd ~/rc_logs/<run_id> && sha256sum -c SHA256SUMS
```

The campaign writes `SHA256SUMS` at the end. Do not continue until every line says OK.

10. **S5.10 Optional backup** of manifests, summaries and small tables (not raw activations) to Google Drive.
11. **S5.11 Delete the instance** in the console. Deleting, not pausing: paused instances still bill for disk.
12. **S5.12 Record cost** in `docs/costs.md`: run id, GPU, start and stop time, hours, rupees before GST, rupees with 18% GST, budget line.

**Failure handling**

- Job crashes: fix on your laptop, commit, re-create the instance from S5.2. Campaigns resume by item id, so finished items are not re-run.
- `make test-gpu` fails on the instance: delete the instance, fix locally; do not debug on paid time beyond 15 minutes.
- Hash mismatch after rsync: re-run S5.9 for the failed files before deleting the instance.

## Step 6: run E0 (competence and calibration)

E0 decides whether Qwen3-4B shows the behaviour worth explaining, sets difficulty per family, and produces the logs E1 analyses offline. One A100 40GB, about 2 to 2.5 hours including setup, about Rs 200 to Rs 250 with GST. Owner: A2 runs, A12 analyses, A13 red-teams.

**S6.0 Before spending.** PI signs S1, S3, S4 and S8 in the design doc. Freeze the G0 thresholds:

```bash
uv run rc gate freeze --name G0 --files prereg/gates.yaml prereg/prompt.yaml configs/gen/tier1.yaml --signed-by PI
```

**S6.1 First GPU minutes.** Run the S3.12 checklist (GPU tests, layer count, digit tokenization, forward-pass timing). Write timings to the run manifest; they replace the estimates in the budget.

**S6.2 Calibration round 1** (`configs/campaigns/e0_round1.yaml`): 1,200 dev items, R1 to R3, distractors in {3, 5, 8}, alias hops in {1, 2, 3}, both value forms, all note conditions, dose 0 to 3. Non-thinking mode. Per item: free generation, rival scoring and the one-pass log (S3.6).

```bash
uv run rc run campaign --config configs/campaigns/e0_round1.yaml --out store/runs/e0_r1
```

**S6.3 Quick look on the instance** (2 minutes, no decisions yet): `uv run rc analyse waterfall --run store/runs/e0_r1` prints the attempt table. If format failures exceed 10%, stop: the prompt or parser is wrong; fix offline before spending more.

**S6.4 Refinement rounds 2 to 5** (`e0_round2.yaml` and onwards): 200 items each, only at the difficulty levels between the two levels that bracket the target band for each family. Stop early once every family has a level inside the band.

**S6.5 Thinking-mode sample:** 300 items at each family's chosen level with `enable_thinking: true`, to measure how often the model makes its own wrong intermediate (E3 yield). Free generation and rival scoring only; no activation log.

**S6.6 Random-init baseline:** build Qwen3-4B from `config.json` with random weights (seed 0) and run the one-pass log on 300 items. This is E1's "decodable at initialization" control.

**S6.7 Copy, verify, delete** (S5.9 to S5.12).

**S6.8 Offline analysis on the laptop.**

```bash
uv run rc analyse e0 --runs ~/rc_logs/e0_r* --out docs/gates/G0
```

It produces:

- The full waterfall by family, value form, note condition and dose.
- State horizon per family and value form: logistic fit of clean accuracy against distractor count; the horizon is the count at 50%.
- Stale-error rate and justified-update rate per family at each level.
- Dose-response: stale-error rate against number of stale mentions, slope with family-bootstrap interval.
- Written versus computed: stale-error rate difference with interval.
- Thinking-mode natural-error yield (eligible wrong intermediates per 100 items).

**S6.9 Audit `other`.** For any cell where `other_integer` exceeds 20%, sample 50 outputs and code each as misread program, arithmetic slip, format drift or unmodelled rival. Add unmodelled rivals to S2.2; simplify templates for misreading; re-run only the affected cells.

**S6.10 Freeze difficulty.** Write `prereg/difficulty.yaml` (chosen level per family and value form), then freeze it with the G0 packet.

**S6.11 G0 packet.** `docs/gates/G0.md` from S4.7, with: pass or fail per criterion (clean accuracy at least 70%; stale errors 15 to 60%; justified updates at least 15%; at least 300 scorable stale-error trials across at least 30 dev families), state horizons, dose-response, cost. A13 adds objections. PI signs or rejects.

If G0 fails: follow the design's failure branch (simplify on dev, keep Qwen3-4B, rerun S6.4 only). If it fails twice, switch to Qwen3-8B (sign-off S3) and repeat from S6.1.

Done when (Step 6): G0 packet signed; `prereg/difficulty.yaml` frozen; logs on the laptop with verified hashes; instance deleted; cost recorded.

## Step 7: run E1 (probes) and E2 (interchange) to G1

E1 runs offline from the E0 logs and nominates sites; E2 localizes on dev families, freezes one primary site and the scoring rule, then runs once on sealed test families. GPU: about 5 to 7 hours of A100 40GB, shardable over 2 to 3 instances, about Rs 500 to Rs 700 with GST. Owners: A3 (probes), A4 (interchange), A12 (statistics), A13 (red team).

**S7.1 E1 probes (laptop, CPU).**

```bash
uv run rc analyse e1 --logs ~/rc_logs/e0_r* --difficulty prereg/difficulty.yaml --out store/runs/e1_dev
```

- Inputs: dev items at the frozen difficulty; every layer at `pos_update`, `pos_read`, `pos_pre_answer`.
- Targets: value (classes = every rival current state for that item, plus a digit-wise regression probe), source line class, update target.
- Cross-validation: 5 folds grouped by family (no family in both train and validation folds).
- Controls: bag-of-visible-tokens logistic regression; position-only probe; shuffled labels; Hewitt-Liang control task; same probe on the random-init logs from S6.6; minimal pairs that differ only in update target.
- Metrics: held-out log-loss, minimal-pair accuracy, MDL (online codelength). Selectivity = probe log-loss gain over the best control.
- Separate tables for stale-error trials, per value form.
- Output: `candidate_sites.yaml` with the top 10 (layer, position) pairs by selectivity. No GPU.

**S7.2 Build dev triads.** 40 dev families x 3 triads x 2 held-out operators (two that pass distinctness for that triad) = 240 scored units.

```bash
uv run rc gen triads --split dev --per-family 3 --operators heldout --pick 2 --out store/dev/triads_e2.jsonl.zst
```

**S7.3 Dev localization sweep** (GPU, sharded by layer across instances):

```bash
uv run rc run campaign --config configs/campaigns/e2_dev_sweep.yaml --shard 0/3 --out store/runs/e2_dev_s0
```

- One-pass logs for every recipient and donor, recipients with `full_positions=True`.
- For every unit: every layer, positions {`pos_update`, `pos_read`, `pos_pre_answer`}, kinds {residual, attention output, MLP output}; teacher-forced pattern margins only (one forward pass scores every rival string). Restart-from-layer if S3.8 parity passed.
- At the 10 best (layer, position, kind) by dev win share: free generation, plus every control (self-swap, sham, 20 random directions, non-candidate site, unrelated query, SNAPSHOT recipient, reverse direction).

**S7.4 DAS** at the top 5 sites, k in {1, 4, 16}, trained on training-operator triads from the train pool, evaluated on dev held-out operators.

**S7.5 Choose the site (pre-specified rule).** Primary site = highest dev family-mean win share for any pattern whose advantage over the strongest control has a dev bootstrap interval above zero. Ties go to the earlier layer, then the lower-dimensional intervention (residual before DAS k = 16). Up to two secondary sites are reported as exploratory. Write `prereg/sites.yaml`.

**S7.6 Freeze G1.**

```bash
uv run rc gate freeze --name G1 --files prereg/sites.yaml prereg/triad_rule.md prereg/gates.yaml prereg/thresholds.yaml --signed-by PI
```

**S7.7 Test run** (one instance, about 1 to 1.5 hours):

```bash
uv run rc gen triads --split test --per-family 3 --operators heldout --pick 2 --out store/test_sealed/triads_e2.jsonl.zst
uv run rc run campaign --config configs/campaigns/e2_test.yaml --freeze G1 --out store/runs/e2_test
```

- Frozen site only. Targeted patch, every control, both directions, free generation and teacher-forced margins.
- E2B timing at the frozen layer and kind: patch at the end of the first NOTE line (before the update), after the relevant update, and after an added irrelevant update of equal prominence; one held-out operator.
- Frozen E1 probes applied to the patched recipients' logs (consistency check: does the probe read the donor value after a value-transfer win?).

**S7.8 Analysis (laptop).**

```bash
uv run rc analyse e2 --run ~/rc_logs/e2_test --freeze G1 --out docs/gates/G1
```

It applies the frozen triad rule (S4.5) and reports: outcome (value, instruction, binding, mixed, none beats control); win share per pattern with family-bootstrap intervals; leave-one-family-out range; advantage over each control; split by value form (written versus computed) and family; E2B timing curves; probe consistency.

**S7.9 G1 packet.** A13 red-teams against the adversarial review table in the design doc. PI signs.

If G1 fails (none beats control): one further dev search over attention-output and DAS sites is allowed, with a new freeze `G1b` and a fresh run on the 20 reserve test families (generated at S2.7 into `store/test_sealed_reserve` and hashed in the ledger then; never opened unless G1 fails). If that also fails, stop GPU spend on RC and diagnose the task (Step 6 audit procedures) before anything else.

Done when (Step 7): G1 packet signed with its outcome; sites and rule frozen; all logs on the laptop with verified hashes; costs recorded.

## Step 8: toy track T (validates the E5 attribution pipeline)

The toy track trains a small transformer on simplified StaleState-Py programs, plants a known fix (attention-only or MLP-only fine-tuning), and requires the E5 attribution pipeline to name the planted component before it is trusted on Qwen. One L4 (24 GB), about 4 hours, about Rs 200 with GST. Owner: A8. Runs alongside E0; no gate of its own, but Step 9's E5 cannot make claims until S8.6 passes.

**S8.1 Data.** Generate 2 million training programs from train families with a simplified config (`configs/gen/toy.yaml`: R1 only, 8 to 16 lines, distractors 1 to 3, alias hops 1 to 2, notes on in 75% of items, half of them correct). Keep the same oracle, rivals and splits.

**S8.2 Tokenizer and model** in `rc/toy/model.py`: byte-level BPE with a 2,048-token vocabulary trained on the toy programs; decoder-only transformer, 4 layers, width 256, 8 heads, MLP width 1,024, context 512, rotary positions. About 4 to 5M parameters (follows the scale of Wu, Geiger and Milliere 2505.20896).

**S8.3 Pretrain** (`rc/toy/train.py`): loss on the answer tokens only; AdamW, learning rate 3e-4, cosine schedule, batch 256, evaluate every 1,000 steps on dev toy items. Stop at the first checkpoint where clean accuracy is at least 80% and the stale-note persist rate is at least 20%. Save and hash that checkpoint (`toy_base`).

**S8.4 Plant two fixes** (`rc/toy/plant.py`): starting from `toy_base`, fine-tune on BIND-cued data for a fixed number of steps with

- QK-only trainable (query and key weights; everything else frozen): `toy_qk`.
- MLP-only trainable: `toy_mlp`.
- All weights trainable: `toy_full` (ground truth unknown; used to see how the pipeline splits a mixed fix).

Each must raise cue-free recovery by at least 10 points over `toy_base`; otherwise increase steps and record it.

**S8.5 Run the full E5 pipeline on the toy** (the same code Step 9 uses, pointed at toy checkpoints): removal and rescue over the 8 subsets of {QK, OV, MLP} deltas with Shapley shares; layer stitching; pattern patching; full SPD (`rc/toy/spd.py`, following Bushnaq, Braun and Sharkey 2506.20790) on the toy and on the weight deltas.

**S8.6 Pass condition.**

- On `toy_qk`, at least two of three methods give QK the largest share, and QK's Shapley share is at least 0.6.
- On `toy_mlp`, the same for MLP.
- Removal and rescue agree in sign for the credited component.
- Write `docs/gates/T.md` with the shares, interaction terms and SPD subcomponents. PI signs.

If the pipeline misattributes a planted fix, debug the pipeline on the toy until it passes. No Qwen component claim is made before this.

Done when (Step 8): `toy_base`, `toy_qk`, `toy_mlp`, `toy_full` checkpoints hashed; `docs/gates/T.md` signed.

## Step 9: E3, E4, E5 and E6

After G1, four experiments run in two parallel lines: natural errors (E3, then E6, which reuses E3's trajectories) and training (E4, then E5). Each has its own freeze before its test read. Owners: A5 (E3), A10 (Olmo), A6 (E4), A7, A8 and A9 (E5), A11 (E6).

### E3A: predict a natural mistake

**S9.1 Item count.** Required items = 300 eligible errors / yield measured in S6.5, plus 20%. Generate from dev (development) and test (confirmation) at the frozen difficulty.

**S9.2 Generate traces** in thinking mode (vLLM if S3.9 parity passed, otherwise Hugging Face), `max_new_tokens=4096`. Store the full trace and final answer.

**S9.3 Find the first wrong intermediate** (`rc/exp/e3_natural.py::extract`): scan the trace for statements about the queried record matching `<name> (=|is|becomes|equals) <int>`; compare each to the oracle value at that point in the program. Eligible: the first wrong one that a later step depends on. Ambiguous statements are excluded and counted in the waterfall, never guessed.

**S9.4 Outcome at the next dependent use:** PERSIST (the final answer equals what the wrong value implies), SWITCH\_JUSTIFIED (equals the oracle answer), OTHER.

**S9.5 Signal and baselines at the same cutoff** (prefix ending at the wrong statement): one forward pass with logging at the frozen G1 site; signal = probability mass the frozen E1 value probe puts on the stated wrong value versus the oracle value. Baselines: visible-trace features (statement count, repeats, hedging words), answer-token probabilities, a generic hidden-state probe, a candidate-logit decoder.

**S9.6 Mode-matched subset:** the same programs in non-thinking mode with the E2 prompt; report whether the signal behaves the same.

**S9.7 Freeze and confirm:** freeze `E3` (feature definitions, model classes, metric) after dev, then run on test traces. Metric: paired held-out log-loss gain of baseline plus signal over baseline alone, family bootstrap.

### E3B: transfer to Olmo 3 7B Think

**S9.8** Repeat S6.1 to S7.9 with `configs/models/olmo3-7b-think.yaml` (pin its revision the same way), with its own dev localization and freeze `G1-olmo`. Then replay E1 probes, the frozen Olmo E2 site and recovery rate on the public Think-SFT, Think-DPO and Think (RLVR) checkpoints. Report as descriptive (stages not randomized).

### E4: train for recovery

**S9.9 Training data** (`rc/exp/e4_train.py::build_arm`): 6,000 train-pool items per arm, training operators only, about 50% correct notes. Cue line inserted after the relevant update:

- BIND: `# CUE: the update above changes <query>` (names the real target).
- SHUF: the same text with the target name shuffled within matched groups.
- NEUTRAL: `# CUE: an update happens above` padded with neutral tokens to the same token length.

Target is the answer integer only. Evaluation is always cue-free.

**S9.10 LoRA settings** (peft): rank 16, alpha 32, dropout 0, on q, k, v, o, gate, up, down projections; learning rate 1e-4, 3 epochs, batch 16, bf16, seeds 0 to 4. Restricted arms: QK (q, k), OV (v, o), MLP (gate, up, down), with rank chosen so trainable parameter counts match within 5%; record the counts.

**S9.11 Determinism check** before the full grid: run BIND seed 0 twice for 50 steps in fresh processes; initial tensors, batch order and losses must match.

**S9.12 Run the grid:** 15 full-module runs (3 arms x 5 seeds) and 18 restricted runs (BIND and NEUTRAL x QK, OV, MLP x 3 seeds), sharded across instances. Save adapters at 0, 10, 25, 50 and 100% of steps (one BIND seed every 2%); sha256 every file.

**S9.13 Per-arm gates** on dev: parseable outputs at least 98%, clean accuracy within 2 points of base. An arm that fails is reported and excluded from comparisons.

**S9.14 Freeze `G2`, then test:** cue-free recovery on test families for every final adapter. G2 passes if BIND minus NEUTRAL is at least 5 points with a paired-seed 95% interval above zero.

### E5A and E5B: what training changed

**S9.15 Replay** (only if G2 passes and T passed): at every saved checkpoint of every full-module run, the E1 probes on stale-error trials, the E2 triad signature and interchange accuracy at the frozen site, and recovery. Calibrate patch magnitudes per checkpoint.

**S9.16 Attribution** (the toy-validated pipeline from Step 8): method 1 (restricted arms versus their NEUTRAL twins), method 2 (8 delta subsets, removal and rescue, Shapley shares with interaction terms, layer stitching, pattern patching), method 3 (SPD on each LoRA delta). Supporting only: circuit-tracer graphs at the base checkpoint on 50 stale-error and 50 recovered trials; a BatchTopK crosscoder between base and final checkpoints on read-site activations. Freeze `E5` (signature thresholds), then classify each arm-seed into a hypothesis row.

**S9.17 E5B composition:** full factorial of value x binding x SNAPSHOT or FRESH x operator with held-out combinations; write every oracle prediction to `store/e5b_predictions.jsonl` and commit it before any run; then patch and score. Criterion: held-out-combination interchange accuracy within 10 points of seen combinations.

### E6: the reliability layer

**S9.18 Recheck tool:** a second model call with the prompt `Re-trace every line that writes <query>, state its final value, then give the printed output.` One recheck per item at most.

**S9.19 Policies** on the E3 test trajectories, each tuned on dev to spend exactly the same number of rechecks: ordinary continuation; matched retry; reread; restate the question; thinking mode; written-state scaffold; Guo et al. attention redirection (written-value items only); strongest visible policy (trace conflict plus answer confidence); visible plus internal disagreement signal; steering at the E1 site; LoRA restricted to the E5-credited component.

**S9.20 Score:** additional tasks resolved, unnecessary rechecks, initially correct cases broken, calls, tokens, time, rupees. Pass mark from the design: the targeted fix beats the best generic fix by at least 10 points at no more than 1.5x its cost, breaking fewer than 3% of correct answers. Freeze `E6` before scoring test trajectories.

Done when (Step 9): each of E3, E4, E5 and E6 has a signed gate packet whatever its outcome, with logs on the laptop and costs recorded.

## Handoffs, gate packets and the daily checklist

Every agent hands work back in one fixed format, every gate decision uses one packet template, and one short checklist runs each working day; together they keep thirteen parallel agents auditable by one PI.

### Agent handoff format (`docs/handoffs/<date>_<agent>_<step>.md`)

```text
Agent: A4 Interchange          Step: S7.3           Status: implemented | verified | exploratory | blocked | planned
Commit: <sha>   Branch: rc-v1.1   Dirty: no
Commands run: <exact commands>
Tests: <pytest summary line>
Run IDs: <ids>     Manifests: <paths>     Artifacts: <paths on laptop>
Denominators: attempted N, parsed N, scorable N, excluded N (reasons)
Cost: GPU hours, rupees before GST, rupees with GST, budget line
What changed in the plan: <none, or the amendment and why>
Open issues: <list>
Next decision needed: <who, what, by when>
```

### Gate packet template (`docs/gates/<gate>.md`, built by S4.7)

1. Gate name, freeze entry id and commit, date.
2. Criteria table: each pre-registered criterion, the observed value with interval, pass or fail.
3. Waterfall: attempted to scorable, nothing dropped.
4. Main table or figure for the gate (for G1: win share per pattern with intervals, advantage over each control, split by value form and family).
5. Robustness: leave-one-family-out range; results restricted to templates with the lowest rejection rates.
6. Cost and time against budget.
7. Red team (A13): each objection from the design's adversarial review table that applies, plus new ones; answered or logged as a limit.
8. Decision line for the PI: pass, fail, or pass with stated limits; signature; next wave released or not.

### Daily checklist

- [ ] `make lint test` green on `rc-v1.1`.
- [ ] No running or paused JarvisLabs instance without an active job (check the console).
- [ ] `docs/costs.md` updated for every instance used today.
- [ ] Every new log directory on the laptop passes `sha256sum -c`.
- [ ] `docs/runbook_status.md` updated by step ID.
- [ ] Handoff files written for every step that changed status.
- [ ] No new access entries in `prereg/ledger.jsonl` without a matching freeze.

### Target dates (planning, not commitments)

| Dates | Steps |
| --- | --- |
| 7 to 9 Dec | Steps 0 to 4 on CPU; S2.8 stage-0 check |
| 10 Dec | Step 6 (E0) on one A100; toy track starts on an L4 |
| 11 to 15 Dec | Step 7 (E1 offline, E2 dev sweep, freeze, test run) |
| 16 to 17 Dec | G1 packet, red team, Demo Day preparation |
| 18 Dec | Demo Day: generator, E0 results, E2 outcome if G1 signed, E6 interface as a labelled prototype |
| From 19 Dec | Step 9 in two lines (E3 then E6; E4 then E5), Olmo replication |

## Open decisions that block steps

Steps 0 to 4 need no decisions and can start now; everything from Step 6 onward waits on the items below. IDs S1 to S13 refer to the sign-off list in the design doc; R-items are new in this runbook.

| ID | Decision | Recommended default | Blocks |
| --- | --- | --- | --- |
| R1 | Repo: branch `rc-v1.1` in gpu-pipeline, or a fresh repo | Branch in gpu-pipeline (reuses its control suite and manifests) | S0.1 |
| R2 | Hard-by-default settings (25 to 60 lines, 3 to 8 distractors, alias chains, calls) | Approve; E0 calibrates down only if clean accuracy fails | S1.3 |
| R3 | Tier 2 families after G1 and their order | A1 shortest paths, A4 dynamic programming, A8 register VM first | Tier 2 work |
| R4 | Whether Paper 1 requires at least two Tier 2 families | Yes, if G1 passes on Tier 1 with budget left | Paper 1 scope |
| R5 | Stage-0 frontier models for S2.8 | Two frontier models you already have API access to | S2.8 |
| R6 | Reserve test pool of 20 families | Approve | S2.7, S7.9 |
| R7 | Toy track settings (4 layers, width 256, about 4 to 5M parameters) | Approve | Step 8 |
| S1, S3, S4, S8 | Benchmark, models, pool sizes, JarvisLabs budget | As in the design doc | Step 6 |
| S5, S7 | Gate thresholds and the ledger | As in the design doc | First freeze (S6.0) |
| S6, S9 | Seeds and training; toy track as a required gate | As in the design doc | Step 9 |

Nothing in this runbook has been executed. The only verified computations so far are the worked-example outputs (120, 225, 225, 207 for the hard R1 template in S1.5, and the triad numbers in the design doc), checked by running the programs on 6 Dec 2026.
