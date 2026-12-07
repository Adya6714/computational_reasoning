# Paper 1 draft (skeleton)

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: SKELETON. The design text is now in the repository at [docs/design_v1.1.md](../../docs/design_v1.1.md). Every slot below points to the section of that file it must be written from. No prose, citations or numbers have been copied in yet, so this file still contains no claims.

## Placeholder legend

| Placeholder | Meaning |
|---|---|
| `[DESIGN: "Section" > "Subsection"]` | Text to be written from that section of `docs/design_v1.1.md`. Nothing may be added that the design doc does not say. |
| `[RESULT]` | A result in the abstract or introduction. Filled only after the matching gate has been passed and the PI has unsealed the data. |
| `[FROM GATE G?: ...]` | A table cell or figure panel filled from the output of a preregistered gate in `prereg/gates.yaml`. |
| `[CITE: ...]` | A citation to a paper the design doc cites, written as author, year and arXiv ID exactly as the design doc gives them. |
| `[VERIFY]` | Appended to any citation the design doc lists as unverified (see "Claims and novelty", the list that starts "Unverified citations to check"). |

Rules for whoever fills this in:

- Use only papers the design doc cites, with the arXiv IDs it gives.
- Never write a number that the design doc does not contain, not even as an example.
- Results sections hold only table and figure shells until the gates run.
- Obey the "Do not write, anywhere" list in "Claims and novelty".
- Plain wording, no em dashes.

## Title options

- [DESIGN: "Claims and novelty" > Paper 1 target sentence]
- [DESIGN: "Claims and novelty" > Paper 1 question]
- [DESIGN: "Verdict and what changed" > first paragraph]

## Abstract

[DESIGN: "Verdict and what changed" > first paragraph, for the problem Paper 1 addresses.]
[DESIGN: "Benchmark: StaleState-Py plus two anchors", for the setting.]
[DESIGN: "Experiments: protocols and gates" > E1, E2A and E2B, for the method.]
We find that [RESULT].
We further find that [RESULT].
[DESIGN: "Worked example: the donor triad" > "Reading the outcome", for what the result means whichever way the gates come out.]

## Introduction

Paragraph on motivation: [DESIGN: "Verdict and what changed"]

Paragraph on the research question: [DESIGN: "Claims and novelty" > Paper 1 (inference; RQ1 to RQ3). The README sentence is a placeholder and must not be reused unless the design doc matches it.]

Paragraph on the approach: [DESIGN: "Benchmark: StaleState-Py plus two anchors" and "Experiments: protocols and gates" > E0, E1, E2A, E2B, E3A, E3B]

Contributions:

- [DESIGN: "Claims and novelty" > claims table, rows used by Paper 1 (C1, C2, C5 as baselines or instrument)]
- [DESIGN: "Worked example: the donor triad"]
- [DESIGN: "Experiments: protocols and gates" > E3A, E3B]

Paragraph on claims not made: [DESIGN: "Claims and novelty" > "Do not write, anywhere" and "Scope of each claim (PENDING-PI)"]

## Related work

Only papers cited in the design doc, each with its arXiv ID. Citations the design doc lists as unverified carry `[VERIFY]`. Source for all three themes: [DESIGN: "Claims and novelty" > claims table, column "Closest prior work", plus the "Also ruled out as priority claims" paragraph].

Subsection, decoding the correct state on wrong trials: [DESIGN: "Claims and novelty" > rows C1 and C2.] [CITE: ...]
[DESIGN: "Claims and novelty" > Paper 1 question, for what Paper 1 adds.]

Subsection, patching and lookback mechanisms: [DESIGN: "Claims and novelty" > row C5.] [CITE: ...]
[DESIGN: "Worked example: the donor triad", for what Paper 1 adds.]

Subsection, natural-error forecasting: [DESIGN: "Claims and novelty" > "Also ruled out as priority claims", and "Experiments: protocols and gates" > E3A.] [CITE: ...]
[DESIGN: "Experiments: protocols and gates" > E3A and E3B, for what Paper 1 adds.]

## Method

[DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Oracle and distinctness" and "Worked example: the donor triad" > "The programs", for the definitions of current value, stale value and rival answers.]

Subsection, behavioural measurement: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Splits, scoring and data contract" and "Experiments: protocols and gates" > E0.] Code: `rc/run/score.py`, `rc/run/generate.py`.

Subsection, representation analysis: [DESIGN: "Experiments: protocols and gates" > E1, and "Worked example: the donor triad" > "What the probes must read at the read token".] Code: `rc/exp/e1_probes.py`.

Subsection, causal interventions: [DESIGN: "Experiments: protocols and gates" > E2A and E2B, and "Worked example: the donor triad" > "Controls, with predicted outputs on R" and "Timing variants (E2B)".] Code: `rc/run/hooks.py`, `rc/run/das.py`, `rc/gen/align.py`.

Subsection, decision rule: [DESIGN: "Worked example: the donor triad" > "Predicted output of R after the patch" and "Reading the outcome", copied once frozen in `prereg/triad_rule.md`.]

Subsection, method validation on toy models: [DESIGN: "Experiments: protocols and gates" > "T. Toy model with planted ground truth". The PI sign-off list item S9 places the toy track inside Paper 2, so decide with the PI whether it appears here.] Code: `rc/toy/`.

Remaining experiments: [DESIGN: "Experiments: protocols and gates" > E3A and E3B belong to Paper 1 per "Claims and novelty". E5 and E6 belong to Paper 2 and the product claim.]

## Benchmark

[DESIGN: "Benchmark: StaleState-Py plus two anchors", opening paragraph.]

Subsection, program families: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Difficulty tiers (PENDING-PI)" and `docs/tier2_templates.md` for the Tier 2 templates.]

Subsection, factors: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Factors (varied independently, balanced within each template family)". The tier configs in `configs/gen/` hold the values; quote them here only if the design doc states the same values.]

Subsection, ground truth: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Oracle and distinctness". Labels come from executing the generated programs, never from an LLM.] Code: `rc/gen/oracle.py`.

Subsection, rivals and distinctness: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Oracle and distinctness".] Code: `rc/gen/rivals.py`, `rc/gen/distinct.py`.

Subsection, matched triads: [DESIGN: "Worked example: the donor triad" > "The programs".] Code: `rc/gen/triads.py`.

Subsection, splits and sealing: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Splits, scoring and data contract".] Code: `rc/gen/splits.py`, `rc/analysis/sealed.py`.

Subsection, anchors: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Anchors".]

Table shell, benchmark summary:

| Family | Description | Items (dev) | Items (sealed test) |
|---|---|---|---|
| [DESIGN: "Difficulty tiers (PENDING-PI)"] | [DESIGN: "Difficulty tiers (PENDING-PI)"] | [FROM GATE G?: item counts] | [FROM GATE G?: item counts] |

## Experimental setup

Subsection, models: [DESIGN: "Experiments: protocols and gates" > the "Models." paragraph at the start of the section.] Revisions are pinned in `configs/models/`.

Subsection, prompting: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Splits, scoring and data contract", copied once frozen in `prereg/prompt.yaml`.] Code: `rc/run/prompts.py`.

Subsection, preregistration: [DESIGN: "Statistics, pre-registration and reproducibility" > "Pre-registration ledger".] Files: `prereg/gates.yaml`, `prereg/thresholds.yaml`, `prereg/ledger.jsonl`.

Subsection, statistics: [DESIGN: "Statistics, pre-registration and reproducibility" > "Estimands", "Multiplicity and selection" and "Sample size".] Code: `rc/analysis/stats.py`.

Subsection, compute and reproducibility: [DESIGN: "Statistics, pre-registration and reproducibility" > "Reproducibility", and "Budget under Rs 10,000".] Every run writes a manifest with the git commit, config hash, ledger hash, lock-file hash and seeds (`rc/common/manifest.py`).

## Results

No results exist. This section holds shells only.

Table shell, behavioural competence:

| Model | Condition | Accuracy | Interval |
|---|---|---|---|
| [DESIGN: "E0. Competence gate (RQ3 precondition)"] | [DESIGN: "E0. Competence gate (RQ3 precondition)"] | [FROM GATE G0: competence] | [FROM GATE G0: competence] |

Table shell, probe readout:

| Model | Layer | Target | Probe score | Control score |
|---|---|---|---|---|
| [DESIGN: "E1. Read the state (RQ1)"] | [FROM GATE G1: probes] | [DESIGN: "E1. Read the state (RQ1)"] | [FROM GATE G1: probes] | [FROM GATE G1: probes] |

Table shell, interchange interventions and triad rule:

| Model | Site | Effect on answer | Triad rule verdict |
|---|---|---|---|
| [DESIGN: "E2A. Change the state (RQ2; first scientific stop/go)"] | [FROM GATE G1: interchange] | [FROM GATE G1: interchange] | [FROM GATE G1: triad rule] |

Figure shell: timing variants. [DESIGN: "E2B. When it matters (RQ2)".] Data: [FROM GATE G?: ...].

Figure shell: natural-error forecasting. [DESIGN: "E3A. Predict a natural mistake (RQ3)".] Data: [FROM GATE G?: ...].

## Limitations

- [DESIGN: "Claims and novelty" > "Scope of each claim (PENDING-PI)"]
- [DESIGN: "Adversarial review"]
- [DESIGN: "Verdict and what changed" > "What the Pythia record actually says"]

## References

[DESIGN: "Claims and novelty" > claims table and the "Unverified citations to check" list. One entry per cited paper, with arXiv ID. Unverified entries carry `[VERIFY]`.]
