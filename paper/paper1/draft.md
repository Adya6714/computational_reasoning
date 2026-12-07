# Paper 1 draft (skeleton)

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: BLOCKED. The design doc (https://claude.ai/artifact/N9GrNjjgagRkKByhx3e63U) could not be read from the drafting environment, and its text is not in the repository. This file is therefore a structural skeleton only. It contains no claims, no citations and no numbers. Every slot below says what must be copied in from the design doc once the PI supplies its text. See the pull request for the open questions.

## Placeholder legend

| Placeholder | Meaning |
|---|---|
| `[FROM DESIGN DOC: ...]` | Text to be written from the named part of the design doc. Nothing may be added that the design doc does not say. |
| `[RESULT]` | A result in the abstract or introduction. Filled only after the matching gate has been passed and the PI has unsealed the data. |
| `[FROM GATE G?: ...]` | A table cell or figure panel filled from the output of a preregistered gate in `prereg/gates.yaml`. The gate ID is copied from the design doc. |
| `[CITE: ...]` | A citation to a paper the design doc cites, written as author, year and arXiv ID exactly as the design doc gives them. |
| `[VERIFY]` | Appended to any citation the design doc lists as unverified. |

Rules for whoever fills this in:

- Use only papers the design doc cites, with the arXiv IDs it gives.
- Never write a number that the design doc does not contain, not even as an example.
- Results sections hold only table and figure shells until the gates run.
- Plain wording, no em dashes.

## Title options

- [FROM DESIGN DOC: title option]
- [FROM DESIGN DOC: title option]
- [FROM DESIGN DOC: title option]

## Abstract

[FROM DESIGN DOC: one sentence on the problem Paper 1 addresses.]
[FROM DESIGN DOC: one sentence on the StaleState-Py setting, as the design doc defines it.]
[FROM DESIGN DOC: one or two sentences on the method.]
We find that [RESULT].
We further find that [RESULT].
[FROM DESIGN DOC: one sentence on what the result means, worded so it holds whichever way the gates come out.]

## Introduction

Paragraph on motivation: [FROM DESIGN DOC: motivation for Paper 1.]

Paragraph on the research question: [FROM DESIGN DOC: the exact research question or questions Paper 1 answers. The README sentence is a placeholder written without the design doc and must not be reused unless the design doc matches it.]

Paragraph on the approach: [FROM DESIGN DOC: summary of the benchmark and the experiments assigned to Paper 1.]

Contributions:

- [FROM DESIGN DOC: contribution]
- [FROM DESIGN DOC: contribution]
- [FROM DESIGN DOC: contribution]

Paragraph on claims not made: [FROM DESIGN DOC: the list of claims the design doc says the project does not make, if it has one.]

## Related work

Only papers cited in the design doc, each with its arXiv ID. Citations the design doc lists as unverified carry `[VERIFY]`.

Subsection: [FROM DESIGN DOC: first related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 1 adds.]

Subsection: [FROM DESIGN DOC: second related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 1 adds.]

Subsection: [FROM DESIGN DOC: third related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 1 adds.]

## Method

[FROM DESIGN DOC: definitions used throughout, such as current value, stale value and rival answers.]

Subsection, behavioural measurement: [FROM DESIGN DOC: how answers are scored. Code: `rc/run/score.py`, `rc/run/parse.py`.]

Subsection, representation analysis: [FROM DESIGN DOC: probing method. Code: `rc/exp/e1_probes.py`.]

Subsection, causal interventions: [FROM DESIGN DOC: interchange intervention method and how token positions are aligned across matched variants. Code: `rc/exp/e2_interchange.py`, `rc/exp/e2b_timing.py`, `rc/gen/align.py`, `rc/run/das.py`.]

Subsection, decision rule: [FROM DESIGN DOC: the triad decision rule, copied once frozen in `prereg/triad_rule.md`.]

Subsection, method validation on toy models: [FROM DESIGN DOC: whether and how planted-mechanism toy models are part of Paper 1. Code: `rc/toy/`.]

[FROM DESIGN DOC: which of the remaining experiments (E3, E5, E5b, E6) belong to Paper 1, and their method text.]

## Benchmark

[FROM DESIGN DOC: name and purpose of the StaleState-Py benchmark.]

Subsection, program families: [FROM DESIGN DOC: description of each family.]

Subsection, factors: [FROM DESIGN DOC: the factor grid. The tier configs in `configs/gen/` hold the values; quote them here only if the design doc states the same values.]

Subsection, ground truth: [FROM DESIGN DOC: labels come from executing the generated programs, never from an LLM. Code: `rc/gen/oracle.py`.]

Subsection, rivals and distinctness: [FROM DESIGN DOC: how rival answers are built and checked to be distinct. Code: `rc/gen/rivals.py`, `rc/gen/distinct.py`.]

Subsection, matched triads: [FROM DESIGN DOC: how triads are built. Code: `rc/gen/triads.py`.]

Subsection, splits and sealing: [FROM DESIGN DOC: split definitions, leakage checks, and the sealed test and reserve sets. Code: `rc/gen/splits.py`, `rc/analysis/sealed.py`.]

Table shell, benchmark summary:

| Family | Description | Items (dev) | Items (sealed test) |
|---|---|---|---|
| [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM GATE G?: item counts] | [FROM GATE G?: item counts] |

## Experimental setup

Subsection, models: [FROM DESIGN DOC: models used in Paper 1, their roles, and revisions. Revisions are pinned in `configs/models/` at the step the design doc names.]

Subsection, prompting: [FROM DESIGN DOC: the prompt format, copied once frozen in `prereg/prompt.yaml`.]

Subsection, preregistration: [FROM DESIGN DOC: what is frozen before data is seen, and the gates. Files: `prereg/gates.yaml`, `prereg/thresholds.yaml`, `prereg/ledger.jsonl`.]

Subsection, statistics: [FROM DESIGN DOC: estimands, intervals and multiple-comparison handling. Code: `rc/analysis/stats.py`.]

Subsection, compute and reproducibility: [FROM DESIGN DOC: compute plan.] Every run writes a manifest with the git commit, config hash, ledger hash, lock-file hash and seeds (`rc/common/manifest.py`).

## Results

No results exist. This section holds shells only.

Table shell, behavioural competence:

| Model | Condition | Accuracy | Interval |
|---|---|---|---|
| [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM GATE G?: competence] | [FROM GATE G?: competence] |

Table shell, probe readout:

| Model | Layer | Target | Probe score | Control score |
|---|---|---|---|---|
| [FROM DESIGN DOC] | [FROM GATE G?: probes] | [FROM DESIGN DOC] | [FROM GATE G?: probes] | [FROM GATE G?: probes] |

Table shell, interchange interventions and triad rule:

| Model | Site | Effect on answer | Triad rule verdict |
|---|---|---|---|
| [FROM DESIGN DOC] | [FROM GATE G?: interchange] | [FROM GATE G?: interchange] | [FROM GATE G?: triad rule] |

Figure shell: [FROM DESIGN DOC: figure description.] Data: [FROM GATE G?: ...].

Figure shell: [FROM DESIGN DOC: figure description.] Data: [FROM GATE G?: ...].

[FROM DESIGN DOC: any further table or figure the design doc plans for Paper 1.]

## Limitations

- [FROM DESIGN DOC: limitation]
- [FROM DESIGN DOC: limitation]
- [FROM DESIGN DOC: limitation]

## References

[FROM DESIGN DOC: one entry per cited paper, with arXiv ID. Unverified entries carry `[VERIFY]`.]
