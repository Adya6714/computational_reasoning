# Paper 2 draft (skeleton)

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: BLOCKED. The design doc (https://claude.ai/artifact/N9GrNjjgagRkKByhx3e63U) could not be read from the drafting environment, and its text is not in the repository. This file is therefore a structural skeleton only. It contains no claims, no citations and no numbers. Every slot below says what must be copied in from the design doc once the PI supplies its text. See the pull request for the open questions, including which experiments belong to Paper 2.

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

[FROM DESIGN DOC: one sentence on the problem Paper 2 addresses.]
[FROM DESIGN DOC: one sentence on how Paper 2 builds on Paper 1.]
[FROM DESIGN DOC: one or two sentences on the method.]
We find that [RESULT].
We further find that [RESULT].
[FROM DESIGN DOC: one sentence on what the result means, worded so it holds whichever way the gates come out.]

## Introduction

Paragraph on motivation: [FROM DESIGN DOC: motivation for Paper 2.]

Paragraph on the research question: [FROM DESIGN DOC: the exact research question or questions Paper 2 answers.]

Paragraph on the approach: [FROM DESIGN DOC: summary of the experiments assigned to Paper 2.]

Contributions:

- [FROM DESIGN DOC: contribution]
- [FROM DESIGN DOC: contribution]
- [FROM DESIGN DOC: contribution]

Paragraph on claims not made: [FROM DESIGN DOC: the list of claims the design doc says the project does not make, if it has one.]

## Related work

Only papers cited in the design doc, each with its arXiv ID. Citations the design doc lists as unverified carry `[VERIFY]`.

Subsection: [FROM DESIGN DOC: first related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 2 adds.]

Subsection: [FROM DESIGN DOC: second related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 2 adds.]

Subsection: [FROM DESIGN DOC: third related-work theme.]
[FROM DESIGN DOC: what prior work covers.] [CITE: ...]
[FROM DESIGN DOC: what Paper 2 adds.]

## Method

[FROM DESIGN DOC: definitions carried over from Paper 1, restated briefly.]

Subsection, training arms: [FROM DESIGN DOC: if training is part of Paper 2, the arms, their data and their adapters. Code: `rc/exp/e4_train.py`.]

Subsection, attribution: [FROM DESIGN DOC: if attribution is part of Paper 2, the method. Code: `rc/exp/e5_attrib.py`.]

Subsection, composition: [FROM DESIGN DOC: if composition is part of Paper 2, the method. Code: `rc/exp/e5b_compose.py`.]

Subsection, policy-level experiment: [FROM DESIGN DOC: if the policy experiment is part of Paper 2, the method. Code: `rc/exp/e6_policy.py`.]

Subsection, measuring change in the mechanism: [FROM DESIGN DOC: how the Paper 1 measurements (probes, interventions, triad rule) are reused to compare models before and after training.]

Subsection, decision rule: [FROM DESIGN DOC: the decision rule for Paper 2, copied once frozen in `prereg/`.]

## Benchmark

[FROM DESIGN DOC: which parts of StaleState-Py Paper 2 uses, and anything it adds beyond Paper 1.]

Subsection, training and evaluation data: [FROM DESIGN DOC: which splits are used for training and which for evaluation, and how leakage is prevented. Code: `rc/gen/splits.py`, `rc/analysis/sealed.py`.]

Subsection, held-out conditions: [FROM DESIGN DOC: held-out operators or other held-out factors used to test generalisation. The tier configs in `configs/gen/` hold the values; quote them here only if the design doc states the same values.]

Subsection, ground truth: [FROM DESIGN DOC: labels come from executing the generated programs, never from an LLM. Code: `rc/gen/oracle.py`.]

Table shell, data summary:

| Split | Role in Paper 2 | Items |
|---|---|---|
| [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM GATE G?: item counts] |

## Experimental setup

Subsection, models: [FROM DESIGN DOC: base models and trained variants for Paper 2, and revisions. Revisions are pinned in `configs/models/` at the step the design doc names.]

Subsection, training details: [FROM DESIGN DOC: training procedure and the hyperparameters the design doc fixes.]

Subsection, prompting: [FROM DESIGN DOC: the prompt format, copied once frozen in `prereg/prompt.yaml`.]

Subsection, preregistration: [FROM DESIGN DOC: what is frozen before data is seen, and the gates. Files: `prereg/gates.yaml`, `prereg/thresholds.yaml`, `prereg/ledger.jsonl`.]

Subsection, statistics: [FROM DESIGN DOC: estimands, intervals, seeds and multiple-comparison handling. Code: `rc/analysis/stats.py`.]

Subsection, compute and reproducibility: [FROM DESIGN DOC: compute plan and spend approval.] Every run writes a manifest with the git commit, config hash, ledger hash, lock-file hash and seeds (`rc/common/manifest.py`).

## Results

No results exist. This section holds shells only.

Table shell, behaviour after training:

| Model | Training arm | Condition | Accuracy | Interval |
|---|---|---|---|---|
| [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM GATE G?: ...] | [FROM GATE G?: ...] |

Table shell, mechanism before and after training:

| Model | Training arm | Measurement | Before | After | Difference |
|---|---|---|---|---|---|
| [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM DESIGN DOC] | [FROM GATE G?: ...] | [FROM GATE G?: ...] | [FROM GATE G?: ...] |

Figure shell: [FROM DESIGN DOC: figure description.] Data: [FROM GATE G?: ...].

Figure shell: [FROM DESIGN DOC: figure description.] Data: [FROM GATE G?: ...].

[FROM DESIGN DOC: any further table or figure the design doc plans for Paper 2.]

## Limitations

- [FROM DESIGN DOC: limitation]
- [FROM DESIGN DOC: limitation]
- [FROM DESIGN DOC: limitation]

## References

[FROM DESIGN DOC: one entry per cited paper, with arXiv ID. Unverified entries carry `[VERIFY]`.]
