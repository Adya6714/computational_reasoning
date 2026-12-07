# Paper 2 draft (skeleton)

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: SKELETON. The design text is now in the repository at [docs/design_v1.1.md](../../docs/design_v1.1.md). Every slot below points to the section of that file it must be written from. No prose, citations or numbers have been copied in yet, so this file still contains no claims. The design doc assigns E4, E5A, E5B and the toy track to Paper 2 (see "Claims and novelty" and the budget table in "Budget under Rs 10,000"); E6 is a separate product claim.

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

- [DESIGN: "Claims and novelty" > Paper 2 target sentence]
- [DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "The four components"]
- [DESIGN: "Verdict and what changed" > first paragraph]

## Abstract

[DESIGN: "Claims and novelty" > Paper 2 (learning; RQ4), for the problem.]
[DESIGN: "Verdict and what changed" > first paragraph, for how Paper 2 builds on Paper 1.]
[DESIGN: "Experiments: protocols and gates" > E4 and E5A, and "Mechanistic decomposition of use (E5 attribution)" > "Three converging methods", for the method.]
We find that [RESULT].
We further find that [RESULT].
[DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "Predicted signatures (hypotheses, not results)", for what the result means whichever way the gates come out.]

## Introduction

Paragraph on motivation: [DESIGN: "Verdict and what changed" and "Claims and novelty" > rows C3 and C4.]

Paragraph on the research question: [DESIGN: "Claims and novelty" > Paper 2 (learning; RQ4).]

Paragraph on the approach: [DESIGN: "Experiments: protocols and gates" > E4, E5A, E5B and "T. Toy model with planted ground truth (validates E5 attribution)".]

Contributions:

- [DESIGN: "Claims and novelty" > row C4, the headline of Paper 2]
- [DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "Three converging methods"]
- [DESIGN: "Learning Mechanics: three falsifiable contributions"]

Paragraph on claims not made: [DESIGN: "Claims and novelty" > "Do not write, anywhere" and "Scope of each claim (PENDING-PI)". In particular E5 is interpretable only after E4 shows a repeatable cue-free recovery gain.]

## Related work

Only papers cited in the design doc, each with its arXiv ID. Citations the design doc lists as unverified carry `[VERIFY]`.

Subsection, cue training and recovery: [DESIGN: "Claims and novelty" > row C3.] [CITE: ...]
[DESIGN: "Experiments: protocols and gates" > E4, for what Paper 2 adds.]

Subsection, decomposing a training effect into components: [DESIGN: "Claims and novelty" > row C4.] [CITE: ...]
[DESIGN: "Mechanistic decomposition of use (E5 attribution)", for what Paper 2 adds.]

Subsection, similarity of trained models and features: [DESIGN: "Claims and novelty" > row C6, and "Learning Mechanics: three falsifiable contributions" > Directions 4, 10 and 12.] [CITE: ...]
[DESIGN: "Learning Mechanics: three falsifiable contributions", for what Paper 2 adds. Use the phrase "contributes a falsifiable instance", not "resolves".]

## Method

[DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Oracle and distinctness" and "Worked example: the donor triad", restated briefly from Paper 1.]

Subsection, training arms: [DESIGN: "Experiments: protocols and gates" > "E4. Train for recovery (RQ4)".] Code: `rc/exp/e4_train.py`.

Subsection, attribution: [DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "The four components" and "Three converging methods", and "E5A. What training changed (RQ4; core learning experiment)".] Code: `rc/toy/attrib.py` for the toy validation; the E5 module is not yet in the repository.

Subsection, composition: [DESIGN: "Experiments: protocols and gates" > "E5B. New downstream operation (RQ2 and RQ4; compositionality)".]

Subsection, policy-level experiment: [DESIGN: "Experiments: protocols and gates" > "E6. Reliability layer (product)". The design doc treats E6 as a separate, smaller claim; confirm with the PI whether it appears in Paper 2.]

Subsection, toy validation: [DESIGN: "Experiments: protocols and gates" > "T. Toy model with planted ground truth (validates E5 attribution)".] Code: `rc/toy/`.

Subsection, measuring change in the mechanism: [DESIGN: "Experiments: protocols and gates" > E5A, reusing the E1 probes and E2 triad from "Worked example: the donor triad".]

Subsection, decision rule: [DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "Predicted signatures (hypotheses, not results)". A component is claimed only when at least two of three methods agree. Copy once frozen in `prereg/`.]

## Benchmark

[DESIGN: "Benchmark: StaleState-Py plus two anchors", for the parts Paper 2 uses.]

Subsection, training and evaluation data: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Splits, scoring and data contract" and "Experiments: protocols and gates" > E4.] Code: `rc/gen/splits.py`, `rc/analysis/sealed.py`.

Subsection, held-out conditions: [DESIGN: "Worked example: the donor triad" > "Why held-out operators are required". The tier configs in `configs/gen/` hold the values; quote them here only if the design doc states the same values.]

Subsection, ground truth: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Oracle and distinctness". Labels come from executing the generated programs, never from an LLM.] Code: `rc/gen/oracle.py`.

Table shell, data summary:

| Split | Role in Paper 2 | Items |
|---|---|---|
| [DESIGN: "Splits, scoring and data contract"] | [DESIGN: "E4. Train for recovery (RQ4)"] | [FROM GATE G?: item counts] |

## Experimental setup

Subsection, models: [DESIGN: "Experiments: protocols and gates" > the "Models." paragraph and E4.] Revisions are pinned in `configs/models/`.

Subsection, training details: [DESIGN: "Experiments: protocols and gates" > "E4. Train for recovery (RQ4)" and "Statistics, pre-registration and reproducibility" > "Reproducibility".] The PI decisions on optimizer, gate direction and the SHUF arm are applied in `rc/exp/e4_train.py`.

Subsection, prompting: [DESIGN: "Benchmark: StaleState-Py plus two anchors" > "Splits, scoring and data contract", copied once frozen in `prereg/prompt.yaml`.] Code: `rc/run/prompts.py`.

Subsection, preregistration: [DESIGN: "Statistics, pre-registration and reproducibility" > "Pre-registration ledger".] Files: `prereg/gates.yaml`, `prereg/thresholds.yaml`, `prereg/ledger.jsonl`.

Subsection, statistics: [DESIGN: "Statistics, pre-registration and reproducibility" > "Estimands", "Multiplicity and selection" and "Sample size".] Code: `rc/analysis/stats.py`.

Subsection, compute and reproducibility: [DESIGN: "Budget under Rs 10,000" and "Statistics, pre-registration and reproducibility" > "Reproducibility".] Every run writes a manifest with the git commit, config hash, ledger hash, lock-file hash and seeds (`rc/common/manifest.py`).

## Results

No results exist. This section holds shells only.

Table shell, behaviour after training:

| Model | Training arm | Condition | Accuracy | Interval |
|---|---|---|---|---|
| [DESIGN: "E4. Train for recovery (RQ4)"] | [DESIGN: "E4. Train for recovery (RQ4)"] | [DESIGN: "E4. Train for recovery (RQ4)"] | [FROM GATE G2: ...] | [FROM GATE G2: ...] |

Table shell, mechanism before and after training:

| Model | Training arm | Measurement | Before | After | Difference |
|---|---|---|---|---|---|
| [DESIGN: "E5A. What training changed"] | [DESIGN: "E4. Train for recovery (RQ4)"] | [DESIGN: "E5A. What training changed"] | [FROM GATE G?: ...] | [FROM GATE G?: ...] | [FROM GATE G?: ...] |

Table shell, component attribution: [DESIGN: "Mechanistic decomposition of use (E5 attribution)" > "Three converging methods".] Data: [FROM GATE G?: ...].

Figure shell: composition on new downstream operations. [DESIGN: "E5B. New downstream operation (RQ2 and RQ4; compositionality)".] Data: [FROM GATE E5B: ...].

## Limitations

- [DESIGN: "Claims and novelty" > "Scope of each claim (PENDING-PI)"]
- [DESIGN: "Adversarial review"]
- [DESIGN: "Verdict and what changed" > "What the Pythia record actually says"]

## References

[DESIGN: "Claims and novelty" > claims table and the "Unverified citations to check" list. One entry per cited paper, with arXiv ID. Unverified entries carry `[VERIFY]`.]
