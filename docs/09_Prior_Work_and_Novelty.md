# 09 · Prior Work and Novelty Boundaries

Status: citations below come from the design review of early December 2026 and were **not re-verified in this documentation pass**. Rerun the novelty check against the exact claim the results support before submission.

---

## 1. Nearest overlaps

| Work | What it already covers | What RC must add |
|---|---|---|
| **TrajDebug** (EMNLP Findings 2026; ACL Anthology 2026.findings-emnlp.437) | Traces whether errors in agent trajectories are resolved or contribute to terminal failure; benchmark includes manually annotated SWE-Bench Pro and τ²-Bench trajectories | Forecast the agent's **next use of its own mistaken diagnosis**, before the action, using a state whose causal role was established independently |
| **Executable Prefix Values for Locating Agent Failures** (arXiv 2610.17633) | Restarts open agents from reconstructed SWE-bench Verified states to estimate eventual success; shows judge-assigned "first mistake" labels can mislead | Show which **specific dependency** changes the next action; compare our forecast with sampled continuations on a cost-matched subset |
| **Doomed from the Start** (arXiv 2607.06503) and **Beyond the Black Box** (pre-action tool-use probes with ablation) | Hidden-state probes predict eventual agent failure; pre-action probes and feature ablations on tool decisions | Beat a comparable generic probe at the same cutoff; show changing the state moves the decision **selectively for the affected entity** |
| **Repeat or Retrieve?** (ICLR 2027 submission, under review) | Source-vs-copy interventions; training-dependent changes in source reliance | Hold overall reliability fixed; test whether training changes how a model **combines an observed value with the code that consumes it** |
| **Learning Mechanics open questions** (Directions 4 and 10) | Frames comparing what differently trained models learned, and compositionality | Functional comparison: identical items, controlled interventions, profiles across training arms |

## 2. Claims we must not make

- First to trace coding-agent errors through repository tasks.
- First to predict agent failure from hidden states.
- First to do source swapping / activation patching on agent decisions.
- Novelty from benchmark replay or checkpoint curves alone.
- "The agent updated its internal model of the repository."
- Fundamental units of learning in large models.

## 3. Candidate gap (hypothesis, not established)

The combination of (1) a dependency-specific causal test, (2) a prospective forecast on spontaneous repository mistakes against same-cutoff baselines, and (3) a randomized training experiment that distinguishes which internal computation changed. The search so far cannot establish priority across the whole literature.

## 4. Before-submission checklist

- [ ] Literature search rerun with the exact supported claim
- [ ] Each citation checked against primary source
- [ ] Related-work section states what each overlap already shows
- [ ] Novelty claim limited to what the results support
