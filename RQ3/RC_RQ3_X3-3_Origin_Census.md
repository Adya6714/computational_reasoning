# Experimental Protocol X3-3: Origin Census: "Present but Not Selected" vs "Never Computed"

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** 29 Nov register says MODIFY ("one origin attribute measured inside PROG-E2"). RQ3-PI-01 keeps it as a standalone design.
  - **Proposal:** the cheap arm (Section 2, Stage 1) runs inside X3-1 on the same events; the full arm (Stages 2 and 3) is the standalone experiment.
- **Maps to:** RQ3 dossier R3-2 / U2.
- **Strongest link to RQ1:** E3 provenance/correctness; E1 value format.
- **Depends on:** X3-0 pass; X3-1 harvest; RQ1 E1 value-subspace instruments (shared).

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "Among model M1's natural multi-step errors, X% are cases where the correct value is causally present inside the model but not selected at readout, Y% where it arrives too late, Z% where it is overwritten, and the rest where it is never computed. 'Present-not-selected' errors are [more / not more] likely to be recovered later." |
| **Question** | When the model writes a wrong value, did it fail to *compute* the right one, or did it compute it and fail to *use* it? |
| **How it serves RQ3** | This is RQ3's "how do computational errors **arise**", answered mechanistically. It is also the bridge to "recovered from": a present-but-not-selected value is the most plausible source of later recovery |
| **Benchmarks** | B-DGEN (core, with operation-slip and selection traps); B-FEXEC mechanistic subset; CICM-style updates as an anchor for the stale type |
| **Tools to build** | Value-subspace fitter (constrained, shared with RQ1 E1); readout-layer rescue; back-patching (timing); attention redirection (selection); origin-classification rule |

---

## 1. Scientific objective

**Background.**
- **Present-not-selected** is shown per failure type:
  - **Guo et al.:** stale binding; probes read the current value at about 82 to 85% while the model outputs the old one; late-layer replacement recovers 78% of the gap; routing fix 16 → 95% (F).
  - **Sun et al.:** the true digit is decodable on wrong arithmetic steps (F).
  - **Biran et al.:** the first hop is resolved too late; back-patching fixes 32 to 66% with an oracle layer choice (F).
  - **Kudo App. B.2:** the correct value appears in earlier decoding steps before a wrong one (F).
- **Not shown:** a census across error types within one model, using causal rather than probe evidence, on multi-step computation.

**Origin classes (operational).**

| Class | Definition | Causal test |
|---|---|---|
| O-NS, present-not-selected | v is causally present at or before the readout layers at W, but the emitted token is v′ | Patching only the **readout band** at W from a matched correct run rescues the output; patching the **upstream band** is unnecessary (upstream already carries v: interchange from a v-run changes nothing upstream) |
| O-LATE, computed too late | v appears only in layers after the readout band | Back-patching a later-layer state into an earlier layer at W rescues; the upstream state at the normal layers does not carry v |
| O-OVR, overwritten | v is present mid-stack, then replaced by v′ in later layers | Value trajectory across layers (value probe plus interchange) shows v then v′; ablating the late components that write v′ rescues |
| O-NC, never computed | v is not causally present at any layer at W | No band rescue beyond controls; upstream interchange from a v-run is needed to rescue (the inputs to the step must change) |

**Hypotheses.**
- **H3a:** a substantial share of natural slips in multi-step arithmetic are O-NS or O-LATE, not O-NC.
- **H3b:** O-NS and O-LATE events are recovered downstream more often than O-NC events. This links to X3-1.
- **H3c:** the class distribution differs by error type (operation slip vs operand selection vs stale value). This links to X3-5.

**Competing explanations.**
- **Rescue by damage:** readout-band patches rescue by overwriting with the donor's answer, not by restoring selection.
  - Control: patch from a donor with a *different* correct value v‴. A true O-NS rescue yields v; a damage rescue yields v‴.
- **Probe decodability without causal presence** (Villuri; Shalev Merin). Handled by requiring interchange, not probes.
- **Copy of inputs read as a computed value** (Shalev Merin). Handled by minimal pairs where the inputs are identical and only the computed value differs.

**Intended inference:** a causal origin census for M1 on the tested families; class-specific recovery rates.

## 2. Design overview

- **Unit:** natural error event (from X3-1) with a matched correct run of the same item at the same node.
- **Stage 1 (cheap, runs inside X3-1):** layer-wise value trajectory at W.
  - Logit lens and tuned lens for discovery only.
  - Constrained value-subspace readout (linear, low-rank) fitted on correct runs.
  - Outputs a provisional class.
- **Stage 2 (standalone causal tests):**
  - readout-band rescue;
  - upstream-band interchange;
  - back-patching (layer ℓ_late → ℓ_early);
  - late-component ablation for O-OVR;
  - each with the v‴-donor specificity control.
- **Stage 3:** link classes to downstream fate (recovered vs propagated), within item where possible.
- **Factors:** error type (operation slip, operand selection, stale value; planted by G1); thinking mode; task family.

## 3. Data and sampling

- **Benchmarks:** B-DGEN with error-type traps (shared with X3-5); B-FEXEC mechanistic subset; CICM-style update items (anchor: Guo's result should replicate as O-NS for stale values).
- **Events:** natural events from X3-1 with a matched correct run. A count target per error type is set by pilot.
- **Splits:**
  - discovery: band boundaries, subspace fitting;
  - confirmation: census.

**Tools and code to build**

| Tool | Work |
|---|---|
| Value-subspace fitter (shared with RQ1 E1) | Linear or low-rank map fitted on correct runs, per layer, held-out values; random-init and random-subspace controls |
| Band definition script | Chooses readout and upstream bands on discovery (from where the correct-run value becomes stable) |
| Back-patching module | Biran-style ℓ_late → ℓ_early at W |
| Late-component ablation | Resample ablation of the top attributed MLP/heads in the late band; conditional co-ablation (Phi-4 redundancy warning: Agarwal et al.) |
| Origin classifier (rule-based, new) | Maps Stage 2 outcomes to O-NS, O-LATE, O-OVR, O-NC or undetermined |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| v‴-donor (different correct value) | Rescue by overwriting, not restoring |
| Random-direction / random-site patches | Generic perturbation |
| Random-init model through the subspace pipeline | Vacuous subspace (Sutter) |
| Minimal pairs (identical inputs, different computed value) | Copied input read as computed |
| Correct runs through the same tests | Band patches that change correct outputs (break rate) |
| Guo-style stale items | Positive control: stale errors should classify as O-NS |

## 5. Measurements

- **Rescue rate per band:** fraction of events whose output becomes v (not v‴, not v′).
- **Class assignment per event;** census proportions with CIs.
- **Layer of first stable v** in correct vs error runs.
- **Downstream recovery rate per class** (from X3-1 outcomes).

## 6. Analysis plan

- **Primary:** census proportions with item-clustered CIs (H3a).
- **Primary:** recovery rate by class, as a mixed-effects logistic with class as predictor and no-CoT solvability as covariate (H3b).
- **Secondary:** class by error type (H3c, shared with X3-5); thinking mode effect.
- **Robustness:** band boundaries ±2 layers; mean vs resample ablation.

## 7. Power and feasibility

- **Missing inputs:** events per error type; the rescue-rate variance.
- **Compute [planning assumption]:** 5 to 10 A100-40GB hours (several patch sweeps per event).
- **Risk:** small per-type cells. If needed, pool the types for H3a and report per type as exploratory.

## 8. Falsification criteria and decision gates

**Pre-checks:**
- X3-0 passed;
- the Guo-style positive control classifies as O-NS;
- the v‴ control behaves as specified.

| Hypothesis | Supports | Contradicts | Inconclusive |
|---|---|---|---|
| H3a | O-NS + O-LATE share above a PI-set fraction with CI excluding it | O-NC dominant (CI) | Many undetermined |
| H3b | Recovery higher for O-NS/O-LATE than O-NC (CI excludes 0) | Equivalent within margin | Wide CI |

## 9. Reproducibility checklist

Record:
- band definitions and discovery script;
- subspace weights;
- event IDs;
- donor IDs (v and v‴);
- all patch outputs;
- class rules version.

## 10. Risks and open decisions

- **Multi-token values blur the "readout layer".** Restrict to single-digit values.
- **Redundancy across layers may make bands non-separable** (Agarwal et al., Phi-4). Report "undetermined" rather than forcing a class.
- **Construct overlap with RQ1 E3 (correctness attachment).** Proposal: share data; RQ1 reports representation, RQ3 reports error origin.
- **Register conflict:** standalone vs inside PROG-E2 (needs PI decision).

## 11. PI approval checklist

- [ ] Four origin classes and their causal definitions
- [ ] Stage 1 inside X3-1; Stages 2 and 3 standalone (resolves the register conflict)
- [ ] Error-type traps shared with X3-5
- [ ] Guo-style positive control
- [ ] Data sharing with RQ1 E1 and E3

## Key references
- Guo et al. 2609.38866.
- Sun, Stolfo & Sachan (EMNLP 2025).
- Biran et al. (EMNLP 2024).
- Kudo et al.
- Agarwal, Tariq J. & Rajbhar 2611.07478.
- Shalev Merin 2610.28498.
- Villuri et al. 2609.04582.
- RQ3 dossier §3.2 and U2.
