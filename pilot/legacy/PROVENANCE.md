# Legacy Pilot Provenance

## Source

- ChatGPT session, 3 Dec 2026
- Zip: `Computational_Reasoning_Pilot.zip`
- Zip sha256: `baf5e283ca42929802d1920347978336f317dbc88c5b78a16444926169cd9ffa`

### File sha256

| File | sha256 |
|------|--------|
| `pilot.py` | `8f3448424c69107f64df60952e2d78ef8d9c538ed1852c9fb6477145576f8b85` |
| `README.md` | `fa0c10ad9c21473b896b7b732b60231bbe84a67e390efa4f0f9656d18c2a203f` |
| `requirements.txt` | `935f70c5ac7146b8e7b06094b814b4fd1835df107081716dc1dd1b1154a6226c` |
| `results/oracle.json` | `fa02c81f9a86af542fd9887687d3215bdd8a640af820a50f0bab9f823fd487c2` |
| `results/constant.json` | `e9928260ca8246e831fd377fe3ae2494f1b7b573be5205406530d399a6953092` |
| `results/random.json` | `27376c6c59238fa96c8967738d0df7848bb2e9223c705d2ff501850b62c14515` |

## What it verified

- Oracle: 18/18
- Always-A (constant): 6/18
- Seed-614 random: 10/18
- Strict letter parser
- Deterministic fixture scoring
- JSON output with exclusive file creation

## What it did NOT verify

- No Pythia or Qwen run (torch/transformers were missing and the checkpoint request timed out)
- No hooks
- No real issues
- No benchmark code

## Rule

Legacy code is reference only. New code lives in `rc/`. Do not edit files here.
