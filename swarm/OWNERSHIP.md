# OWNERSHIP (single-agent run; roles are hats, not processes)
data: rc/grading/evaluator.py rc/data/skins.py rc/data/workers.py rc/data/extra.py rc/data/swebp.py rc/data/screen.py rc/data/splits.py
pipeline: rc/render/* rc/score/* rc/store/* rc/config.py rc/campaign.py rc/cli.py
interp: rc/model/* rc/interp/* rc/train/*
analysis: rc/analysis/*
verifier+redteam: tests/*, tests/independent/*, swarm/VERIFICATION_LOG.md, swarm/ALTERNATIVES.md
