"""Run configuration hashing and documented run-config fields.

Checklist item 2.4 fills load/validate of ``configs/runs/*.yaml`` and run IDs.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations

import hashlib
import json

# Run-config fields from checklist item 2.4:
# - dataset/split hash
# - code commit
# - backend
# - model and tokenizer revision
# - chat template hash
# - dtype
# - device
# - seeds
# - decoding params
# - token limits
# - prompt version
# - scorer version
# Run ID format: YYYYMMDD-HHMM-<name>-<short config hash>


def config_hash(d: dict) -> str:
    """Return sha256 of canonical JSON (sorted keys, no whitespace)."""
    payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
