"""P1 GPU-host preflight (no generation, no downloads by default).

Checks snapshot completeness, CUDA/VRAM/RAM/disk, dependency versions,
frozen input fingerprints, output directory safety, and historical prompt config.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import ROOT
from rc.exp.phase1.p1_backend import CHECKPOINT_SPEC, MAX_NEW_TOKENS, PROMPT_ID
from rc.exp.phase1.snapshot_resolve import SnapshotResolveError, resolve_model_yaml_snapshot

PILOT_MODELS = tuple(spec["model"] for spec in CHECKPOINT_SPEC.values())


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    required: bool = True


@dataclass
class PreflightReport:
    ok: bool
    checks: list[CheckResult] = field(default_factory=list)
    env: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [asdict(c) for c in self.checks],
            "env": self.env,
        }


def _disk_gb(path: Path) -> dict[str, float]:
    usage = shutil.disk_usage(path)
    return {
        "total_gb": usage.total / (1024**3),
        "used_gb": usage.used / (1024**3),
        "free_gb": usage.free / (1024**3),
    }


def _ram_gb() -> float | None:
    try:
        if sys.platform == "linux":
            meminfo = Path("/proc/meminfo").read_text()
            for line in meminfo.splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024**2)
        import psutil  # optional

        return psutil.virtual_memory().available / (1024**3)
    except Exception:
        return None


def check_snapshots(*, allow_download: bool = False) -> list[CheckResult]:
    out: list[CheckResult] = []
    for ckpt, spec in CHECKPOINT_SPEC.items():
        name = str(spec["model"])
        rev = str(spec["revision"])
        try:
            path = resolve_model_yaml_snapshot(name, allow_download=allow_download)
            out.append(
                CheckResult(
                    f"snapshot:{ckpt}",
                    True,
                    f"{name}@{rev[:12]}… path={path}",
                )
            )
        except SnapshotResolveError as exc:
            out.append(CheckResult(f"snapshot:{ckpt}", False, str(exc)))
    return out


def check_cuda() -> list[CheckResult]:
    out: list[CheckResult] = []
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        out.append(CheckResult("cuda_available", cuda, f"torch.cuda.is_available={cuda}"))
        if cuda:
            props = torch.cuda.get_device_properties(0)
            vram = props.total_memory / (1024**3)
            out.append(
                CheckResult(
                    "vram",
                    vram >= 35.0,
                    f"device={props.name} total_vram_gb={vram:.1f} (need ≥35 for 7B bf16 + headroom)",
                )
            )
        else:
            out.append(CheckResult("vram", False, "no CUDA device", required=True))
    except Exception as exc:
        out.append(CheckResult("cuda_available", False, f"torch import/CUDA check failed: {exc}"))
    return out


def check_dependencies() -> list[CheckResult]:
    out: list[CheckResult] = []
    try:
        import transformers

        ver = transformers.__version__
        # Olmo3 requires >= 4.57.0
        parts = [int(x) for x in ver.split(".")[:3]]
        ok = tuple(parts) >= (4, 57, 0)
        out.append(CheckResult("transformers", ok, f"version={ver} (need >=4.57.0)"))
    except Exception as exc:
        out.append(CheckResult("transformers", False, str(exc)))
    try:
        import torch

        out.append(CheckResult("torch", True, f"version={torch.__version__}"))
    except Exception as exc:
        out.append(CheckResult("torch", False, str(exc)))
    try:
        import safetensors

        out.append(CheckResult("safetensors", True, f"version={safetensors.__version__}"))
    except Exception as exc:
        out.append(CheckResult("safetensors", False, str(exc)))
    return out


def check_prompt_config() -> list[CheckResult]:
    out: list[CheckResult] = []
    out.append(CheckResult("prompt_id", PROMPT_ID == "P1b", f"prompt_id={PROMPT_ID}"))
    out.append(CheckResult("max_new_tokens", MAX_NEW_TOKENS == 8, f"max_new_tokens={MAX_NEW_TOKENS}"))
    # Campaign alignment
    for ckpt, want_tmpl in (("SFT", "dpo"), ("DPO", None), ("final", "native")):
        got = CHECKPOINT_SPEC[ckpt]["prompt_template"]
        ok = got == want_tmpl
        out.append(
            CheckResult(
                f"prompt_template:{ckpt}",
                ok,
                f"got={got!r} want={want_tmpl!r} (matches exec_status_olmo3-7b-think*)",
            )
        )
    return out


def check_frozen_inputs(panel_dir: Path, predictor_dir: Path | None = None) -> list[CheckResult]:
    from rc.analysis.p1.paths import default_paths

    out: list[CheckResult] = []
    pilot = panel_dir / "pilot" / "items.jsonl.zst"
    roster = panel_dir / "pilot" / "roster.csv"
    if pilot.exists():
        out.append(CheckResult("pilot_items", True, f"sha256={sha256_file(pilot)}"))
    else:
        out.append(CheckResult("pilot_items", False, f"missing {pilot}"))
    if roster.exists():
        out.append(CheckResult("pilot_roster", True, f"sha256={sha256_file(roster)}"))
    else:
        out.append(CheckResult("pilot_roster", False, f"missing {roster}"))

    pred_dir = predictor_dir or (default_paths().output_dir / "predictors")
    pred = pred_dir / "predictors.json"
    if not pred.exists():
        alt = default_paths().output_dir / "readiness" / "predictors" / "predictors.json"
        pred = alt if alt.exists() else pred
    if pred.exists():
        payload = json.loads(pred.read_text())
        out.append(
            CheckResult(
                "predictors",
                True,
                f"sha256={sha256_file(pred)} fingerprint={payload.get('fingerprint_sha256')}",
            )
        )
    else:
        out.append(CheckResult("predictors", False, f"missing {pred}"))
    return out


def check_output_dir(out_dir: Path) -> list[CheckResult]:
    out: list[CheckResult] = []
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        # Allow resume; warn but OK if stage dirs look like pilot
        out.append(
            CheckResult(
                "output_dir",
                True,
                f"exists and non-empty (resume allowed): {out_dir}",
                required=False,
            )
        )
    else:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            out.append(CheckResult("output_dir", True, f"writable {out_dir}"))
        except OSError as exc:
            out.append(CheckResult("output_dir", False, str(exc)))
    return out


def check_disk() -> list[CheckResult]:
    out: list[CheckResult] = []
    home = _disk_gb(Path("/home") if Path("/home").exists() else Path.home())
    tmp = _disk_gb(Path("/tmp") if Path("/tmp").exists() else Path("."))
    # Historical: /home had ~1.6 GB free — prefer /tmp for caches/outputs
    out.append(
        CheckResult(
            "disk_home",
            home["free_gb"] >= 1.0,
            f"free_gb={home['free_gb']:.2f} (historical headroom was tight ~1.6 GB)",
            required=False,
        )
    )
    out.append(
        CheckResult(
            "disk_tmp",
            tmp["free_gb"] >= 20.0,
            f"free_gb={tmp['free_gb']:.2f} (prefer outputs/caches on /tmp when /home is tight)",
        )
    )
    return out


def run_preflight(
    *,
    panel_dir: Path,
    out_dir: Path,
    predictor_dir: Path | None = None,
    allow_download: bool = False,
    require_cuda: bool = True,
    offline: bool = True,
) -> PreflightReport:
    checks: list[CheckResult] = []
    checks.extend(check_prompt_config())
    checks.extend(check_dependencies())
    checks.extend(check_frozen_inputs(panel_dir, predictor_dir))
    checks.extend(check_output_dir(out_dir))
    checks.extend(check_disk())
    checks.extend(check_snapshots(allow_download=allow_download and not offline))
    cuda_checks = check_cuda()
    if not require_cuda:
        for c in cuda_checks:
            c.required = False
    checks.extend(cuda_checks)

    ram = _ram_gb()
    if ram is not None:
        checks.append(CheckResult("ram_available", ram >= 16.0, f"available_gb={ram:.1f}", required=False))

    env = {
        "python": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "root": str(ROOT),
        "HF_HOME": os.environ.get("HF_HOME"),
        "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
        "TMPDIR": os.environ.get("TMPDIR"),
        "offline": offline,
        "allow_download": allow_download,
        "models": list(PILOT_MODELS),
        "historical_host_hints": {
            "repo": "/home/cr_a",
            "python": "/home/cr_a/.venv/bin/python",
            "hf_cache": "/home/.cache/huggingface/hub",
            "prefer_tmp_for_outputs": True,
        },
    }
    ok = all(c.ok for c in checks if c.required)
    return PreflightReport(ok=ok, checks=checks, env=env)
