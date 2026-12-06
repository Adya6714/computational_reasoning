#!/usr/bin/env python3
"""Stage S0 / V0 entry on Pythia CPU (docs/05). Records harness vs competence.

This script is intentionally honest about unfinished instrument code: it runs
the executable-excerpt oracle checks, attempts the pinned Pythia load (G1/G2),
and records NotImplementedError failures for still-stubbed V0 APIs. It does not
start GPU work.
"""

from __future__ import annotations

import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "excerpts" / "s0"))

from cases import run_oracle_checks  # noqa: E402
from rc.config import config_hash  # noqa: E402
from rc.store.runs import append_event, create_run, mark_complete  # noqa: E402

PYTHIA = {
    "model_id": "EleutherAI/pythia-70m-deduped",
    "revision": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
    "device": "cpu",
    "dtype": "float32",
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")


def _record(checks: list[dict], name: str, passed: bool, detail: str, **extra) -> None:
    row = {"check": name, "pass": passed, "detail": detail, **extra}
    checks.append(row)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")


def check_oracle(checks: list[dict]) -> None:
    rows = run_oracle_checks()
    for row in rows:
        _record(
            checks,
            f"oracle:{row['check']}",
            bool(row["pass"]),
            row["detail"],
            expected=row["expected"],
            value=row["value"],
        )


def check_stub_surface(checks: list[dict]) -> None:
    calls = [
        ("v0.known_routes", "rc.interp.known_routes", "build_known_routes", ()),
        ("v0.hooks.capture", "rc.model.hooks", "capture_residual", ()),
        ("v0.hooks.patch", "rc.model.hooks", "patch_residual", ()),
        ("v0.replay", "rc.model.replay", "replay_sequence", ()),
        ("v0.patching", "rc.interp.patching", "interchange_patch", ()),
        ("v0.readouts", "rc.interp.readouts", "fit_probe", ()),
        ("v0.score.logprob", "rc.score.logprob", "action_logprob", ()),
        ("v0.env.excerpt", "rc.env.excerpt_env", "run_excerpt", ()),
    ]
    for name, module_name, attr, args in calls:
        module = __import__(module_name, fromlist=[attr])
        fn = getattr(module, attr)
        try:
            fn(*args)
            _record(checks, name, False, "expected NotImplementedError but call returned")
        except NotImplementedError as exc:
            _record(checks, name, False, f"not implemented: {exc}")
        except Exception as exc:  # noqa: BLE001
            _record(checks, name, False, f"{type(exc).__name__}: {exc}")


def check_pythia_load(checks: list[dict]) -> dict:
    meta: dict = {"attempted": True}
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        _record(
            checks,
            "G1.env",
            False,
            f"torch/transformers unavailable: {type(exc).__name__}: {exc}",
        )
        _record(checks, "G2.load", False, "skipped; dependencies missing")
        meta["error"] = str(exc)
        return meta

    meta["torch"] = getattr(torch, "__version__", "unknown")
    try:
        import transformers

        meta["transformers"] = getattr(transformers, "__version__", "unknown")
    except Exception:
        meta["transformers"] = "unknown"

    _record(
        checks,
        "G1.env",
        True,
        f"torch={meta['torch']} transformers={meta['transformers']} device=cpu",
    )

    try:
        tok = AutoTokenizer.from_pretrained(
            PYTHIA["model_id"], revision=PYTHIA["revision"]
        )
        model = AutoModelForCausalLM.from_pretrained(
            PYTHIA["model_id"],
            revision=PYTHIA["revision"],
            torch_dtype=torch.float32,
        )
        model.eval()
        ids = tok("S0 pythia load check", return_tensors="pt")
        with torch.no_grad():
            out = model(**ids)
        n_params = sum(p.numel() for p in model.parameters())
        meta.update(
            {
                "n_params": n_params,
                "logits_shape": list(out.logits.shape),
                "revision": PYTHIA["revision"],
            }
        )
        _record(
            checks,
            "G2.load",
            True,
            f"loaded revision={PYTHIA['revision']} params={n_params} logits={list(out.logits.shape)}",
        )
    except Exception as exc:  # noqa: BLE001
        meta["error"] = traceback.format_exc()
        _record(checks, "G2.load", False, f"{type(exc).__name__}: {exc}")
    return meta


def main() -> int:
    runs_dir = ROOT / "runs"
    run_id = f"{_now()}-s0-pythia-cpu-{config_hash(PYTHIA)[:8]}"
    run_dir = create_run(runs_dir, run_id)

    checks: list[dict] = []
    check_oracle(checks)
    check_stub_surface(checks)
    pythia_meta = check_pythia_load(checks)

    oracle_pass = all(c["pass"] for c in checks if c["check"].startswith("oracle:"))
    g1 = next((c for c in checks if c["check"] == "G1.env"), None)
    g2 = next((c for c in checks if c["check"] == "G2.load"), None)
    stubs_pending = [c for c in checks if c["check"].startswith("v0.") and not c["pass"]]

    summary = {
        "run_id": run_id,
        "stage": "S0",
        "model": PYTHIA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "oracle_pass": oracle_pass,
        "g1_pass": bool(g1 and g1["pass"]),
        "g2_pass": bool(g2 and g2["pass"]),
        "stub_failures": len(stubs_pending),
        "gpu_started": False,
        "pythia": pythia_meta,
        "checks": checks,
    }
    append_event(run_dir, {"type": "s0_summary", **summary})

    report = run_dir / "report.md"
    lines = [
        f"# S0 Pythia CPU smoke report (`{run_id}`)",
        "",
        f"- created_at: `{summary['created_at']}`",
        f"- config_hash: `{config_hash(PYTHIA)}`",
        f"- model: `{PYTHIA['model_id']}` @ `{PYTHIA['revision']}`",
        f"- platform: `{summary['platform']}`",
        f"- python: `{summary['python']}`",
        f"- gpu_started: `{summary['gpu_started']}`",
        "",
        "## Results",
        "",
        f"- Oracle excerpt checks: {'PASS' if oracle_pass else 'FAIL'}",
        f"- G1 environment: {'PASS' if summary['g1_pass'] else 'FAIL'}",
        f"- G2 model load: {'PASS' if summary['g2_pass'] else 'FAIL'}",
        f"- V0 instrument stubs still failing: {summary['stub_failures']}",
        "",
        "## Check detail",
        "",
    ]
    for row in checks:
        mark = "PASS" if row["pass"] else "FAIL"
        lines.append(f"- [{mark}] `{row['check']}` — {row['detail']}")
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "Stop before GPU feasibility (S1). Remaining V0/S0 work requires implementing",
            "`rc.model.hooks`, `rc.model.replay`, `rc.score.logprob`, `rc.interp.*`,",
            "and wiring excerpts through `rc.env.excerpt_env` (build-order steps 3–8).",
            "",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mark_complete(run_dir)

    print(f"\nrun_dir={run_dir}")
    print(f"report={report}")
    # Harness success if oracle cases pass; instrument/model may still fail.
    return 0 if oracle_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
