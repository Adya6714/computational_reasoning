"""I4 address vs payload lookbacks: example builders, summary, dry-run, Pythia CPU smoke."""
from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.repr import lookback

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "campaigns" / "repr_smoke.yaml"


def _toy_triad() -> lookback.LookbackTriad:
    base = list(range(10, 20))
    d1, d2, d3 = list(range(20, 30)), list(range(30, 40)), list(range(40, 50))
    return lookback.LookbackTriad(
        triad_id="t0",
        family="R1",
        base_ids=base,
        base_pos=len(base) - 1,
        donor_ids=(d1, d2, d3),
        donor_pos=(len(d1) - 1, len(d2) - 1, len(d3) - 1),
        predictions={
            "value": (11, 12, 13),
            "binding": (21, 22, 23),
            "instruction": (31, 32, 33),
        },
    )


def test_address_and_payload_example_targets():
    t = _toy_triad()
    addr = lookback.address_examples([t])
    pay = lookback.payload_examples([t])
    assert len(addr) == 3 and len(pay) == 3
    assert [e.target for e in addr] == [21, 22, 23]
    assert [e.target for e in pay] == [11, 12, 13]
    assert addr[0].base_positions == [t.base_pos]


def test_summarise_lookback_rates_and_contrasts():
    rows = []
    for i, fam in enumerate(["R1", "R2", "R3", "R1", "R2"]):
        tid = f"t{i}"
        for cond, label in [
            ("address", "binding"),
            ("payload", "value"),
            ("both", "binding"),
            ("random_address", "none"),
            ("random_payload", "none"),
            ("clean", "none"),
        ]:
            rows.append({
                "triad_id": tid, "family": fam, "condition": cond,
                "answers": [1, 2, 3], "label": label,
            })
    summary = lookback.summarise_lookback(rows, n_boot=200, seed=0)
    assert summary["n_triads"] == 5
    assert summary["conditions"]["address"]["binding"]["rate"] == 1.0
    assert summary["conditions"]["payload"]["value"]["rate"] == 1.0
    assert summary["contrasts"]["address_binding_vs_random"]["n"] == 5


def test_dry_run_cost_positive():
    cost = lookback.dry_run_cost(n_triads=200, n_train=400)
    assert cost["gpu_hours"] > 0
    assert cost["rupees_with_gst"] > cost["rupees"]


def test_cli_address_payload_dry_run():
    r = CliRunner().invoke(app, ["repr", "address-payload", "--config", str(SMOKE), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "address-payload" in r.output
    assert "gpu_hours" in r.output or "A100" in r.output or "0." in r.output


def test_prereg_has_h_i4():
    text = (ROOT / "prereg" / "repr.md").read_text(encoding="utf-8")
    assert "H-I4a" in text and "H-I4b" in text and "H-I4c" in text
    assert "PENDING-PI" in text
    assert "lookback.py" in text


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model as run_model

    try:
        return run_model.load("pythia-70m-deduped", local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pythia-70m-deduped not in local cache: {exc}")


def test_pythia_smoke_fit_and_interchange(pythia, tmp_path):
    triads = lookback.lookback_triads_from_fake_items(pythia)
    assert triads
    bases = lookback.fit_address_payload(
        pythia, triads, layer=3, rank=1, epochs=2, lr=5e-2, batch_size=2, seed=0,
    )
    assert bases["address"].R.shape[1] == 1
    assert bases["payload"].R.shape[1] == 1
    rows = lookback.interchange_conditions(pythia, triads, bases, layer=3, seed=0)
    assert {r["condition"] for r in rows} >= set(lookback.CONDITIONS)
    summary = lookback.summarise_lookback(rows, n_boot=50, seed=0)
    assert summary["n_triads"] == 1
    # CLI smoke path.
    r = CliRunner().invoke(
        app,
        ["repr", "address-payload", "--config", str(SMOKE), "--out", str(tmp_path / "lb"),
         "--smoke", "--device", "cpu", "--model", "pythia-70m-deduped"],
    )
    assert r.exit_code == 0, r.output
    assert (tmp_path / "lb" / "lookback_summary.json").is_file()
