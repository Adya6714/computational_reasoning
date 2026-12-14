"""Configurable paths for Phase-1 analysis inputs and P1 research outputs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ANALYSIS = Path.home() / "Documents/ChatGPT/Computational Reasoning/analysis_phase1_2026-12-14"
DEFAULT_RESULTS = Path.home() / "Projects/rc_notes/results"
DEFAULT_OUTPUT = REPO_ROOT / "research" / "p1" / "outputs"


@dataclass(frozen=True)
class AnalysisPaths:
    """Inputs from completed Phase-1 analysis; outputs under research/p1."""

    analysis_dir: Path
    results_dir: Path
    output_dir: Path

    @property
    def generated_csv(self) -> Path:
        return self.analysis_dir / "generated.csv"

    @property
    def history_csv(self) -> Path:
        return self.analysis_dir / "history.csv"

    @property
    def forecast_csv(self) -> Path:
        return self.analysis_dir / "forecast.csv"

    @property
    def correct_at_dpo_csv(self) -> Path:
        return self.analysis_dir / "correct_at_DPO.csv"

    @property
    def steps_csv(self) -> Path:
        return self.analysis_dir / "steps.csv"

    @property
    def m2_tar(self) -> Path:
        return self.results_dir / "m2_results.tar.gz"

    @property
    def stale_trajectories(self) -> Path:
        return self.results_dir / "analysis_phase0_2026-12-13" / "t_f5_stale_trajectories.csv"

    @property
    def item_trajectories(self) -> Path:
        return self.results_dir / "analysis_phase0_2026-12-13" / "t_f5_item_trajectories.csv"


def default_paths(
    analysis_dir: Path | None = None,
    results_dir: Path | None = None,
    output_dir: Path | None = None,
) -> AnalysisPaths:
    def _resolve(explicit: Path | None, env_key: str, default: Path) -> Path:
        if explicit is not None:
            return Path(explicit)
        if env_key in os.environ:
            return Path(os.environ[env_key])
        return default

    return AnalysisPaths(
        analysis_dir=_resolve(analysis_dir, "RC_P1_ANALYSIS", DEFAULT_ANALYSIS),
        results_dir=_resolve(results_dir, "RC_P1_RESULTS", DEFAULT_RESULTS),
        output_dir=_resolve(output_dir, "RC_P1_OUTPUT", DEFAULT_OUTPUT),
    )
