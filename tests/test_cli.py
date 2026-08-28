"""End-to-end CLI smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "backtester", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "download" in result.stdout
    assert "run" in result.stdout
    assert "simulate" in result.stdout


def test_compare_subcommand(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text('{"strategy_name": "a", "metrics": {"sharpe": 1.0}}')
    b.write_text('{"strategy_name": "b", "metrics": {"sharpe": 0.5}}')
    result = subprocess.run(
        [sys.executable, "-m", "backtester", "compare", str(a), str(b)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "a" in result.stdout
    assert "b" in result.stdout
