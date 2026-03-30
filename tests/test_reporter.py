"""Tests for reporting functionality."""

import json
import pytest
from pathlib import Path

from tensure.reporter import (
    report_to_console, save_report_json, format_progress, _plain_report,
)
from tensure.models import (
    Bug, BugType, EinsumExpr, ExecutionResult, FuzzStats,
    Severity, TensorSpec,
)
import numpy as np


def _make_stats(bugs=0, crashes=0, wrong=0):
    stats = FuzzStats(
        total_iterations=100,
        total_executions=500,
        expressions_generated=100,
        mutations_generated=300,
        crashes=crashes,
        wrong_results=wrong,
        start_time=1000.0,
        end_time=1010.0,
    )
    for i in range(bugs):
        stats.bugs.append(Bug(
            bug_id=f"BUG-{i:04d}",
            bug_type=BugType.CRASH if i % 2 == 0 else BugType.WRONG_RESULT,
            severity=Severity.HIGH,
            backend="test",
            einsum_expr=EinsumExpr(
                subscripts="ij,jk->ik",
                inputs=[TensorSpec("ij", (3, 4)), TensorSpec("jk", (4, 5))],
                output=TensorSpec("ik", (3, 5)),
                dim_sizes={"i": 3, "j": 4, "k": 5},
            ),
            description=f"Test bug {i}",
        ))
    return stats


class TestReportToConsole:
    def test_no_bugs(self, capsys):
        stats = _make_stats()
        report_to_console(stats)
        # Just verify no crash

    def test_with_bugs(self, capsys):
        stats = _make_stats(bugs=3, crashes=2, wrong=1)
        report_to_console(stats)

    def test_plain_report(self, capsys):
        stats = _make_stats(bugs=2, crashes=1, wrong=1)
        _plain_report(stats)
        captured = capsys.readouterr()
        assert "TENSURE" in captured.out
        assert "2" in captured.out  # total bugs


class TestSaveReportJson:
    def test_saves_file(self, tmp_path):
        stats = _make_stats(bugs=1, crashes=1)
        path = str(tmp_path / "report.json")
        save_report_json(stats, path)
        assert Path(path).exists()
        data = json.loads(Path(path).read_text())
        assert data["total_iterations"] == 100
        assert len(data["bugs"]) == 1

    def test_creates_parent_dirs(self, tmp_path):
        path = str(tmp_path / "deep" / "nested" / "report.json")
        save_report_json(_make_stats(), path)
        assert Path(path).exists()

    def test_empty_report(self, tmp_path):
        path = str(tmp_path / "empty.json")
        save_report_json(FuzzStats(), path)
        data = json.loads(Path(path).read_text())
        assert data["total_bugs"] == 0


class TestFormatProgress:
    def test_format(self):
        stats = FuzzStats(
            total_iterations=50,
            expressions_generated=50,
            total_executions=200,
            crashes=1,
            wrong_results=2,
        )
        line = format_progress(stats)
        assert "50" in line
        assert "bugs=3" in line
        assert "crash=1" in line
        assert "wrong=2" in line
