"""Reporting and output for TENSURE fuzzing campaigns.

Supports:
- Rich console output with live progress
- JSON report files
- Plain text fallback
"""

from __future__ import annotations

import json
from pathlib import Path

from tensure.models import Bug, BugType, FuzzStats, Severity


def report_to_console(stats: FuzzStats) -> None:
    """Print a rich summary of fuzzing results to the console."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console()
        _rich_report(console, stats)
    except ImportError:
        _plain_report(stats)


def _rich_report(console, stats: FuzzStats) -> None:
    """Rich formatted console output."""
    from rich.panel import Panel
    from rich.table import Table

    # Summary panel
    summary_lines = [
        f"  Iterations:          {stats.total_iterations:,}",
        f"  Expressions:         {stats.expressions_generated:,}",
        f"  Mutations:           {stats.mutations_generated:,}",
        f"  Total Executions:    {stats.total_executions:,}",
        f"  Duration:            {stats.duration_seconds:.1f}s",
        "",
        f"  [bold red]Crashes:            {stats.crashes}[/]",
        f"  [bold yellow]Wrong Results:      {stats.wrong_results}[/]",
        f"  [dim]Timeouts:            {stats.timeouts}[/]",
        f"  [dim]Rejections:          {stats.rejections}[/]",
        "",
        f"  [bold]Total Bugs:         {stats.total_bugs}[/]",
        f"  Defect Rate:         {stats.defect_rate:.1%}",
    ]

    title = (
        f":boom: TENSURE: {stats.total_bugs} bug(s) found"
        if stats.total_bugs > 0
        else ":white_check_mark: TENSURE: No bugs found"
    )

    console.print(Panel(
        "\n".join(summary_lines),
        title=title,
        border_style="red" if stats.total_bugs > 0 else "green",
    ))

    # Bug details table
    if stats.bugs:
        table = Table(title="Detected Bugs", show_lines=True)
        table.add_column("ID", style="bold")
        table.add_column("Type", style="cyan")
        table.add_column("Severity")
        table.add_column("Backend")
        table.add_column("Einsum")
        table.add_column("Description")

        for bug in stats.bugs:
            severity_style = {
                Severity.CRITICAL: "[bold red]CRITICAL[/]",
                Severity.HIGH: "[red]HIGH[/]",
                Severity.MEDIUM: "[yellow]MEDIUM[/]",
                Severity.LOW: "[dim]LOW[/]",
            }

            type_str = {
                BugType.CRASH: ":collision: Crash",
                BugType.WRONG_RESULT: ":warning: Wrong Result",
                BugType.TIMEOUT: ":hourglass: Timeout",
                BugType.REJECTION: ":no_entry: Rejection",
            }

            table.add_row(
                bug.bug_id,
                type_str.get(bug.bug_type, bug.bug_type.value),
                severity_style.get(bug.severity, bug.severity.value),
                bug.backend,
                bug.einsum_expr.subscripts,
                bug.description[:80],
            )

        console.print(table)


def _plain_report(stats: FuzzStats) -> None:
    """Plain text fallback (no Rich)."""
    print(f"\n{'='*60}")
    print(f" TENSURE: {stats.total_bugs} bug(s) found")
    print(f"{'='*60}")
    print(f"  Iterations:        {stats.total_iterations:,}")
    print(f"  Expressions:       {stats.expressions_generated:,}")
    print(f"  Mutations:         {stats.mutations_generated:,}")
    print(f"  Total Executions:  {stats.total_executions:,}")
    print(f"  Duration:          {stats.duration_seconds:.1f}s")
    print(f"  Crashes:           {stats.crashes}")
    print(f"  Wrong Results:     {stats.wrong_results}")
    print(f"  Timeouts:          {stats.timeouts}")
    print(f"  Rejections:        {stats.rejections}")
    print(f"  Defect Rate:       {stats.defect_rate:.1%}")

    if stats.bugs:
        print(f"\n{'─'*60}")
        for bug in stats.bugs:
            print(f"\n  [{bug.bug_id}] {bug.bug_type.value.upper()}")
            print(f"  Severity: {bug.severity.value}")
            print(f"  Backend:  {bug.backend}")
            print(f"  Einsum:   {bug.einsum_expr.subscripts}")
            print(f"  {bug.description}")

    print(f"{'='*60}\n")


def save_report_json(stats: FuzzStats, path: str) -> None:
    """Save full report as JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))


def format_progress(stats: FuzzStats) -> str:
    """Format a one-line progress string for live updates."""
    return (
        f"[{stats.total_iterations:,} iters] "
        f"expr={stats.expressions_generated:,} "
        f"exec={stats.total_executions:,} "
        f"bugs={stats.total_bugs} "
        f"(crash={stats.crashes} wrong={stats.wrong_results}) "
        f"[{stats.duration_seconds:.1f}s]"
    )
