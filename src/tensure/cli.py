"""CLI interface for TENSURE fuzzer."""

from __future__ import annotations

import sys

import click

from tensure import __version__


@click.group()
@click.version_option(__version__, prog_name="tensure")
def main():
    """TENSURE — Fuzzing framework for sparse tensor compilers.

    First open-source implementation of TENSURE (NDSS Fuzzing Workshop 2026).
    Finds crashes and silent miscompilations in tensor compilers using
    constraint-based einsum generation and metamorphic testing.
    """


@main.command()
@click.option("--iterations", "-n", default=1000, show_default=True,
              help="Number of fuzzing iterations")
@click.option("--max-operands", default=4, show_default=True,
              help="Maximum number of input tensors per expression")
@click.option("--max-rank", default=4, show_default=True,
              help="Maximum tensor rank (dimensions)")
@click.option("--max-dim", default=10, show_default=True,
              help="Maximum dimension size")
@click.option("--mutations", default=5, show_default=True,
              help="Mutations per expression")
@click.option("--timeout", default=30.0, show_default=True,
              help="Per-execution timeout (seconds)")
@click.option("--seed", default=None, type=int,
              help="Random seed for reproducibility")
@click.option("--backend", "-b", multiple=True,
              help="Target backends (numpy, sparse, opt_einsum)")
@click.option("--output-json", "-o", default=None,
              help="Save JSON report to file")
@click.option("--rtol", default=1e-5, show_default=True,
              help="Relative tolerance for comparison")
@click.option("--atol", default=1e-8, show_default=True,
              help="Absolute tolerance for comparison")
def fuzz(
    iterations, max_operands, max_rank, max_dim, mutations,
    timeout, seed, backend, output_json, rtol, atol,
):
    """Run a fuzzing campaign against tensor backends.

    Examples:

        tensure fuzz -n 500 --seed 42

        tensure fuzz -n 10000 -b sparse -o report.json

        tensure fuzz --max-operands 3 --max-rank 2 --max-dim 5
    """
    from tensure.models import FuzzConfig, StorageFormat
    from tensure.fuzzer import Fuzzer
    from tensure.reporter import report_to_console, save_report_json, format_progress

    config = FuzzConfig(
        max_operands=max_operands,
        max_rank=max_rank,
        max_dim_size=max_dim,
        num_iterations=iterations,
        timeout_seconds=timeout,
        seed=seed,
        mutations_per_expr=mutations,
        rtol=rtol,
        atol=atol,
    )

    # Resolve backends
    backends = _resolve_backends(backend)

    try:
        from rich.console import Console
        from rich.live import Live

        console = Console()
        console.print(f"[bold]TENSURE v{__version__}[/] — Sparse Tensor Compiler Fuzzer")
        console.print(f"  Iterations: {iterations:,}")
        console.print(f"  Backends: {', '.join(b.name for b in backends) or 'numpy (self-test)'}")
        console.print(f"  Seed: {seed or 'random'}")
        console.print()

        fuzzer = Fuzzer(config, backends)

        with Live(console=console, refresh_per_second=4) as live:
            def callback(stats):
                live.update(format_progress(stats))

            stats = fuzzer.run(callback=callback)

    except ImportError:
        click.echo(f"TENSURE v{__version__} — Sparse Tensor Compiler Fuzzer")
        click.echo(f"  Iterations: {iterations:,}")
        click.echo()

        fuzzer = Fuzzer(config, backends)
        stats = fuzzer.run()

    report_to_console(stats)

    if output_json:
        save_report_json(stats, output_json)
        click.echo(f"Report saved to {output_json}")

    if stats.total_bugs > 0:
        sys.exit(1)


@main.command()
@click.argument("subscripts")
@click.option("--shapes", "-s", required=True,
              help="Tensor shapes, e.g., '3x4,4x5' for 2 tensors")
@click.option("--density", "-d", default=0.3, show_default=True,
              help="Sparsity density (0.0=all zeros, 1.0=all nonzero)")
@click.option("--backend", "-b", multiple=True,
              help="Target backends")
@click.option("--seed", default=None, type=int)
def test(subscripts, shapes, density, backend, seed):
    """Test a specific einsum expression.

    Examples:

        tensure test "ij,jk->ik" -s "3x4,4x5"

        tensure test "ijk,jkl->il" -s "2x3x4,3x4x5" -b sparse
    """
    import numpy as np
    from tensure.models import EinsumExpr, FuzzConfig, StorageFormat, TensorSpec
    from tensure.fuzzer import Fuzzer
    from tensure.generator import validate_einsum

    # Parse shapes
    shape_strs = shapes.split(",")
    input_subs = subscripts.split("->")[0].split(",")
    output_sub = subscripts.split("->")[1] if "->" in subscripts else ""

    if len(shape_strs) != len(input_subs):
        click.echo(f"Error: {len(input_subs)} operands but {len(shape_strs)} shapes", err=True)
        sys.exit(1)

    # Build expression
    dim_sizes = {}
    inputs = []
    for i, (sub, shape_str) in enumerate(zip(input_subs, shape_strs)):
        dims = tuple(int(x) for x in shape_str.split("x"))
        if len(dims) != len(sub):
            click.echo(f"Error: operand {i} has {len(sub)} indices but shape has {len(dims)} dims", err=True)
            sys.exit(1)
        for c, d in zip(sub, dims):
            dim_sizes[c] = d
        inputs.append(TensorSpec(indices=sub, shape=dims, name=f"T{i}"))

    output_shape = tuple(dim_sizes.get(c, 1) for c in output_sub)
    output = TensorSpec(indices=output_sub, shape=output_shape, name="out")

    expr = EinsumExpr(
        subscripts=subscripts,
        inputs=inputs,
        output=output,
        dim_sizes=dim_sizes,
    )

    is_valid, error = validate_einsum(expr)
    if not is_valid:
        click.echo(f"Invalid expression: {error}", err=True)
        sys.exit(1)

    # Generate tensors
    rng = np.random.RandomState(seed)
    tensors = []
    for spec in inputs:
        t = rng.randn(*spec.shape).astype(np.float64)
        if density < 1.0:
            mask = rng.random(spec.shape) > density
            t[mask] = 0.0
        tensors.append(t)

    config = FuzzConfig(seed=seed)
    backends_list = _resolve_backends(backend)
    fuzzer = Fuzzer(config, backends_list)

    bugs = fuzzer.fuzz_single(expr, tensors)

    if bugs:
        click.echo(f"\n{len(bugs)} bug(s) found!")
        for bug in bugs:
            click.echo(f"  [{bug.bug_id}] {bug.bug_type.value}: {bug.description}")
        sys.exit(1)
    else:
        click.echo("No bugs found for this expression.")


@main.command()
def info():
    """Show system information and available backends."""
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        lines = [f"  Version: {__version__}"]

        # Check backends
        backends_info = _check_backends()
        lines.append("")
        lines.append("  [bold]Available Backends:[/]")
        for name, available, version in backends_info:
            status = "[green]OK[/]" if available else "[red]Not installed[/]"
            ver = f" (v{version})" if version else ""
            lines.append(f"    {name}: {status}{ver}")

        console.print(Panel("\n".join(lines), title="TENSURE Info"))
    except ImportError:
        click.echo(f"TENSURE v{__version__}")
        click.echo("\nAvailable Backends:")
        for name, available, version in _check_backends():
            status = "OK" if available else "Not installed"
            ver = f" (v{version})" if version else ""
            click.echo(f"  {name}: {status}{ver}")


def _resolve_backends(backend_names: tuple[str, ...]) -> list:
    """Resolve backend names to Backend instances."""
    from tensure.backends.numpy_backend import NumpyBackend

    backends = []

    for name in backend_names:
        if name == "numpy":
            backends.append(NumpyBackend())
        elif name == "sparse":
            from tensure.backends.sparse_backend import SparseBackend
            b = SparseBackend()
            if b.is_available():
                backends.append(b)
            else:
                click.echo(f"Warning: sparse backend not available (pip install sparse)", err=True)
        elif name == "opt_einsum":
            from tensure.backends.opt_einsum_backend import OptEinsumBackend
            b = OptEinsumBackend()
            if b.is_available():
                backends.append(b)
            else:
                click.echo(f"Warning: opt_einsum backend not available (pip install opt_einsum)", err=True)
        else:
            click.echo(f"Warning: unknown backend '{name}'", err=True)

    return backends


def _check_backends() -> list[tuple[str, bool, str]]:
    """Check which backends are available."""
    results = []

    # NumPy (always available)
    import numpy as np
    results.append(("numpy", True, np.__version__))

    # pydata/sparse
    try:
        import sparse
        results.append(("sparse", True, sparse.__version__))
    except ImportError:
        results.append(("sparse", False, ""))

    # opt_einsum
    try:
        import opt_einsum
        results.append(("opt_einsum", True, opt_einsum.__version__))
    except ImportError:
        results.append(("opt_einsum", False, ""))

    # tensora (TACO wrapper)
    try:
        import tensora
        results.append(("tensora", True, getattr(tensora, "__version__", "?")))
    except ImportError:
        results.append(("tensora", False, ""))

    return results
