"""Typer CLI for Fearless Planner (data validation, GRID ingestion, Prep Pack export)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from fearless.export.prep_pack import render_prep_pack_markdown
from fearless.ingest.grid_loader import load_grid_starter_dataset
from fearless.macro.dossier import build_macro_dossier
from fearless.planner.budget_optimizer import optimize_series_budget
from fearless.planner.feasibility import evaluate_series_feasibility
from fearless.profiler.pool_profiler import load_champion_tags, profile_team_pools
from fearless.store.as_of_store import AsOfStore
from fearless.synthetic.generator import generate_synthetic_league

app = typer.Typer(help="Fearless Planner — Series Preparation System for Fearless Draft LoL")
console = Console()


@app.command("validate-data")
def validate_data(
    grid_dir: Annotated[
        Path | None,
        typer.Option("--grid-dir", envvar="GRID_DATA_DIR", help="Path to local stl-hackathon-2026-grid-starter clone."),
    ] = None,
    max_series: Annotated[int | None, typer.Option(help="Optional cap on series to inspect.")] = None,
) -> None:
    """Run the 10-point binary GO/NO-GO data validation report."""
    if grid_dir and grid_dir.exists():
        console.print(f"[cyan]Ingesting GRID dataset from {grid_dir}...[/cyan]")
        records = load_grid_starter_dataset(grid_dir, max_series=max_series)
        store = AsOfStore(source_name=f"GRID ({grid_dir.name})")
    else:
        console.print("[yellow]No --grid-dir provided; running 100% synthetic pro league fixture.[/yellow]")
        records = generate_synthetic_league()
        store = AsOfStore(source_name="Synthetic Pro Circuit 2026")

    store.load_records(records)
    rep = store.validate()

    tbl = Table(title=f"Data Gate Report — {rep.source}")
    tbl.add_column("Check", style="bold")
    tbl.add_column("Status")
    for k, ok in rep.checks.items():
        tbl.add_row(k, "[green]PASS[/green]" if ok else "[red]FAIL[/red]")
    console.print(tbl)
    console.print(
        f"Series: {rep.total_series} | Games: {rep.total_games} | "
        f"Bo5 Hard Fearless: {rep.bo5_fearless_series} | Ordered Drafts: {rep.ordered_draft_coverage:.0%}"
    )


@app.command("export-prep")
def export_prep(
    team_id: Annotated[str, typer.Option(help="Your team ID.")] = "T_C9S",
    opp_id: Annotated[str, typer.Option(help="Opponent team ID.")] = "T_APX",
    output: Annotated[Path, typer.Option(help="Output Markdown path.")] = Path("prep_pack.md"),
    grid_dir: Annotated[Path | None, typer.Option("--grid-dir", envvar="GRID_DATA_DIR")] = None,
) -> None:
    """Export a pre-series Markdown Prep Pack."""
    records = (
        load_grid_starter_dataset(grid_dir)
        if (grid_dir and grid_dir.exists())
        else generate_synthetic_league()
    )
    store = AsOfStore(source_name="GRID" if grid_dir else "Synthetic")
    store.load_records(records)

    _, tags = load_champion_tags(Path("data/tags.yaml"))
    own_b = profile_team_pools(store, team_id)
    opp_b = profile_team_pools(store, opp_id)
    dossier = build_macro_dossier(store, opp_id, own_bundle=own_b, tags=tags)
    feas = evaluate_series_feasibility(
        own_b.viable_pools_by_role(), set(), remaining_games=5, opponent_deny_probs=opp_b.opponent_deny_probs(5)
    )
    plan = optimize_series_budget(own_b, opp_b, set(), start_game=1, total_games_to_plan=5)

    md = render_prep_pack_markdown(own_b, opp_b, dossier, feas, plan)
    output.write_text(md, encoding="utf-8")
    console.print(f"[green]Exported Prep Pack to {output}[/green]")
