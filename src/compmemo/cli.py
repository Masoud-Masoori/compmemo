"""CompMemo CLI — `compmemo value <subject.json> <dataset.csv>`.

Designed so the Loom video can show one command going end-to-end.
"""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import typer
from rich.console import Console

from .agent import memo_markdown
from .models import PropertyRecord

app = typer.Typer(
    name="compmemo",
    help=(
        "CompMemo — comp-finder + valuation memo with citations. "
        "Given a subject property JSON and a dataset CSV, prints a Comp Memo."
    ),
    no_args_is_help=True,
)
console = Console()


@app.command("version")
def version() -> None:
    """Print the installed CompMemo version."""
    from . import __version__

    console.print(f"compmemo {__version__}")


@app.command("value")
def value(
    subject_json: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to subject property JSON."
    ),
    dataset_csv: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to dataset CSV.",
    ),
    asof: str = typer.Option(
        date.today().isoformat(),
        "--asof",
        help="Valuation as-of date (YYYY-MM-DD).",
    ),
    top_k: int = typer.Option(5, "--top-k", help="Number of top comps to surface."),
    out_dir: Path = typer.Option(
        Path("./comp-memo-out"),
        "--out-dir",
        help="Directory where the markdown memo + JSONL log are written.",
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Skip the LLM narrative step; use deterministic fallback.",
    ),
) -> None:
    """Run the full pipeline against a subject + dataset, write the memo."""
    out_dir.mkdir(parents=True, exist_ok=True)

    subject = PropertyRecord.model_validate_json(subject_json.read_text(encoding="utf-8"))
    asof_date = datetime.strptime(asof, "%Y-%m-%d").date()

    md = memo_markdown(
        subject=subject,
        dataset_csv=dataset_csv,
        asof=asof_date,
        top_k=top_k,
        enable_llm=not no_llm,
        log_path=out_dir / "comp-log.jsonl",
    )

    memo_path = out_dir / "comp-memo.md"
    memo_path.write_text(md, encoding="utf-8")
    console.print(f"[bold green]OK[/bold green] wrote {memo_path}")
    console.print(f"[bold green]OK[/bold green] wrote {out_dir / 'comp-log.jsonl'}")
    if no_llm:
        console.print("[yellow]LLM step skipped (--no-llm). Narratives are deterministic fallback.[/yellow]")
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        console.print("[yellow]ANTHROPIC_API_KEY not set — deterministic fallback was used.[/yellow]")


if __name__ == "__main__":
    app()
