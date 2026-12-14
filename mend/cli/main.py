"""The `mend` command. Subcommands live in mend/cli/cmd_*.py, each with register(app)."""
from __future__ import annotations

import importlib
import pkgutil

import typer

import mend.cli as _pkg

app = typer.Typer(help="Mend: self-healing reliability for LLM agents.", no_args_is_help=True,
                  add_completion=False)

for _m in sorted(pkgutil.iter_modules(_pkg.__path__), key=lambda m: m.name):
    if _m.name.startswith("cmd_"):
        importlib.import_module(f"mend.cli.{_m.name}").register(app)


if __name__ == "__main__":
    app()
