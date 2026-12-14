"""agentsdoc router train | show | explain: router v2 (a classifier trained on eval results)."""
from __future__ import annotations

import json
from pathlib import Path

import typer


def register(app: typer.Typer) -> None:
    router_app = typer.Typer(help="Router v2: train, inspect and explain the learned model router.",
                             no_args_is_help=True)
    app.add_typer(router_app, name="router")

    @router_app.command("train")
    def train_cmd(
        agent: list[str] = typer.Option(["fixit"], "--agent", "-a", help="Agents to train on (repeatable)"),
        eval_set: str = typer.Option("golden", "--eval-set", help="Held-out set; training uses the other tasks"),
        explore_repeats: int = typer.Option(2, "--explore-repeats"),
        sweep_repeats: int = typer.Option(1, "--sweep-repeats"),
        eval_repeats: int = typer.Option(3, "--eval-repeats"),
        thresholds: str = typer.Option("0.5,0.6,0.65,0.7,0.75,0.8,0.9", "--thresholds"),
        margin: float = typer.Option(0.03, "--margin", help="Quality noise margin vs big-only (fraction)"),
        concurrency: int = typer.Option(4, "--concurrency", "-c"),
        max_train: int = typer.Option(None, "--max-train", help="Use at most N train tasks per agent"),
        no_eval: bool = typer.Option(False, "--no-eval", help="Skip the held-out evaluation"),
        apply: bool = typer.Option(False, "--apply", help="Write classifier: router_v2.json into routing.yaml "
                                                          "if v2 beats v1 on the held-out set"),
        report: Path = typer.Option(None, "--report", help="Write the result tables as Markdown"),
        json_out: Path = typer.Option(None, "--json", help="Write the full result as JSON"),
    ):
        """Collect data, fit, choose the threshold, evaluate on held-out tasks, write config/router_v2.json."""
        from agentsdoc import router_train as rt
        from agentsdoc.config import settings
        ths = tuple(float(x) for x in thresholds.split(",") if x.strip())
        res = rt.train_router(list(agent), eval_set=eval_set, explore_repeats=explore_repeats,
                              sweep_repeats=sweep_repeats, eval_repeats=eval_repeats, thresholds=ths, margin=margin,
                              concurrency=concurrency, max_train=max_train, evaluate=not no_eval,
                              progress=typer.echo)
        path = rt.write_model(res.model)
        typer.echo(f"wrote {path} (threshold {res.chosen_threshold}, {res.model['rows']} training calls)")
        md = rt.report_markdown(res)
        typer.echo("\n" + md)
        if report:
            report.write_text(md + "\n")
        if json_out:
            json_out.write_text(json.dumps(res.to_dict(), indent=1, default=str) + "\n")
        if apply:
            if res.adopt:
                typer.echo(f"v2 adopted: wrote {rt.apply_to_config()}")
            else:
                typer.echo("v2 NOT adopted; routing.yaml keeps router v1. " + res.adopt_reason)
        if settings().backend == "sim":
            typer.echo("[sim model: deterministic test double, not a real LLM]")

    @router_app.command("apply")
    def apply_cmd():
        """Switch config/routing.yaml to router v2 (generic rules + classifier: router_v2.json)."""
        from agentsdoc import router_train as rt
        from agentsdoc.config import settings
        if not (Path(settings().config_dir) / rt.MODEL_FILE).exists():
            typer.echo("no config/router_v2.json; run `agentsdoc router train` first")
            raise typer.Exit(1)
        typer.echo(f"wrote {rt.apply_to_config()}; the next gateway call uses router v2 "
                   "(task-specific v1 rules removed; see docs/results/routing-v1.md to restore them)")

    @router_app.command("show")
    def show_cmd(path: Path = typer.Option(None, "--model", help="Model file (default config/router_v2.json)")):
        """Print the model's threshold, provenance and largest weights."""
        from agentsdoc import router_train as rt
        from agentsdoc.config import settings
        p = path or Path(settings().config_dir) / rt.MODEL_FILE
        if not p.exists():
            typer.echo(f"no model at {p}; run `agentsdoc router train`")
            raise typer.Exit(1)
        m = json.loads(p.read_text())
        typer.echo(f"{p}: threshold {m.get('threshold')}, trained {m.get('trained_at')} on {m.get('agents')} "
                   f"({m.get('backend')} backend), {m.get('rows')} calls, adopted={m.get('adopted')}")
        for k, v in rt.top_weights(m, 20):
            typer.echo(f"  {v:+.3f}  {k}")

    @router_app.command("explain")
    def explain_cmd(
        task_type: str = typer.Option(None, "--task-type", "-t"),
        turn: int = typer.Option(0, "--turn"),
        prompt_tokens: int = typer.Option(500, "--prompt-tokens"),
        tools: int = typer.Option(0, "--tools"),
        last_tool: str = typer.Option("", "--last-tool"),
        last_tool_failure: bool = typer.Option(False, "--last-tool-failure"),
        tool_errors: int = typer.Option(0, "--tool-errors"),
        path: Path = typer.Option(None, "--model"),
    ):
        """What v2 would choose for one call, and P(success | small)."""
        from agentsdoc import router_train as rt
        from agentsdoc.config import settings
        from agentsdoc.gateway import router_v2
        p = path or Path(settings().config_dir) / rt.MODEL_FILE
        m = router_v2.resolve(str(p))
        if not m:
            typer.echo(f"no model at {p}")
            raise typer.Exit(1)
        f = {"turn": turn, "prompt_tokens": prompt_tokens, "tools": tools, "last_tool": last_tool,
             "last_tool_failure": int(last_tool_failure), "last_tool_error": 0, "tool_errors": tool_errors,
             "user_msgs": 1}
        alias, prob = router_v2.decide(m, task_type, f)
        typer.echo(f"P(success | small) = {prob:.3f}  threshold {m.get('threshold')}  ->  {alias}")
