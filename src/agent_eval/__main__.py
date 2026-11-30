"""Command line: agent-eval {run,report}."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Paths, load_config
from .runner import Runner
from .server import stop_cleanly_on_signals
from .store import Store
from .tasks import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-eval")
    parser.add_argument("action", choices=["run", "report"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--models", nargs="+", help="default: all configured models")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--limit", type=int, help="only the first N tasks, for a pilot")
    parser.add_argument("--pilot", action="store_true", help="one repeat, written to the ignored work folder")
    args = parser.parse_args()
    stop_cleanly_on_signals()
    root = args.root.resolve()
    config = load_config(root / "config/matrix.toml")
    folder = root / "results" / ("work" if args.pilot else "")
    database = folder / f"{args.run_id}.sqlite"

    if args.action == "report":
        from .report import write_report  # imported late: needs matplotlib

        write_report(config, database, root)
        return

    names = args.models or list(config.models)
    unknown = set(names) - set(config.models)
    if unknown:
        parser.error(f"unknown models: {sorted(unknown)}")
    store = Store(database)
    runner = Runner(config, Paths(root / "config/paths.local.toml"), load_tasks(root / "tasks"), store,
                    root / "results/work" / args.run_id, root)
    repeats = args.repeats or (1 if args.pilot else config.settings.repeats)
    try:
        failed = runner.run(names, repeats, args.limit)
    finally:
        store.close()
    print(f"Results: {database.relative_to(root)}")
    if failed:
        raise SystemExit(f"models that did not finish: {', '.join(failed)}")


if __name__ == "__main__":
    main()
