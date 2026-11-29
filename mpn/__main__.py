"""Unified command-line entry point for MPN experiments and task tools."""

import argparse
import logging
import os
import sys

from .experiments import (
    run_contextdelaydm,
    run_eta_comparison,
    run_neurogym,
)
from .gui import run_context_gui, run_human_gui
from .support import setup_logger

COMMANDS = {
    "context": run_contextdelaydm,
    "neurogym": run_neurogym,
    "compare": run_eta_comparison,
    "gui": run_context_gui,
    "human": run_human_gui,
}


def main():
    parser = argparse.ArgumentParser(
        prog="python -m mpn",
        description="Run MPN models, experiments, and task interfaces.",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="Experiment or interface to run.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments passed through to the selected command.",
    )
    parsed = parser.parse_args()
    sys.argv = [f"python -m mpn {parsed.command}", *parsed.args]
    if parsed.command in {"gui", "human"}:
        log_dir = os.path.join("log", parsed.command)
        setup_logger(log_dir)
        logging.info("Starting %s command", parsed.command)

    try:
        COMMANDS[parsed.command]()
    except Exception:
        logging.exception("The %s command failed", parsed.command)
        raise


if __name__ == "__main__":
    main()
