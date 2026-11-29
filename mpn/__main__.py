"""Unified command-line entry point for MPN experiments and task tools."""

import argparse
import sys

from .experiments import (
    run_contextdelaydm,
    run_eta_comparison,
    run_neurogym,
)
from .gui import run_context_gui, run_human_gui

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
    COMMANDS[parsed.command]()


if __name__ == "__main__":
    main()
