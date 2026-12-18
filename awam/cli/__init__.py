"""Workflow entrypoints and common subcommand dispatch."""
from __future__ import annotations

import argparse
import sys


def dispatch(description, handlers, argv=None):
    """Select one workflow, forwarding its options unchanged to its parser."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('command', choices=tuple(handlers))
    values = list(sys.argv[1:] if argv is None else argv)
    if not values or values[0] in {'-h', '--help'}:
        parser.parse_args(values)
        return
    selected = parser.parse_args(values[:1]).command
    return handlers[selected](values[1:])
