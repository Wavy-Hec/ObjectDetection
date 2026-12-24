"""The web dashboard."""

import sys


def main() -> None:
    """The ``flowcount-web`` command."""
    try:
        from .server import main as run
    except ImportError as missing:
        sys.exit(
            f"flowcount-web: the dashboard needs {missing.name}, which is not installed. "
            'Run: pip install -e ".[web]"'
        )
    run()
