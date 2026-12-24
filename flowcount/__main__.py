"""Runs the ``flowcount`` command as ``python -m flowcount``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
