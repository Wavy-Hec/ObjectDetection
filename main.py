"""The same as the ``flowcount`` command, for running from a clone without installing it."""

import sys

from flowcount.cli import main

if __name__ == "__main__":
    sys.exit(main())
