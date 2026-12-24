"""Log messages for the command line and the dashboard."""

import logging


def setup_logging(level: str = "INFO") -> None:
    """Show FlowCount's own messages from ``level`` up, and only warnings from libraries."""
    logging.basicConfig(level="WARNING", format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("flowcount").setLevel(level)
