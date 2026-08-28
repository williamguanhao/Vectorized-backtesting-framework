"""Allow `python -m backtester`."""

from __future__ import annotations

import sys

from backtester.cli import main

if __name__ == "__main__":
    sys.exit(main())
