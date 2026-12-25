"""``python -m pawm``: the same command line as ``uv run pawm``."""

import sys

from pawm.cli import main

if __name__ == "__main__":
    sys.exit(main())
