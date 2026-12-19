"""Entry point for the frozen single-file executable.

PyInstaller needs a concrete script to start from, and a frozen build has no
console script wrapper, so this is the ``recon17029`` command's entry point.
"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    # Required on Windows: a frozen executable re-launches itself for any
    # child process, and without this a child would re-run the whole CLI.
    multiprocessing.freeze_support()
    from nominal_recon.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
