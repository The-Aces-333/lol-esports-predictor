import os
import sys

# The tournament decides which teams config.py loads, so it is set before any import of the package.
for i, arg in enumerate(sys.argv):
    if arg == "--tournament" and i + 1 < len(sys.argv):
        os.environ["LOL_TOURNAMENT"] = sys.argv[i + 1]
    elif arg.startswith("--tournament="):
        os.environ["LOL_TOURNAMENT"] = arg.split("=", 1)[1]

from .pipeline import main  # noqa: E402

main()
