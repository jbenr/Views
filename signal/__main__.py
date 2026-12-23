"""The live signal dashboard (dashboard.app), by the name it is run under:

    python signal --host raptor --reload

Run the folder, not ``-m signal``: that is Python's own signal module. Never add an
__init__.py here -- it would replace Python's module for everything run from the repo.
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])  # the repo, as ``python -m`` would have it

from dashboard.app import main  # noqa: E402

main()
