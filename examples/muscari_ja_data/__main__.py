"""Run a step as ``python examples/muscari_ja_data STEP [options]``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from muscari_ja_data import main  # noqa: E402

main()
