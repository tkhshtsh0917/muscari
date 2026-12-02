"""Run the recipe as ``python examples/train_retriever [options]``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_retriever import main  # noqa: E402

main()
