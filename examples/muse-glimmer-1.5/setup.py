"""Set up this example without changing any existing credentials."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "common"))
from prepare import prepare

prepare(root, root / ".cache")
