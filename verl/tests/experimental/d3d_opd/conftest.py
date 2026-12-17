"""Exercise the isolated Nano contracts without importing verl's full runtime."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verl/experimental"))
