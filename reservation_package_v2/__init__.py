"""Version 2 of the reservation-aware policy package."""

from pathlib import Path
import sys


_repository_root = str(Path(__file__).resolve().parents[1])
if _repository_root not in sys.path:
    sys.path.append(_repository_root)
