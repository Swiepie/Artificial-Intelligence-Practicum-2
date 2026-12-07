"""Reservation-aware simulation and allocation algorithms."""

from pkgutil import extend_path
from pathlib import Path
import sys


_repository_root = str(Path(__file__).resolve().parents[2])
if _repository_root not in sys.path:
    sys.path.append(_repository_root)

__path__ = extend_path(__path__, __name__)
