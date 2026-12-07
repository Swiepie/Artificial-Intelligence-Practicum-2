"""Reservation-aware simulation and allocation algorithms."""

from pkgutil import extend_path
from pathlib import Path


__path__ = extend_path(__path__, __name__)
_shared_algorithms = str(Path(__file__).resolve().parents[2] / "algorithms")
if _shared_algorithms not in __path__:
    __path__.append(_shared_algorithms)
