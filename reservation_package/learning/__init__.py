"""Leercomponent: voorspelling van High/Critical-vraag per skill (classificatie)."""

from pathlib import Path
import sys


# De simulatorpackage staat naast reservation_package in deze repository.
_repository_root = str(Path(__file__).resolve().parents[2])
if _repository_root not in sys.path:
    sys.path.append(_repository_root)
