"""Leercomponent: voorspelling van High/Critical-vraag per skill (classificatie)."""

from pathlib import Path
import sys


_package_root = str(Path(__file__).resolve().parents[1])
if _package_root not in sys.path:
    sys.path.insert(0, _package_root)

_repository_root = str(Path(__file__).resolve().parents[2])
if _repository_root not in sys.path:
    sys.path.append(_repository_root)
