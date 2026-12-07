from pathlib import Path
import sys


_package_root = str(Path(__file__).resolve().parents[1])
_repository_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _repository_root)
sys.path.insert(0, _package_root)
