import os
import sys
import types
from pathlib import Path

# Stub the top-level wan package to skip the speech2video -> librosa
# dependency chain in wan/__init__.py; must be done before submodules
# import wan.*.
_repo_wan_root = (Path(__file__).resolve().parents[4] / "third_party" / "Wan2.2").resolve()

if _repo_wan_root.exists():
    _WAN_ROOT = str(_repo_wan_root)
else:
    raise FileNotFoundError(f"Wan2.2 source package not found in {_repo_wan_root}")
if _WAN_ROOT not in sys.path:
    sys.path.insert(0, _WAN_ROOT)
if "wan" not in sys.modules:
    _wan_pkg = types.ModuleType("wan")
    _wan_pkg.__path__ = [os.path.join(_WAN_ROOT, "wan")]
    sys.modules["wan"] = _wan_pkg

# Wan's modules/__init__.py eagerly imports T5, whose class defaults query the
# current CUDA device. Import only the required submodules to defer CUDA
# initialization until model construction.
if "wan.modules" not in sys.modules:
    _wan_modules_pkg = types.ModuleType("wan.modules")
    _wan_modules_pkg.__path__ = [os.path.join(_WAN_ROOT, "wan", "modules")]
    sys.modules["wan.modules"] = _wan_modules_pkg

from .wan_branch import WanBranch  # noqa: E402

__all__ = ["WanBranch"]
