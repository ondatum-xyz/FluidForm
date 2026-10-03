"""Compatibility shim for the gyroid heat exchanger.

The scene now lives in Examples/Advanced/example_heat_exchanger.py. This
module registers that file under the name `main`, so `import main` and
`from main import build_heat_exchanger_scene` (Renders/, Tests/) get the
very same module object, and `python main.py` still runs it.
"""

import importlib.util
import runpy
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parent / "Examples" / "Advanced" / "example_heat_exchanger.py"

if __name__ == "__main__":
    runpy.run_path(str(_PATH), run_name="__main__")
else:
    _spec = importlib.util.spec_from_file_location(__name__, _PATH)
    _module = importlib.util.module_from_spec(_spec)
    # Registered before exec so dataclasses/Taichi can resolve the module.
    sys.modules[__name__] = _module
    _spec.loader.exec_module(_module)
