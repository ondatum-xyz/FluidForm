"""TEMPORARY: find which shaders lose the D3D12 (WARP) device, under FXC and DXC.
Each case runs in a process of its own, since a lost device stays lost."""
import glob, os, subprocess, sys

CASES = {
    "gyroid_eval": """
from fluidform import Gyroid
from fluidform.ir import wgsl_run
import numpy as np
pts = np.random.default_rng(0).uniform(-15, 15, (4000, 3)).astype(np.float32)
print(wgsl_run.WgslScene([Gyroid(period=6.0, thickness=0.4).to_ir()]).evaluate(pts)[0][:3])
""",
    "sphere_trace": """
from fluidform import ir
from fluidform.ir import wgsl_run
import numpy as np
d, _, _ = wgsl_run.WgslScene([ir.Sphere(2.0)]).trace(np.array([0.0, 1.0, -9.0]), np.zeros(3), (80, 50), 24.0)
print((d >= 0).sum())
""",
    "sphere_trace_nolists": """
from fluidform import ir
from fluidform.ir import wgsl_run
import numpy as np
d, _, _ = wgsl_run.WgslScene([ir.Sphere(2.0)]).trace(np.array([0.0, 1.0, -9.0]), np.zeros(3), (80, 50), 24.0, leaf_lists=False)
print((d >= 0).sum())
""",
    "two_obj_eval": """
from fluidform import Box, Sphere
from fluidform.ir import wgsl_run
import numpy as np
objs = [Box(center=(0.0, 0.0, 0.0), bounds=(1.0, 0.6, 0.8)), Sphere(center=(1.2, 0.4, 0.0), radius=0.5)]
pts = np.random.default_rng(0).uniform(-2, 2, (4000, 3)).astype(np.float32)
print(wgsl_run.WgslScene([o.to_ir() for o in objs]).evaluate(pts)[0][:3])
""",
    "field": "import runpy, sys; sys.argv=['x']; runpy.run_path('Tests/test_wgsl_field.py', run_name='__main__')",
    "march": "import runpy, sys; sys.argv=['x']; runpy.run_path('Tests/test_wgsl_march.py', run_name='__main__')",
}

PRE = """
import os, logging
logging.basicConfig(level=logging.WARNING)
from wgpu.backends.wgpu_native import extras
kw = {}
if os.environ.get("DIAG_DXC"):
    kw.update(dx12_compiler="dxc", dxc_path=os.environ["DIAG_DXC"])
if os.environ.get("DIAG_FLAGS"):
    kw.update(flags=os.environ["DIAG_FLAGS"].split(","))
extras.set_instance_extras(**kw)
"""

def main():
    dxc = sorted(glob.glob(r"C:\Program Files (x86)\Windows Kits\10\bin\10.*\x64\dxcompiler.dll"))
    print("dxcompiler.dll:", dxc)
    modes = [("fxc", {}), ("fxc+validation", {"DIAG_FLAGS": "Debug,Validation"})]
    if dxc:
        modes.append(("dxc", {"DIAG_DXC": dxc[-1]}))
    names = sys.argv[1:] or list(CASES)
    for mode, extra in modes:
        for name in names:
            env = dict(os.environ, **extra)
            r = subprocess.run([sys.executable, "-c", PRE + CASES[name]], env=env,
                               capture_output=True, text=True, timeout=1800)
            tail = (r.stdout + r.stderr).strip().splitlines()
            lost = any("suspended" in l or "lost" in l.lower() for l in tail)
            print(f"=== {mode:15s} {name:22s} rc={r.returncode} {'LOST' if lost else ''}")
            keep = [l for l in tail if any(k in l for k in ("D3D12", "ERROR", "error", "Error", "removed", "Removed", "PASS", "FAIL", "suspended"))]
            for l in (keep or tail)[-25:]:
                print("   ", l[:300])

if __name__ == "__main__":
    main()
