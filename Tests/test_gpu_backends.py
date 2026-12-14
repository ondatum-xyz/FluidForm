"""
Tests/test_gpu_backends.py
==========================
The parts of the Vulkan / Direct3D 12 support that run without those backends
(.github/workflows/gpu-software.yml runs the rest on lavapipe and WARP). No GPU:
wgpu is replaced by a stand-in.

  B1  the DXC warning: given only when the adapter is Direct3D 12. Forcing
      Vulkan (WGPU_BACKEND_TYPE=Vulkan) skips DXC altogether; with no backend
      forced and no DXC, a Vulkan adapter gives no warning and a D3D12 one does;
      never on macOS or Linux
  B2  the golden comparison's pixel slack: off by default; with it, a few
      pixels may pass tol_max but each stays under the cap
      (FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX), and the mean is held as usual
  B3  the HDRI sky's looser tolerance applies to software adapters only

Run standalone:
    python Tests/test_gpu_backends.py
"""
import os
import sys
import types
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tests"))

from fluidform.ir import wgsl_run  # noqa: E402
from goldens import harness  # noqa: E402

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


class _Adapter:
    def __init__(self, backend):
        self.info = {"backend_type": backend, "adapter_type": "DiscreteGPU"}
        self.limits = {}

    def request_device_sync(self, required_limits=None):
        return types.SimpleNamespace(adapter=self)


def _device_warnings(backend, env, dxc):
    """The RuntimeWarnings _get_device gives on 'Windows' with a ``backend``
    adapter, ``env`` as WGPU_BACKEND_TYPE (None: unset) and ``dxc`` found."""
    fake = types.SimpleNamespace(gpu=types.SimpleNamespace(
        request_adapter_sync=lambda **kw: _Adapter(backend)))
    # FLUIDFORM_NO_GPU out too: the adapter here is a fake, so this runs without a real one.
    environ = {k: v for k, v in os.environ.items() if k not in ("WGPU_BACKEND_TYPE", "FLUIDFORM_NO_GPU")}
    if env is not None:
        environ["WGPU_BACKEND_TYPE"] = env
    find = mock.Mock(return_value=dxc)
    with mock.patch.dict(sys.modules, {"wgpu": fake}), mock.patch.object(sys, "platform", "win32"), \
            mock.patch.dict(os.environ, environ, clear=True), mock.patch.object(wgsl_run, "_find_dxc", find), \
            mock.patch.object(wgsl_run, "_device", None), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if dxc:     # don't touch the real wgpu's instance extras
            extras = types.SimpleNamespace(set_instance_extras=lambda **kw: None)
            with mock.patch.dict(sys.modules, {"wgpu.backends": types.SimpleNamespace(),
                                               "wgpu.backends.wgpu_native": types.SimpleNamespace(extras=extras),
                                               "wgpu.backends.wgpu_native.extras": extras}):
                wgsl_run._get_device()
        else:
            wgsl_run._get_device()
    return [str(x.message) for x in w if issubclass(x.category, RuntimeWarning)], find.called


def test_dxc_warning():
    print("B1 the DXC warning")
    msgs, looked = _device_warnings("Vulkan", "Vulkan", None)
    check("Vulkan forced: no warning, no DXC lookup", not msgs and not looked, str(msgs))
    msgs, _ = _device_warnings("Vulkan", "vulkan", None)
    check("the backend name in any case", not msgs, str(msgs))
    msgs, _ = _device_warnings("Vulkan", None, None)
    check("nothing forced, no DXC, a Vulkan adapter: no warning", not msgs, str(msgs))
    msgs, _ = _device_warnings("D3D12", None, None)
    check("nothing forced, no DXC, a D3D12 adapter: the warning",
          len(msgs) == 1 and "dxcompiler.dll not found" in msgs[0], str(msgs))
    msgs, _ = _device_warnings("D3D12", "D3D12", None)
    check("D3D12 forced, no DXC: the warning", len(msgs) == 1, str(msgs))
    msgs, _ = _device_warnings("D3D12", "D3D12", "C:/sdk/dxcompiler.dll")
    check("D3D12 with DXC found: no warning", not msgs, str(msgs))
    with mock.patch.object(sys, "platform", "darwin"):
        check("not on macOS", wgsl_run._use_dxc() is None)


def test_golden_slack():
    print("B2 golden pixel slack")
    golden = np.full((100, 100, 3), 0.5, np.float32)

    def run(errors, slack=None, cap=None):
        """compare() with ``errors`` {count: error} added to the golden's first pixels."""
        cand = golden.copy().reshape(-1, 3)
        i = 0
        for count, err in errors.items():
            cand[i:i + count] += err
            i += count
        cand_wh = cand.reshape(100, 100, 3).transpose(1, 0, 2)
        env = {k: v for k, v in os.environ.items()
               if k not in ("FLUIDFORM_GOLDEN_PIXEL_SLACK", "FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX")}
        if slack is not None:
            env["FLUIDFORM_GOLDEN_PIXEL_SLACK"] = str(slack)
        if cap is not None:
            env["FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX"] = str(cap)
        with mock.patch.dict(os.environ, env, clear=True):
            return harness.compare(cand_wh, golden, tol_mae=0.005, tol_max=0.05)

    check("identical passes", run({}).ok)
    check("no slack: one pixel past tol_max fails", not run({1: 0.1}).ok)
    r = run({5: 0.1}, slack=0.001)
    check("slack 0.1%: 5 of 10,000 pixels at 0.1 pass", r.ok, r.detail)
    r = run({20: 0.1}, slack=0.001)
    check("but not 20", not r.ok, r.detail)
    r = run({1: 0.4}, slack=0.001)
    check(f"one pixel past the cap ({harness.SLACK_MAX_DEFAULT}) fails, even within the count", not r.ok, r.detail)
    check("the detail names the cap", "each at most" in r.detail, r.detail)
    r = run({1: 0.4}, slack=0.001, cap=0.45)
    check("FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX raises the cap", r.ok, r.detail)
    r = run({5: 0.1, 9995: 0.01}, slack=0.001)
    check("the mean is still held", not r.ok, r.detail)


def test_hdri_tolerance():
    print("B3 the HDRI sky's tolerance")
    text = (ROOT / "Tests" / "test_wgsl_hdri.py").read_text()
    body = text[text.index("def test_sky"):text.index("flat = ws.render(")]
    check("the looser bound only on a CPU (software) adapter",
          'get("adapter_type") == "CPU"' in body and "if software:" in body
          and body.index("p99") > body.index("if software:"))
    check("2e-3 everywhere otherwise", "else:\n        check(\"background = sample_hdri * exposure\", d.max() < 2e-3" in body)


if __name__ == "__main__":
    test_dxc_warning()
    test_golden_slack()
    test_hdri_tolerance()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
