#!/usr/bin/env python3
"""
capture_examples.py — Render every FluidForm example and save a PNG screenshot.

Each example is launched in its own subprocess so Taichi can be initialised
fresh each time.  Scene.show() is monkey-patched to save the accumulated pixel
buffer after <frames> calls and then stop the render loop — no example files
are modified.

Usage
-----
    # Capture all examples (output → Screenshots/)
    python Examples/capture_examples.py

    # Capture specific examples
    python Examples/capture_examples.py example_pipes.py advanced_rocket_engine.py

    # Custom output directory and frame count
    python Examples/capture_examples.py --output docs/images --frames 10

    # If running without a display, prefix with xvfb-run:
    xvfb-run -a python Examples/capture_examples.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ── Ordered capture list ──────────────────────────────────────────────────────
EXAMPLES: list[str] = [
    "example_primitives.py",
    "example_spline.py",
    "example_sweep.py",
    "example_pipes.py",
    "example_lenses.py",
    "example_lattices.py",
    "example_field_infill.py",
    "example_grid_variants.py",
    "example_heat_exchanger.py",
    "example_frosted_glass.py",
    "example_fluid_gyroid.py",
    "example_fluid_system.py",
    "example_pointcloud.py",
    "example_image_import.py",
    "example_mesh_generation.py",
    "example_mesh_import.py",
    "example_mesh_polycore.py",
    "example_references.py",
    "example_sprawling_tree.py",
    "example_threads.py",
    "advanced_rocket_engine.py",
]

# ── Runner code executed in each subprocess ───────────────────────────────────
# Written to a temp file; receives (example_path, output_path, n_frames) as
# argv[1..3].  Patches Scene.show(), then uses runpy to execute the example.
_RUNNER = r"""
import sys, os

def _patch_and_run(example_path: str, output_path: str, n_frames: int) -> None:
    import fluidform.SceneRenderer as _sr
    import numpy as np

    _call_count = [0]
    _orig_show = _sr.Scene.show

    def _patched_show(self):
        _call_count[0] += 1
        if _call_count[0] < n_frames:
            _orig_show(self)
            return

        # ── Save pixel buffer ──────────────────────────────────────────────
        # Use TAA-accumulated buffer when available (cleaner, anti-aliased).
        if self._accum_count > 1:
            buf = self.pixels_accum.to_numpy()   # (W, H, 3) float32 [0,1]
        else:
            buf = self.pixels.to_numpy()

        img_arr = (buf.clip(0.0, 1.0) * 255.0).astype("uint8")
        # Taichi stores (W, H, 3); images expect (H, W, 3) with Y=0 at top.
        img_arr = img_arr.transpose(1, 0, 2)[::-1]

        try:
            from PIL import Image
            Image.fromarray(img_arr).save(output_path)
        except ImportError:
            try:
                import imageio
                imageio.imwrite(output_path, img_arr)
            except ImportError:
                # Last resort: write a raw PPM file.
                h, w = img_arr.shape[:2]
                ppm_path = output_path.replace(".png", ".ppm")
                with open(ppm_path, "wb") as f:
                    f.write(f"P6\n{w} {h}\n255\n".encode())
                    f.write(img_arr.tobytes())
                output_path = ppm_path

        print(f"  saved → {output_path}", flush=True)
        self.window.running = False   # stop the render loop

    _sr.Scene.show = _patched_show

    import runpy
    runpy.run_path(example_path, run_name="__main__")


_example_path = sys.argv[1]
_output_path  = sys.argv[2]
_n_frames     = int(sys.argv[3])
_patch_and_run(_example_path, _output_path, _n_frames)
"""


# ── Main orchestrator ─────────────────────────────────────────────────────────

def _col(code: str, text: str) -> str:
    """ANSI colour helper (gracefully degrades on non-TTY)."""
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "examples",
        nargs="*",
        metavar="EXAMPLE",
        help="Example filenames to capture (default: all)",
    )
    parser.add_argument(
        "--output",
        default="Screenshots",
        metavar="DIR",
        help="Output directory (default: Screenshots/)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=6,
        metavar="N",
        help="Frames to render before capturing (default: 6). "
             "Higher values give cleaner TAA but take longer.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        metavar="SEC",
        help="Per-example time-out in seconds (default: 300).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the list of examples that would be captured and exit.",
    )
    args = parser.parse_args()

    examples_dir = Path(__file__).resolve().parent
    repo_root    = examples_dir.parent

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = args.examples if args.examples else EXAMPLES
    target_paths = [examples_dir / t for t in targets]

    if args.dry_run:
        print("Would capture:")
        for p in target_paths:
            status = "OK" if p.exists() else "MISSING"
            print(f"  [{status}] {p.name}")
        return

    # Write the runner snippet to a temporary file (deleted on exit).
    runner_fd, runner_path = tempfile.mkstemp(suffix=".py", prefix="ff_runner_")
    try:
        with os.fdopen(runner_fd, "w") as fh:
            fh.write(_RUNNER)

        env = os.environ.copy()
        # Ensure the repo root is on PYTHONPATH inside each subprocess.
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(repo_root) + os.pathsep + existing_pp
            if existing_pp
            else str(repo_root)
        )

        passed: list[str] = []
        failed: list[str] = []
        skipped: list[str] = []

        total = len(target_paths)
        for idx, ex_path in enumerate(target_paths, 1):
            prefix = f"[{idx}/{total}]"

            if not ex_path.exists():
                print(f"{prefix} {_col('33', 'SKIP')} {ex_path.name} — not found")
                skipped.append(ex_path.name)
                continue

            out_path = output_dir / (ex_path.stem + ".png")
            print(f"{prefix} {ex_path.name} …", flush=True)

            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        runner_path,
                        str(ex_path),
                        str(out_path),
                        str(args.frames),
                    ],
                    env=env,
                    cwd=str(repo_root),
                    timeout=args.timeout,
                )
                rc = result.returncode
            except subprocess.TimeoutExpired:
                print(f"{prefix} {_col('31', 'TIMEOUT')} {ex_path.name} "
                      f"(>{args.timeout}s)")
                failed.append(ex_path.name)
                continue

            if rc == 0 and out_path.exists():
                size_kb = out_path.stat().st_size // 1024
                print(f"{prefix} {_col('32', 'PASS')} {ex_path.name}  "
                      f"({size_kb} KB → {out_path.relative_to(repo_root)})")
                passed.append(ex_path.name)
            else:
                print(f"{prefix} {_col('31', 'FAIL')} {ex_path.name}  "
                      f"(exit code {rc})")
                failed.append(ex_path.name)

    finally:
        os.unlink(runner_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("─" * 60)
    print(f"Results: {len(passed)} passed  |  "
          f"{len(failed)} failed  |  {len(skipped)} skipped")
    if passed:
        print(f"Images saved to: {output_dir}")
    if failed:
        print(_col("31", "Failed examples:"))
        for name in failed:
            print(f"  • {name}")
    print("─" * 60)


if __name__ == "__main__":
    main()
