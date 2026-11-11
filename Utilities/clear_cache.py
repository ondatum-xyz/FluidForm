#!/usr/bin/env python3
"""
clear_cache.py
==============
Clears the Taichi offline kernel cache.

Taichi caches compiled kernels to speed up subsequent runs.  After code
changes the cache can become stale and cause subtle rendering artefacts or
outright crashes.  Run this script whenever you:

  • Change any @ti.func / @ti.kernel in fluidform/ (e.g. scene_renderer.py, primitives.py)
  • Upgrade Taichi
  • See unexpected rendering artefacts that disappear after a clean run

Usage
-----
    python Utilities/clear_cache.py
"""

import subprocess
import sys


def main():
    print("Clearing Taichi offline kernel cache…")
    result = subprocess.run(
        [sys.executable, "-m", "taichi", "cache", "clean"],
        capture_output=True,
        text=True,
    )

    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())

    if result.returncode == 0:
        print("Cache cleared successfully.")
        print("Note: the next run will recompile all kernels — this takes a few minutes.")
    else:
        print(f"Warning: cache clean exited with code {result.returncode}.")
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
