# fluidform-core

Compiled kernels for [FluidForm](https://github.com/ondatum-xyz/FluidForm), as one Rust workspace.
Nothing here is published. FluidForm runs without it, and faster with it.

| Crate | What it holds | Depends on |
|---|---|---|
| `crates/mesh` (`ff-mesh`) | mesh simplification against a sampled grid | nothing |
| `crates/python` (`fluidform_core`) | the Python binding, conversions only | PyO3, NumPy |

## Set up

Everything goes in this folder: `.venv` (Python 3.12), `target`, and `.ref` (FluidForm at commit 42a0542, the fixed
reference for comparisons). The Rust version is pinned in `rust-toolchain.toml` (1.100.0). If your `stable` toolchain is
that version, prefix `cargo` commands with `RUSTUP_TOOLCHAIN=stable` and nothing is downloaded; `build.sh` does.

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements-dev.txt
mkdir -p .ref/fluidform && git -C ../FluidForm archive 42a0542 | tar -x -C .ref/fluidform
./build.sh
```

The library side is the branch `feature/rust-core` of FluidForm, in the worktree `FluidForm/.claude/worktrees/rust-core`.

## Test

```bash
.venv/bin/python -m pytest -q tests                       # promises, checked without the kernel's code (about 2 minutes)
cd ../FluidForm/.claude/worktrees/rust-core && PY=../../../../fluidform-core/.venv/bin/python
$PY Tests/run_tests.py export issue309 issue310 sampled_domain mesh_writers                     # with the package
FLUIDFORM_CORE=0 $PY Tests/run_tests.py export issue309 issue310 sampled_domain mesh_writers    # as if it weren't installed
```

## Measure

Run one at a time. Each line of output carries the machine's load average. Results are kept in `bench/results`.

```bash
.venv/bin/python bench/baseline_py.py | tee bench/results/part1_python.jsonl     # before: the Python simplifier and export
.venv/bin/python bench/kernel_rs.py | tee bench/results/part1_rust.jsonl         # after: the kernel
FLUIDFORM_PATH=../FluidForm/.claude/worktrees/rust-core \
  .venv/bin/python bench/export_rs.py | tee bench/results/part1_export.jsonl     # after: a whole export
.venv/bin/python bench/count_sweep.py                                            # triangle counts, six shapes, four tolerances
.venv/bin/python bench/area_growth.py; .venv/bin/python bench/area_cause.py      # why area grows on lattices
```

## What the simplifier promises

Each is checked at the moment of every collapse, and again by `tests/test_simplify.py`, which replays the collapses:

- the moved vertex is within the tolerance, in root mean square, of the planes of the original triangles it stands for;
- the moved vertex, and the centroid and edge midpoints of every triangle changed, read within the tolerance on **the
  sampled grid** (plain trilinear). This is not a bound against the exact formula, nor on points between the probes;
- the link condition holds, so the mesh stays manifold and keeps its genus;
- no surviving triangle turns more than 60 degrees in one collapse, or becomes a sliver;
- a vertex on an edge with other than two triangles never moves.

It does not bound surface area or the angle of the triangles. On a lattice with walls near the voxel size, area grows (by
up to 15% at a half-voxel tolerance): see `docs/decisions.md`.
