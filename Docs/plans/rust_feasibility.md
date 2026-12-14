# A Rust overhaul of FluidForm: feasibility, benefits and costs

*Study of 13 December 2026: profiling, eight spikes, a review of the ecosystem, and an independent review of this document. Run on `origin/main` at beafacc (before #343) on an Apple Silicon Mac (4 performance and 6 efficiency cores, Metal), with CPython 3.12 and NumPy 2.5.5.*

**Limits of the evidence.** The machine was shared by the study's own agents (load average 3–18 on 10 cores), so timings are best-of-several, alternated against the baseline, and quoted as ranges where runs disagreed; medians were up to about 3× the best-of figures in the noisiest runs. The evaluator benchmarks use synthetic scenes (random unions of up to 15 primitive kinds); the heat exchanger is the only real model measured. Figures marked *estimate* or *projected* were not measured end to end.

## The answer

**A Rust overhaul is feasible but not worth it. A small optional Rust package is: a few kernels, behind the existing pure-Python path.**

- **Keep Python as the library.** About 33k of FluidForm's 37k lines have no speed reason to move: the API, the IR, WGSL generation, the renderer's orchestration, the viewer, I/O. Sampling and rendering already run on the GPU wherever there is an adapter, and there the wait is almost entirely the GPU itself. Python interpreter overhead is under 1% of any large job.
- **Fix the biggest waits in Python first.** Of the eight largest measured waits (listed in section 3), six shrink with no Rust: the feature-size check (45–62 s → 1.5 s), lattice simplification (stop when a round removes little), topology optimisation (21–28 s → 10 s), the orientation search (3.8 s → 0.6 s), GPU call overhead (2×), and 3MF export (38.8 s → about 25 s implemented; about 13 s *projected* with parallel compression, not yet built).
- **Then add one optional Rust package, `fluidform-core`, for what NumPy does badly:**
  1. **the CPU evaluator of the traced formulas** (plan E4), the anchor (since demoted below the simplifier: see the update in section 7). On the scenes tested it is 0 ULP from NumPy on 5 of the 7 target platforms; about 2–5× faster on one thread and 7–20× on all cores for synthetic scenes, and 1.1–2.8× and 7–13× for the heat exchanger's real formulas. It needs a structure-keyed cache and a small-input threshold, below which it is slower than NumPy. Wheels are 0.16–0.29 MB;
  2. **once the package exists**, the kernels already prototyped: threaded marching cubes (an exact port), the 3MF formatter, the FEA operator, and possibly a simplifier that keeps FluidForm's SDF guarantee (no library keeps it, but the early stop may make it unnecessary).
- **Keep `fluidform` itself pure Python** (a `py3-none-any` wheel, built with setuptools as now), with the Rust code as an optional extra (`fluidform[fast]`), and keep the NumPy path permanently as the reference and the fallback. FluidForm then still installs and runs everywhere it does today, with no Rust needed to build it.
- **Don't** move the GPU host code, the viewer or the IR to Rust, and don't write formulas in Rust. That is 35–120 person-weeks; the GPU host move was measured (2.7) and would save about 0.3 s per process and 0.3–0.4 ms per call.

The Rust work only pays for shapes written as traced formulas, so **E2 and E3 come first**: the slowest CPU build measured (the heat exchanger, 110 s) is raw NumPy `CustomSDF` code that Rust can't touch until it is traced.

## 1. Where the time goes today

Measured per workload, with each cost classified as NumPy arithmetic, Python loops, third-party compiled code (scipy, scikit-image, trimesh), GPU, or I/O.

| Workload | GPU path | CPU-only path | What dominates |
|---|---|---|---|
| Import and first GPU use | about 0.8–1.2 s before any work | same, without the GPU part | imports of trimesh, scipy, scikit-image; wgpu device creation; wgpu-py parsing its C header on first use of each struct (0.37 s per process, measured in 2.3) |
| Sampling 256³, simple shape | 0.024 s warm (first call 0.6–1.0 s, shader compile) | 1.35 s | GPU / NumPy arithmetic |
| Sampling, lattice | 0.015 s warm | 1.7 s | GPU / NumPy arithmetic |
| Sampling, heat-exchanger scene | 0.043 s warm | 7.8–9 s | GPU / NumPy arithmetic in the example's own NumPy formulas |
| Heat-exchanger build (the example's real build) | **12–17.5 s** (two runs) | **110 s** | GPU: 194 small GPU calls (8 s, of which buffer handling through wgpu-py 3.2 s and NumPy packing 2.5 s) and a per-island scipy loop (4.5 s). CPU: 97% NumPy arithmetic |
| Marching cubes | 0.02–3.8 s (up to 20M triangles) | same | scikit-image (compiled) |
| Mesh simplification (#309 tolerance) | 1.7 s simple; **35 s lattice 128³; 215 s lattice 256³** | same | NumPy rounds of an irregular graph algorithm |
| 3MF write, lattice 512³ (20M triangles) | **38.8 s** | same | Python string formatting and zlib deflate, roughly a third and two thirds (the agents' splits differ) |
| STL write, same | 4.6 s | same | trimesh hashing and normals; the write itself is small |
| Path-traced render, warm | 0.33–2.6 s | GPU only | 97–98% GPU time; host 0.03–0.09 s |
| FEA solve, 179k voxels | – | 4 s | memory-bound NumPy operator (2.1 s), SuperLU (0.85 s) |
| Topology, 31 iterations | – | 21–28 s | **SuperLU refactorised every iteration: 52%** |
| Feature-size check, lattice | – | **45–62 s** (load 17 vs 5–13) | a Python loop doing a full-grid scan per region |
| Orientation search, 50 directions | – | 3.8–4.7 s | re-samples the same SDF 50 times |
| Lattice metrics | – | 11–15 s | scipy distance transform, single-threaded |

**What this means:**
- **For GPU users** a Rust core could cut roughly 25–40% of total time (*estimate*), and most of that is start-up, wgpu-py call overhead and mesh post-processing, which section 2.7 shows a Python fix largely recovers.
- **For CPU-only users** (CI, servers, machines without a GPU) the cost is single-threaded NumPy, and a Rust evaluator could cut most of it (*estimate*, resting on the heat exchanger's extrapolated build in 2.6). How many FluidForm users run without a GPU is unknown.
- **Python interpreter overhead is small almost everywhere**: under 1% for batches of more than 100k points. It matters only for small queries (0.2–1 ms per call) and Python loops over regions.

## 2. The spikes

### 2.1 Rust CPU evaluator (branch `spike/rust-eval`)

`fluidform/ir/tape.py` flattens a whole IR tree into a list of scalar instructions, using the existing formula tracer (constant folding, common subexpressions, register reuse). A PyO3 extension interprets the list in float64, in 256-point chunks, across all cores, with the GIL released.

| Scene | Points | NumPy | Rust, 1 thread | Rust, all threads |
|---|---|---|---|---|
| Sphere | 256³ grid | 0.169 s | 0.040 s (4.2×) | 0.013 s (12.9×) |
| 50 smooth-unioned transformed shapes | 2M | 3.0–5.9 s | 0.86–1.11 s (3.2–5.4×) | 0.16–0.23 s (17–25×) |
| Same | 256³ grid | 33.9 s | 8.25 s (4.1×) | 1.71 s (19.8×) |
| 120 shapes of every converted kind, grouped, all booleans | 2M | 8.4 s | 2.24 s (3.8×) | 0.46 s (18.2×) |

- **The NumPy baseline moved by 1.6× between runs** under load; the quietest paired run gives 3.2× on one thread and 17× on all threads for the 50-shape scene (`spike/tape-alternatives`, `alt_results.txt`). The raw outputs of this spike's own runs were not committed.
- **Exact on what was tested:** bitwise identical to `numpy_eval.evaluate` on 500,000 points per scene, including 0, 1e-300, infinities and NaN, on one thread and on all (I reran `rust/bench/check_rs.py` myself). The scenes use up to 15 of the 19 converted primitive kinds. On other platforms the system maths library could differ from NumPy's by about 1 ULP in `hypot`, `atan2` and `sin`, and NumPy uses its own SIMD kernels for some functions on AVX-512 machines; in 2.5 no difference appeared.
- **Small inputs get slower with threads:** a single sphere on a 4-core Intel Mac ran at 0.6× NumPy on all threads (thread-pool start-up). The evaluator needs a threshold below which it runs one thread, or hands back to NumPy.
- **Small:** a 251 KB abi3 wheel covering Python 3.10 and up; a clean build takes 16 s, an incremental one 9 s. The call overhead is 0.5 µs.
- **No per-shape Rust.** Every shape arrived through the formula tracer. Converting a shape's formula in Python (plan E2) is therefore the whole cost of Rust support for it.
- **Coverage today: 19 of 57 shape types.** E2 (#343, #344 and the rest) brings in the other closed-form shapes. Shapes that read data (grids, point sets, fields) need a few buffer opcodes, about 1–2 days for GridSDF; point sets are better as dedicated kernels. **`CustomSDF` written as raw NumPy can't use it** until it is written in the formula vocabulary (plan E3). This matters: the slowest CPU build profiled, the heat exchanger, spends almost all its time in exactly such code.
- **Against fidget**, the mature Rust SDF engine (single precision): this float64 interpreter is about 4× faster than fidget's interpreter; fidget's JIT is about 2.6–3× faster again. A float64 JIT might add 1.5–2×; not needed to clear the bar.

### 2.2 Meshing and export (branch `spike/rust-mesh`)

- **Marching cubes:** a line-by-line port of scikit-image's Lewiner method (about 400 lines) gives **identical meshes** on all six test grids: the same faces and vertices, watertight. It is only 1.5–2.5× faster on one thread, because scikit-image is already compiled; with threads, 6–9×. At 512³ a lattice export goes from 4.5–6.1 s to about 2 s of meshing.
- **The writers matter more.** The Rust 3MF writer produces byte-identical text about 7× faster, and parallel deflate cuts compression from 28 s to 4.3 s at the same size: a 512³ lattice 3MF export, meshing included, goes from about 44 s to about 9 s. A Rust STL writer is 4–5× faster.
- **GPU marching cubes isn't worth it for export:** at most 0.6 s saved over Rust at 512³, with an exact Lewiner port in WGSL much harder to build and verify.
- **No existing Rust crate reproduces scikit-image's topology**; porting it was the better route.

### 2.3 Python-only fixes (branch `spike/python-fixes`)

The largest costs in section 1 were tested for fixes that need no Rust. Each result was checked against the original.

| Fix | Before | After | Speedup | Result |
|---|---|---|---|---|
| Feature-size check: per-region work on bounding boxes (`ndimage.find_objects`) | 44–48 s | 10–12 s | 4–4.5× (the region loop itself ~75×) | bitwise identical |
| … plus the `edt` package (compiled, on PyPI) for its distance transforms | 44–48 s | 1.3–1.5 s | **~33×** | identical masks; sizes within 2e-10 |
| Orientation search: sample the SDF and gradient once | 3.8 s CPU / 0.95 s GPU | 0.6 s / 0.45 s | 6.7× / 2× | identical choice and reports |
| Topology (31 iterations): better ordering for the coarse SuperLU, and a deeper multigrid hierarchy for 3D parts | 21–25 s | 10 s | **2.1–2.5×** | densities within 4e-6, no solid/void flips; topology tests pass |
| GPU point evaluation: pack xyz without padding, reuse buffers, a faster path round wgpu-py's type parsing | 194 calls: 5.6–6.0 s | 2.8–3.0 s | 2× (heat-exchanger build 12.4 → 9.4 s) | GPU output bitwise identical |
| Heat exchanger: one 3D labelling instead of ~580 2D calls | 5.5 s | 5.3 s | small | identical |
| 3MF text: one format over a repeated row template | 2.7 s (5M triangles) | 1.75 s | 1.3–1.9× | byte-identical file |
| 3MF compression: zlib in 8 parallel chunks (zlib releases the GIL), *measured in a throwaway script, not on the branch* | 8.0 s | 1.5 s | 5.3× | same size, decompresses identically; compressed bytes differ |
| STL: write a NumPy structured array, *measured in a throwaway script, not on the branch* | 2.2 s | 1.74 s | 1.26× | normals within 3e-11 |

- **Projected to the 512³ lattice:** the template change alone (on the branch) takes the 3MF export from 38.8 s to about 25–30 s; with parallel compression, about 13 s, against about 9 s with the Rust writer. Parallel compression needs FluidForm to write the zip entry's deflate stream itself, because `zipfile` has no API for pre-compressed data: a few days' work.
- **The GPU fix's faster type lookup relies on wgpu-py's private cffi internals**, so it may break when wgpu-py changes; the buffer reuse and packed input don't.
- **Lattice metrics** (11–15 s in section 1, mostly scipy's single-threaded distance transform) would likely gain from the same `edt` package. Not measured.
- **`edt` is LGPL-3.0-or-later.** Fine as an optional dependency of an Apache-2.0 project; it should not be vendored.
- The branch has the code changes; the timing scripts and logs are in the study's scratch directory, not committed.
- **wgpu-py's per-process header parsing** is 0.37 s, not the 1.5 s first estimated, and comes from wgpu-py's use of cffi's in-line mode. The real fix is upstream: wgpu-py shipping a precompiled cffi module.
- **The heat exchanger's biggest remaining cost is in the example, not the library:** it builds 556M points in NumPy and uploads them. Using the existing GPU grid path (`sample_grid_union`) would remove the upload. Not tried.

### 2.4 FEA operator and simplifiers (branch `spike/rust-kernels`)

**FEA operator** (the matrix-free stiffness product, `fea._System.apply`): a Rust version matches NumPy to 3e-16 and gives the same solve (11 iterations, the same displacement). Threads write without atomics, by splitting elements into eight groups that share no node.

| | NumPy | Rust, 1 thread | Rust, 8 threads |
|---|---|---|---|
| Operator, 179k elements | 18.2 ms | 12.5 ms (1.4×) | 5.7 ms (3.2×, at twice the CPU) |
| Whole solve | 2.9–3.1 s | 2.6 s (−15%) | 1.65–1.98 s (−35 to −45%) |

NumPy's version is already good: its small matrix product runs on Apple's BLAS and the rest is memory-bound. An assembled scipy sparse matrix is slower (24 ms per product, 400 MB). After Rust, SuperLU and building the coarse levels are the largest pieces. **Verdict: not worth a wheel on its own; carry it if the wheel exists anyway.**

**Mesh simplification:** FluidForm's simplifier promises that every vertex it moves, and five probes on every triangle it changes, lie within the tolerance of the sampled SDF, while keeping the mesh manifold and its genus, and locking block seams. Measured on two meshes at 128³:

| | FluidForm | Fastest library (meshoptimizer, fast-simplification, pyfqmr) | pymeshlab |
|---|---|---|---|
| Simple part, 94k → 3.5k triangles | 1.6 s, max deviation 0.050 (= tol) | 0.02–0.06 s, 0.097–0.134 | 0.78 s, 0.097 |
| Gyroid lattice, 688k → 611k | 14.3 s, max deviation 0.050, topology kept | 0.19–0.5 s, 0.21 (4× tol), 14–17% of probes over, topology changed | 1.4 s, 0.21, topology kept |

- **No library keeps the guarantee:** they go 2–4× over the tolerance because none can reject a collapse against the SDF, and most change the topology of block-meshed lattices. Adopting one would weaken what the docs promise.
- **On lattices the simplifier is poor value in any language:** 14–18 s to remove 11% of the triangles. Capping its rounds shows why (same lattice and tolerance):

  | Rounds at most | Lattice: removed, time | Simple part: removed, time |
  |---|---|---|
  | 1 | 4.7%, 2.0 s | 14%, 0.26 s |
  | 2 | 7.4%, 3.7 s | 26%, 0.39 s |
  | 8 | 10.7%, 13.2 s | 71%, 0.98 s |
  | all (stops at 16) | 11.2%, 17.6 s | 96%, 1.63 s |

  Each round costs about 1.7 s on a 688k-triangle lattice whatever it removes, because every round sweeps the whole mesh in NumPy. On a lattice the mesh is already close to minimal at this tolerance. So: skip simplification by default for lattices, or stop when a round removes under about 1% (a one-line change); a Rust port matters only for meshes that do simplify well and are large.
- **A Rust port** (a priority-queue edge collapse with the same four checks inline, reading the grid directly instead of calling back into Python) would be about 600–1,000 lines, and an estimated 0.1 s and 0.3–1 s on these meshes. Not built.

(The simplifier's times differ between agents because the tolerances differed: 0.05 here, half a voxel in the meshing spike's runs, `rust-mesh/bench/results.txt`.)

### 2.5 Wheels on every platform (branch `spike/rust-wheels`)

A spike workflow built the evaluator as abi3 wheels on GitHub's hosted runners and checked each against NumPy on its own platform ([run 49039701912](https://github.com/ondatum-xyz/FluidForm/actions/runs/49039701912), all 11 jobs green).

| Platform | Wheel | Build | Bitwise with NumPy | Speedup, 1 thread | Speedup, all threads (3–4 cores) |
|---|---|---|---|---|---|
| Linux x86_64 (manylinux2014) | 286 KB | 15 s | yes, 0 ULP | 2.8–4.6× | 7.6–9.7× |
| Linux aarch64 (native runner) | 283 KB | 17 s | yes, 0 ULP | 3.0–3.6× | 7.6–13.8× |
| macOS arm64 | 251 KB | 28 s | yes, 0 ULP | 4.0–6.1× | 6.8–10.8× |
| macOS x86_64 | 262 KB | 55 s | yes, 0 ULP | 2.9–5.1× | 9.0–15.5× for the larger scenes; 0.6× for a single sphere (thread start-up) |
| Windows x64 | 158 KB | 43 s | yes, 0 ULP | 3.2–5.7× | 5.1–14.9× |

- **0 ULP in every log,** on 200,000 points per scene, including the NaN and infinity cases. The CI gate itself was a relative difference of 1e-12, not bitwise equality. Tested: 5 of the 7 platforms wgpu-py ships for (not 32-bit or arm64 Windows), CPython 3.12 only, three synthetic scenes. A wider set of inputs, Pythons and platforms is needed before promising bitwise equality.
- **The whole matrix took 2 min 52 s of wall time and about 9 runner-minutes,** free on a public repo. The sdist is 11 KB.
- **On a 4-core runner the single-thread speedup is lower** (2.8–3.6× on the busiest scene on Linux): the ≥3× bar is met with threads everywhere, and on one thread on most platforms.
- **One setting to change:** the repo's Actions policy allows only GitHub's own actions plus three named ones, so `PyO3/maturin-action` was blocked. The spike runs maturin directly (in the manylinux container on Linux), which works; allowing `PyO3/maturin-action` would simplify the release workflow.

### 2.6 Memory, interactive edits and the heat exchanger (branch `spike/rust-checks`)

**Memory.** NumPy keeps 16–20 full-size float64 temporaries alive while it evaluates a formula: about 250 bytes per point on top of the input. The Rust interpreter needs only the 8-byte output.

| Scene | Points | NumPy peak growth | Rust |
|---|---|---|---|
| 50 smooth-unioned shapes | 2M | 428 MB | 15–17 MB |
| Same | 256³ | 3.6 GB | 130 MB |
| 120 mixed shapes | 256³ | 4.1 GB | 130 MB |

FluidForm's sampler already evaluates in 1M-point chunks, so the product never hits NumPy's ceiling (about 320³ in 8 GB in one call). The gain is lower memory pressure (about 250 MB per chunk today) and simpler code, not a bigger maximum grid.

**Interactive edits** (change one parameter, re-evaluate a probe or a slice):

| Scene, points | NumPy | Rebuild the tape + Rust, all threads | Cached tape, new parameters + Rust, all threads |
|---|---|---|---|
| 50 shapes, 10k | 12.9 ms | 13.6 ms | 2.7 ms |
| 50 shapes, 100k (a 316² slice) | 137 ms | 22 ms | 12 ms |
| 120 shapes, 10k | 26 ms | 34 ms | 7.6 ms |
| 120 shapes, 100k | 274 ms | 47 ms | 38 ms |

Building a tape takes 11–26 ms, as long as NumPy takes for a small probe. **A tape cache keyed by structure, with parameters passed separately (as WGSL already does with `P[b + o]`), is required** for Rust to help small interactive queries. A 70-line prototype works and stays bitwise equal, but stops parameter arithmetic folding, making tapes 11–23% longer and evaluation 25–40% slower than a folded tape. The fix is a parameter-table operand in Rust and a scalar pre-pass for parameter-only expressions.

**The heat exchanger, traced** (plan E3's value). Its formulas, rewritten in the formula vocabulary, all lower onto the existing tape with no new instructions, and match the original NumPy bit for bit on 1M points per part.

| Formula, 1M points | NumPy original | Traced, on NumPy | Rust, 1 thread | Rust, all threads |
|---|---|---|---|---|
| Plug-finding scan part | 0.43 s | 0.38 s | 0.17 s (2.5×) | 0.034 s (13×) |
| Wall part | 0.32 s | 0.34 s | 0.17 s (1.9×) | 0.031 s (10×) |
| Housing part | 0.30 s | 0.30 s | 0.11 s (2.8×) | 0.023 s (13×) |
| Gyroid core alone | 0.054 s | 0.052 s | 0.048 s (1.1×) | 0.008 s (7×) |

- Tracing alone gains nothing: the traced formula on NumPy runs at the same speed. The gain is all Rust's.
- The plugs, not the gyroid, dominate. On one thread the gyroid gains almost nothing, because its `sin` and `cos` run at the same speed in Rust as in NumPy.
- Estimated for the whole 110 s CPU-only build: about 40 s on one thread, about 10 s on all cores. Scaled from these measurements, not a measured full build.

### 2.7 The GPU host: wgpu-py against Rust's wgpu (branch `spike/native-wgpu`)

FluidForm's own kernels (a 50-shape smooth union and a gyroid lattice), run through FluidForm, through wgpu-py with reused buffers, and from Rust on wgpu 29 (the core wgpu-py bundles) and wgpu 31. All results bit-identical. Best-of, milliseconds, the two scenes separated by a slash:

| Operation | FluidForm | wgpu-py, buffers reused | Rust, wgpu 29 | Rust, wgpu 31 |
|---|---|---|---|---|
| Start-up to a device | 330–390 | same | 17–26 | 26–33 |
| Pipeline, shader never compiled before | 145–524 | same | 90–464 | 76–440 |
| Evaluate 1k points | 2.05 / 2.04 | 1.64 / 1.88 | 1.24 / 1.60 | 0.27 / 0.26 |
| Evaluate 4M points | 47 / 35 | 34 / 37 | 30 / 19 | 25 / 18 |
| 200 calls of 10k points | 668 / 419 | 389 / 547 | 330 / 334 | 103 / 102 |
| Grid 256³ | 62 / 25 | 43 / 9.1 | 48 / 9.8 | 48 / 9.8 |

- **The ~1.5 ms floor on every small call is not Python.** wgpu 29's Metal backend polls a finished command buffer with a 1 ms sleep (`wgpu-hal` 29.0.4, `metal/device.rs`, checked); wgpu 30 and later wait on a condition variable. Rust on wgpu 29 shows the same floor. wgpu-py will get the fix free when it bundles wgpu-native 30 or later (wgpu-native is still on 29).
- **Python's own cost is 0.3–0.4 ms per call**; FluidForm's wrapper adds 0.4–1.5 ms more (new buffers, a temporary readback buffer, a second copy), all fixable in Python.
- **Start-up:** about 300 ms of wgpu-py's 330–390 ms is cffi parsing wgpu-native's C header at run time (see 2.3). Precompiled bindings upstream would remove it.
- **Shader compilation** costs the same from Rust: Apple's Metal compiler dominates, and macOS already caches compiled shaders per user. No pipeline cache is reachable on Metal from either side. Keeping the emitted WGSL text stable for a given structure is what lets the macOS cache hit.
- **Large jobs** gain nothing from a native host.

**For the heat-exchanger build's 194 calls a native host would save 0.3–0.5 s, and about 0.3 s per process.** Python-side buffer reuse, batching, and the next wgpu-py would come within about 0.3 ms per call and 30 ms per process of it. **Moving the GPU host to Rust is not justified on performance,** and it would drag the viewer and controls panel with it.

### 2.8 Existing packages instead of our own wheel (branch `spike/tape-alternatives`)

The same tape, run by numexpr and by Numba (two ways), against Rust. Best-of seconds, one thread / ten threads:

| Scene, points | NumPy | Rust | numexpr | Numba, tape interpreter | Numba, code generated per scene |
|---|---|---|---|---|---|
| 50 shapes, 2M | 3.00 | 0.94 / 0.18 | 2.53 / 0.84 | 1.82 / 0.32 | 0.92 / 0.18 |
| 50 shapes, 256³ | 25.4 | 6.9 / 1.29 | 20.2 / 6.0 | 10.9 / 1.92 | 5.5 / 1.08 |
| 120 shapes, 256³ | 54.9 | 16.4 / 3.1 | 42.6 / 13.4 | 24.6 / 4.3 | not run |
| Exact (0 ULP)? | – | yes | only with `optimization='none'` (its default rewrites `x / c` as `x * (1/c)`, up to 6,533 ULP off) | yes | yes |
| First-call cost | – | none | none | 1.3–1.6 s JIT per process | 62 s compile (50 shapes), 492 s and 5 GB (120 shapes) |
| Install | – | 0.57 MB | 0.8 MB | ~154 MB (numba plus llvmlite), and pins `numpy<2.6` | same as the interpreter |

- **numexpr** barely beats NumPy on one thread and is 4–5× slower than Rust on all cores.
- **Numba's interpreter** is the only credible option without a wheel of our own: exact, within 1.4–2× of Rust. But it is a 154 MB dependency that pins NumPy below the next release, has lagged new Python versions by 2–6 months, imports in 160–185 ms, and costs 1.5 s of compilation on first use in each process. That is the kind of compiled dependency the Taichi removal was about.
- **Numba's generated code** matches Rust but takes minutes to compile per scene.

**The Rust wheel is better on every count**: faster, exact, 0.57 MB, and no upstream pin. The Numba interpreter is the fallback if building our own wheels ever becomes a problem.

### 2.9 Threaded NumPy (branch `spike/threaded-numpy`)

Plain NumPy evaluation of each chunk on a thread pool (NumPy's ufuncs release the GIL), against Rust. Bitwise identical to the single call in every configuration. Best-of seconds; the speedup is against one NumPy call; load 5–14.

| Configuration | 50 shapes, 2M | 120 shapes, 2M | 50 shapes, 256³ | 120 shapes, 256³ |
|---|---|---|---|---|
| NumPy, one call | 3.10 | 7.16 | 30.5 | 65.6 |
| NumPy, best thread pool (4–8 workers, 256k chunks) | 1.73 (1.8×) | 4.33 (1.7×) | 17.9 (1.7×) | 43.0 (1.5×) |
| Rust, one thread | 0.95 (3.3×) | 2.62 (2.7×) | 7.4 (4.1×) | 19.4 (3.4×) |
| Rust, all threads | 0.175 (18×) | 0.45 (16×) | 1.50 (20×) | 4.45 (15×) |

- **Threading NumPy gains 1.5–1.8× and stops at 4 workers.** More workers or 1M-point chunks are slower. A 3,000–6,000-instruction formula is thousands of separate passes over memory per chunk, so memory bandwidth, not the GIL, is the limit.
- **Rust on all threads stays 10–12× ahead of the best thread pool**, and Rust on one thread beats it 1.5–2.4×.
- **Memory doesn't grow:** 256k chunks keep peak memory at 360–500 MB, below the single call's 510–580 MB.
- **Worth doing anyway in the NumPy fallback:** a cheap 1.5–1.8× for CPU-only users without the Rust package. Added to step 1 of section 7.

The counterfactual doesn't weaken the case for the Rust evaluator.

## 3. What Rust is not needed for

The eight largest waits measured, and what fixes them:

| Wait | Today | Fix without Rust | After |
|---|---|---|---|
| Simplification, lattice 256³ | 215 s | stop when a round removes little, or skip on lattices (2.4) | most of it gone (*estimate*, from the 128³ rounds) |
| Heat-exchanger build, CPU only | 110 s | none in Python: needs tracing (E3) plus a faster evaluator | about 10–40 s with Rust (*estimate*, 2.6) |
| Feature-size check, lattice | 45–62 s | per-region bounding boxes, plus the `edt` package | ~1.5 s |
| 3MF, 512³ lattice | 38.8 s | template formatting (built); parallel zlib (*projected*) | ~25–30 s; ~13 s |
| Topology, 31 iterations | 21–28 s | coarse-solver ordering and depth | 10 s |
| Heat-exchanger build, GPU | 12–17.5 s | packed GPU input, buffer reuse; move the example's own sampling to the GPU grid path (not tried) | 9.4 s |
| Lattice metrics | 11–15 s | the `edt` package (*not measured*) | – |
| STL, 512³ lattice; orientation search | 4.6 s; 3.8 s | structured-array writer (*throwaway script*); sample once | 3.7 s (*projected*); 0.6 s |

**What genuinely needs compiled code that FluidForm would own:**
- **The CPU formula evaluator.** NumPy can't fuse a formula's operations, and keeps 16–20 full-size temporaries alive (2.6); the Rust tape interpreter fuses them into 256-point chunks across all cores, exactly on what was tested (2.1, 2.5). Threading NumPy recovers only 1.5–1.8× of it (2.9).
- **Possibly, mesh simplification with the SDF guarantee.** No library keeps it (2.4), but stopping early may be enough.
- **Smaller wins, worth having only once a wheel exists:** threaded marching cubes and a seam weld (a few seconds at 512³), the 3MF text formatter (about 7 s → 1 s at 512³), the FEA operator (15–45% of a solve).

Python interpreter overhead was never the problem: it is under 1% for batches of more than 100k points. FluidForm is slow where it is single-threaded, does redundant work, or uses an algorithm that scales badly, and those are mostly fixable where they are.

## 4. Scopes

| Scope | What moves to Rust | Effort | Risk | Verdict |
|---|---|---|---|---|
| **S1: Rust kernels** | the formula evaluator, then marching cubes and welding, writers, the FEA operator, possibly simplification | 8–12 person-weeks (steps 4–7 of section 7, plus tracing the sections and contingency) | low to medium (packaging, see 5) | **Recommended** |
| S2: Rust core | S1 plus the IR, sections, analysis, physics kernels and the GPU host code (wgpu directly) | 35–55 person-weeks (S1, plus the IR 4–6, sections 2–3, analysis 3–4, physics 2–3, GPU host 6–10, viewer and controls 6–10, test rework 4–6) | high | No |
| S3: Full rewrite, Python bindings (like polars) | everything | 80–120 person-weeks (parity with 37k lines, a new Rust API, and rewritten tests, examples and docs) | very high | No |

**Why S2 and S3 cost so much more:** wgpu-py and Rust's wgpu each run their own GPU device and can't share buffers, so moving the GPU host code drags the viewer, the window and the controls panel with it. The tests also reach into internals constantly (76 suites import the WGSL modules).

**What they would buy that S1 doesn't:**
- **Browser use:** FluidForm doesn't run in Pyodide today anyway (wgpu-py has no WebAssembly build and its browser backend is a stub), and the WGSL it emits is already WebGPU code a browser can run. S1's evaluator can be compiled to WebAssembly if its core stays free of PyO3.
- **Use from Rust:** nothing in the repo or its issues asks for it.
- **Dropping wgpu-py:** it lags upstream wgpu by about two major versions (wgpu-native 29 against wgpu 31) and costs about 0.3 s of start-up per process and 0.3–0.4 ms per call (2.7). Replacing it means owning the window and UI stack for, at most, those savings.

**The strongest case for more Rust, and why it doesn't change the verdict:**
- **A JIT:** fidget's JIT is 2.6–3× faster than the interpreter, and Numba's generated code matches the interpreter. A float64 JIT could be added inside S1 later, if CPU evaluation becomes the bottleneck.
- **Memory:** NumPy peaks at 3.6–4.1 GB on a 256³ grid in one call, Rust at 130 MB (2.6). That matters on 7 GB CI runners and laptops, and S1 delivers it.
- **Interactive edits:** a cached tape is about 10× faster than NumPy at 100k points (2.6). S1 delivers it.
- **A native GPU host:** wgpu 31 from Rust is about 4× faster for small calls (2.7), but most of that is a 1 ms sleep fixed in newer wgpu, which wgpu-py will inherit.
- **WebAssembly:** possible for the evaluator, but the spike's `lib.rs` mixes PyO3 into the core; it would need splitting into a pure crate and a binding crate.
- **Contributor appeal and safety:** Rust may attract some contributors and is memory-safe, but the interpreter uses `unsafe` slot access (guarded by a validation pass), and the project has one maintainer today.

## 5. The cost of S1

- **Packaging: a separate optional package.** `fluidform` stays a pure-Python `py3-none-any` wheel built with setuptools, so its sdist needs no Rust. The Rust code ships as `fluidform-core` (as the spike already builds it), installed by `pip install fluidform[fast]`. One abi3 wheel per platform covers all supported Pythons: 7 wheels to match wgpu-py's platforms, plus 7 for free-threaded 3.14 until abi3t (Python 3.15), plus its sdist. GitHub's hosted runners cover every platform, free on a public repo; the spike's whole matrix took under 3 minutes. GitHub's last Intel Mac runner retires around autumn 2027; maturin cross-compiles.
- **The new coupling:** `fluidform` and `fluidform-core` must agree on the tape format. Put a version number in the tape header, have `fluidform` check it, and fall back to NumPy on a mismatch.
- **Every library that made Rust mandatory paid in install failures** on platforms without wheels: cryptography (2021), jsonschema through rpds-py, orjson, pendulum on 32-bit and FreeBSD. An optional package with the NumPy path behind it avoids this, as pendulum's pure-Python fallback did, and keeps the lesson of the Taichi removal: no compiled dependency the project can't do without.
- **Three backends per opcode, permanently:** every new vocabulary operation needs NumPy, WGSL and Rust implementations, kept equal by differential tests. Formulas themselves stay single-source.
- **Testing:** differential tests of Rust against NumPy at a stated tolerance (1e-12 relative, as the spike's CI used), plus fuzzing on random trees, on CPython 3.11–3.14 and free-threaded 3.14. Build the wheel as `abi3-py311` to match FluidForm's minimum (the spike used py310). The interpreter's `unsafe` slot access should be fuzzed and run under Miri.
- **Supply chain:** pin the Rust toolchain (`rust-toolchain.toml`) rather than piping rustup's installer in CI as the spike does; run `cargo-deny` or `cargo-audit` on the crates (pyo3, numpy, rayon); publish with trusted publishing and attestations, as `fluidform` already does.
- **Contributors:** formula, example and Python work needs no Rust. Changes to the evaluator or kernels need a Rust toolchain. The self-hosted Mac runner needs rustup and a build cache.
- **Ongoing cost:** roughly 1–2 weeks a year (*estimate*) for PyO3 and numpy-crate upgrades (they move in lockstep), toolchain bumps, new Python versions and the wheel matrix.
- **Bus factor:** the spikes' Rust was written in a day by agents. Before shipping, someone has to own it, review it and be able to debug it.
- **Licences:** fidget (MPL-2.0) was only used for comparison and must not be vendored; `edt` (LGPL-3.0-or-later) stays an optional dependency.

## 6. Changes to the plan

1. **E4 keeps the NumPy evaluator.** The plan says to delete it after the switch. With traced formulas it costs nothing to keep, and it is the tests' independent reference and the fallback where there is no wheel.
2. **E4's spike is done:** the go criteria are met on the scenes and platforms tested (2.1, 2.5); E4a must widen both.
3. **E3 matters more than it looked:** raw-NumPy `CustomSDF` code is the slowest CPU path measured and can't benefit from Rust until it is traced. The heat-exchanger example should be traced, or move its sampling to the GPU grid path.
4. **One owner for export speed:** Rust meshing and writers on the CPU, not GPU marching cubes.
5. **New, before any Rust:** the Python fixes in 2.3, as ordinary PRs.

## 7. Recommended order

> **Update, 14 December 2026: the simplifier comes before the evaluator.** The next-steps study
> (`Docs/plans/next_steps.md` on `docs/next-steps`) measured whole workflows after step 1's fixes, and the work
> that followed it measured the simplifier again.
>
> - **The evaluator is no longer the bottleneck of any measured workflow.** With the threaded NumPy sampler
>   (#351) a CPU sample costs 0.65–1.9 s at 256³ and 6–15 s at 512³. All sampling together is 7% of a CPU
>   export-and-checks workflow at 256 and 0.2% with a GPU. A 7–13× evaluator saves seconds.
> - **The simplifier is the largest wait in an export**, 97–99% of its time when a tolerance is set, and the
>   early stop does not help a mesh that simplifies well. Python has since given what it can: 13 to 8.5 µs
>   per input triangle with identical meshes (one minimum over each vertex's neighbours in place of a ring
>   list per candidate). The rest is structural: collapses made in one round must not touch, so a round
>   removes about 15% of the mesh at most, and a million triangles take 24 sweeps. A priority-queue collapse
>   in compiled code has no rounds. The estimate of 0.3–1 s in 2.4 stands, unbuilt.
> - **Lattice metrics** were the second largest wait (104–168 s at 256). Running each band's distance
>   transform in blocks on threads brought that to 69 s and 3 GiB in Python; a compiled feature transform
>   would be the next step there, and is a candidate third tenant.
>
> So, if `fluidform-core` is built, the order inside it is: **the simplifier first** (old step 6, no longer
> conditional), **the evaluator second** (old steps 4 and 5), then marching cubes and the 3MF formatter (old
> step 7). The package's shape, the packaging and the costs in section 5 are unchanged. Steps 2 and 3 (E2,
> E3) are unchanged and still come before the evaluator; the simplifier does not depend on them, since it
> reads the sampled grid and not the formulas. Do the evaluator (E4) only once CPU-only interactive use is a
> goal, or a measured workflow waits on sampling again.

| # | Step | Size | Needs |
|---|---|---|---|
| 1 | **Python fixes**, as PRs: from `spike/python-fixes` the feature-size check (plus `edt` as an optional dependency), the orientation search, the multigrid coarse solve, the GPU point evaluation and 3MF template formatting; new: the simplifier's early stop on lattices, `edt` for lattice metrics, parallel 3MF compression with FluidForm's own zip entry writer, and threaded chunks in the NumPy sampler (2.9) | 1–1.5 weeks | – |
| 2 | **Finish E2** (#343 merged; #344, then E2.3–E2.6) | about 5 days left (plan section E) | – |
| 3 | **E3:** `CustomSDF` from one traced function; convert the heat exchanger's formulas | 2–3 days | 2 |
| 4 | **E4a:** `ir/tape.py` (with a structure-keyed cache and parameters passed separately, 2.6, and a versioned tape header) and the Rust evaluator as the optional `fluidform-core` package; a small-input threshold; the NumPy path stays the default; the wheel matrix in a release workflow (allow `PyO3/maturin-action`, or keep running maturin directly); differential tests on all 7 platforms and Pythons 3.11–3.14 | 1.5–2 weeks | 2 |
| 5 | **E4b:** buffer opcodes for GridSDF, point sets and fields; differential fuzzing of Rust against NumPy on random trees; default to Rust where the wheel is installed | 1.5–2 weeks | 3, 4 |
| 6 | **Simplification in Rust**, only if the early stop (step 1) leaves large meshes slow | 1–2 weeks, conditional | 4 |
| 7 | **Fold in the prototyped kernels** if still worth it after step 1: marching cubes and weld, the 3MF formatter, the FEA operator | 1–2 weeks | 4 |

Steps 4–7 are S1: about 5–8 person-weeks of Rust. With tracing the sections through a table-read opcode (2–3 weeks, optional, removing their hand-written WGSL too) and contingency, 8–12. Each step keeps the library releasable, and each Rust step is optional until its benchmark and differential checks pass.

**Upstream, worth an issue:** wgpu-py parses its C header at run time (cffi in-line mode), costing about 0.3–0.4 s per process; a precompiled cffi module would remove it. And upgrade wgpu when it bundles wgpu-native 30 or later, which removes a 1 ms sleep from every small GPU call on Metal.

## Branches

All pushed to origin, none with a PR:
- `spike/rust-eval`: `fluidform/ir/tape.py`, the Rust evaluator, benchmarks, the fidget comparison
- `spike/rust-wheels`: the wheel and check workflow ([run 49039701912](https://github.com/ondatum-xyz/FluidForm/actions/runs/49039701912))
- `spike/rust-mesh`: the marching cubes port, the STL and 3MF writers, `bench/results.txt`
- `spike/rust-kernels`: the FEA operator, the simplifier comparison, `rust/bench/results/`
- `spike/python-fixes`: six commits of Python fixes (timing scripts not committed)
- `spike/rust-checks`: memory, interactive edits, the heat exchanger traced, the parameters-as-slots prototype
- `spike/native-wgpu`: wgpu-py against Rust wgpu, `spike/native_wgpu/results/`
- `spike/tape-alternatives`: numexpr and Numba, `rust/bench/alt_results.txt`
- `spike/threaded-numpy`: threaded NumPy (2.9)

## Sources

Checked in December 2026:
- PyO3 [building and distribution](https://docs.rs/crate/pyo3/0.29.2/source/guide/src/building-and-distribution.md) and [free-threading](https://docs.rs/crate/pyo3/0.29.2/source/guide/src/free-threading.md); [PEP 803](https://peps.python.org/pep-0803/) (abi3t); [maturin-action](https://github.com/pyo3/maturin-action)
- GitHub's [arm64 runners for public repos](https://github.blog/changelog/2025-08-07-arm64-hosted-runners-for-public-repositories-are-now-generally-available/) and [Intel macOS image retirement](https://github.blog/changelog/2025-09-19-github-actions-macos-13-runner-image-is-closing-down/)
- Precedents: [cryptography and OpenSSL](https://cryptography.io/en/latest/statements/state-of-openssl), [Alpine on cryptography's Rust requirement](https://gitlab.alpinelinux.org/alpine/aports/-/issues/13785), [pydantic v2 core](https://archive.fosdem.org/2023/schedule/event/rust_how_pydantic_v2_leverages_rusts_superpowers/), [Polars user-defined functions](https://docs.pola.rs/user-guide/expressions/user-defined-python-functions/)
- WebAssembly: [PEP 783 accepted](https://discuss.python.org/t/pep-783-emscripten-packaging-is-accepted/107393), [Rust in Pyodide](https://pyodide-build.readthedocs.io/en/latest/tutorials/rust.html), [wgpu-py backends](https://wgpu-py.readthedocs.io/en/latest/backends.html)
- [wgpu on PyPI](https://pypi.org/project/wgpu/) (seven platform wheels, checked for this study); [naga](https://docs.rs/crate/naga); [rust-gpu](https://rust-gpu.github.io/blog/transition-announcement); [CubeCL](https://github.com/tracel-ai/cubecl)
- [fidget](https://github.com/mkeeter/fidget) (MPL-2.0, single precision)
