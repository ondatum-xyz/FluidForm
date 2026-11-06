"""
Tests/test_sdf_ir_slang_targets.py
==================================
SDF IR: the emitted Slang compiles for every target the Slang compiler has,
not only the one this machine runs.

Only Metal (and a CPU device) come up through slangpy here, so the other
targets are checked with the compiler library alone (`_slang_targets`, ctypes
on the bundled library). That shows Slang's front and back ends accept the
code and emit HLSL, GLSL, SPIR-V, CUDA, C++, Metal and WGSL for it. It does
not show the vendor compilers (dxc, nvcc, a GPU driver) build it, or that it
computes the right values there; Metal is the only target run
(test_sdf_ir_slang, test_sdf_ir_slang_scene).

  T1  every kind of tree test_sdf_ir_slang evaluates, as a single-tree kernel,
      on each target
  T2  the scene kernels (field, trace with each option, tile builder, shading
      with shadows and glass), on each target
  T3  what each target's code looks like: the entry point and the buffers

Needs `slangpy` (for the compiler library); skips without it.

Run standalone:
    python Tests/test_sdf_ir_slang_targets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

import _slang_targets as T
from fluidform import ir
from fluidform.ir import slang_emit, slang_run, wgsl_emit, wgsl_scene

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def tree_source(tree):
    grids, _ = wgsl_emit.pack_grids([tree], len(ir.param_values(tree)))
    return slang_run._MAIN.format(sdf=slang_emit.emit_sdf(tree, grids), wg=64)


def attempt(source, entry):
    """target -> None when it compiles, else the diagnostic."""
    out = {}
    for t in T.TARGETS:
        try:
            T.compile_target(source, t, entry)
            out[t] = None
        except T.TargetError as e:
            out[t] = str(e)
    return out


def test_trees():
    print("T1 every tree, every target")
    import test_sdf_ir_slang as S
    trees = {k: v for k, v in S.trees().items()}
    from fluidform.fluid_system import FluidSystem
    fl = FluidSystem(max_particles=50, domain_size=(8, 8, 8), radius=0.3)
    fl.num_particles[None] = 3
    trees["fluid: FluidSet"] = (fl.to_ir(), None, None)
    failed = {t: [] for t in T.TARGETS}
    first = {}
    for name, (tree, _, _) in trees.items():
        for t, err in attempt(tree_source(tree), "evalMain").items():
            if err:
                failed[t].append(name)
                first.setdefault(t, err)
    for t in T.TARGETS:
        check(f"{t}: all {len(trees)} trees compile", not failed[t],
              f"{len(failed[t])} fail, e.g. {failed[t][:3]}: {first.get(t, '')[:300]}" if failed[t] else "")


SCENE_KERNELS = (
    ("eval", {}),
    ("trace", {"leaf_lists": False}),
    ("trace", {"lists": True}),
    ("trace", {"lists": True, "relaxed": True}),
    ("tiles", {}),
    ("shade", {}),
    ("shade", {"shadows": True}),
    ("shade", {"glass": True, "shadows": True}),
    ("shade", {"glass": True, "glass_lists": False}),
)


def test_scene():
    print("T2 scene kernels, every target")
    import test_sdf_ir_wgsl_scene as W
    objs = [W.ribbon(0.8 + 0.5 * k) for k in range(4)] + [ir.Sphere(0.5).at((2.0, 0.0, 0.0))]
    layout = wgsl_scene.SceneLayout(objs)
    failed = {t: [] for t in T.TARGETS}
    first = {}
    for kind, flags in SCENE_KERNELS:
        flags = {k: v for k, v in flags.items() if k != "leaf_lists"}
        src = slang_emit.emit_scene(layout, kind, **flags)
        for t, err in attempt(src, slang_emit.ENTRY[kind]).items():
            if err:
                failed[t].append(f"{kind}{sorted(flags)}")
                first.setdefault(t, err)
    for t in T.TARGETS:
        check(f"{t}: all {len(SCENE_KERNELS)} scene kernels compile", not failed[t],
              f"{failed[t][:3]}: {first.get(t, '')[:300]}" if failed[t] else "")


def test_shapes():
    print("T3 the target code")
    src = tree_source(ir.Torus(1.0, 0.3))
    code = {t: T.compile_target(src, t, "evalMain") for t in T.TARGETS}
    want = {"hlsl": "RWStructuredBuffer", "glsl": "#version", "cuda": "__global__", "cpp": "evalMain",
            "metal": "evalMain", "wgsl": "@compute"}
    for t, word in want.items():
        check(f"{t} output looks like {t}", word in code[t], f"has {word!r}")
    check("the code has the tree in it, not a stub (HLSL and Metal over 1 KB)",
          len(code["hlsl"]) > 1000 and len(code["metal"]) > 1000)
    try:
        T.compile_target("[shader(\"compute\")][numthreads(1,1,1)] void evalMain(uint3 t : SV_DispatchThreadID) { nope(); }",
                         "hlsl", "evalMain")
        rejected = False
    except T.TargetError:
        rejected = True
    check("a source with an error is rejected (the check can fail)", rejected)
    spv = code["spirv"]
    check("spirv output is a SPIR-V module (magic number)", spv[:4] == bytes([0x03, 0x02, 0x23, 0x07]) and len(spv) % 4 == 0)


if __name__ == "__main__":
    if not T.available():
        print("  [SKIP] needs slangpy and its bundled compiler library")
        sys.exit(0)
    test_shapes()
    test_trees()
    test_scene()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
