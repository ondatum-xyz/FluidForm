"""
Tests/_slang_targets.py
=======================
Compile Slang source to a chosen target with the compiler that ships inside
slangpy, without a device: only Metal (a Mac) and the CPU come up as slangpy
devices here, but the compiler library itself emits every target. This drives
its (legacy, still exported) C API through ctypes.

    compile_target(source, "hlsl", "evalMain") -> text or bytes; raises
    TargetError with the compiler's diagnostics when it rejects the source.

What the result proves depends on the target: Slang's own back end produced
it (HLSL, GLSL, CUDA, C++, Metal and WGSL as text; SPIR-V as a binary its
bundled glslang assembled). No downstream compiler runs (no dxc, nvcc or
Metal toolchain), so the text is accepted by Slang, not built by the vendor.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path

# SlangCompileTarget values (slang.h), checked against the shape of the output
# by the suite that uses them.
TARGETS = {"glsl": 2, "hlsl": 5, "spirv": 6, "cpp": 13, "cuda": 17, "metal": 24, "wgsl": 28}
_SLANG_SOURCE_LANGUAGE_SLANG = 1
_SLANG_STAGE_COMPUTE = 6

_lib = None
_session = None


class TargetError(RuntimeError):
    pass


def _load():
    global _lib, _session
    if _lib is None:
        import slangpy
        found = sorted(Path(slangpy.__file__).parent.glob("libslang-compiler*.dylib")) \
            + sorted(Path(slangpy.__file__).parent.glob("libslang-compiler*.so*")) \
            + sorted(Path(slangpy.__file__).parent.glob("slang-compiler*.dll"))
        if not found:
            raise ImportError("no Slang compiler library next to slangpy")
        lib = ctypes.CDLL(str(found[0]))
        lib.spCreateSession.restype = ctypes.c_void_p
        lib.spCreateSession.argtypes = [ctypes.c_char_p]
        lib.spCreateCompileRequest.restype = ctypes.c_void_p
        lib.spCreateCompileRequest.argtypes = [ctypes.c_void_p]
        lib.spDestroyCompileRequest.argtypes = [ctypes.c_void_p]
        lib.spSetCodeGenTarget.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.spAddTranslationUnit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
        lib.spAddTranslationUnitSourceString.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        lib.spAddEntryPoint.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.spCompile.argtypes = [ctypes.c_void_p]
        lib.spGetDiagnosticOutput.restype = ctypes.c_char_p
        lib.spGetDiagnosticOutput.argtypes = [ctypes.c_void_p]
        lib.spGetEntryPointCode.restype = ctypes.c_void_p
        lib.spGetEntryPointCode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
        _session = lib.spCreateSession(None)
        _lib = lib
    return _lib


def available() -> bool:
    try:
        compile_target("[shader(\"compute\")][numthreads(1,1,1)] void k(uint3 t : SV_DispatchThreadID) {}", "hlsl", "k")
    except Exception:
        return False
    return True


def compile_target(source: str, target: str, entry: str):
    """The code for ``entry`` in ``source`` on ``target`` ('hlsl', 'glsl',
    'spirv' (bytes), 'cuda', 'cpp', 'metal' or 'wgsl')."""
    lib = _load()
    req = lib.spCreateCompileRequest(_session)
    try:
        lib.spSetCodeGenTarget(req, TARGETS[target])
        unit = lib.spAddTranslationUnit(req, _SLANG_SOURCE_LANGUAGE_SLANG, b"ir")
        lib.spAddTranslationUnitSourceString(req, unit, b"ir.slang", source.encode())
        ep = lib.spAddEntryPoint(req, unit, entry.encode(), _SLANG_STAGE_COMPUTE)
        if lib.spCompile(req) < 0:
            diag = (lib.spGetDiagnosticOutput(req) or b"").decode(errors="replace")
            raise TargetError(f"{target}: {diag.strip()[:1500]}")
        size = ctypes.c_size_t()
        ptr = lib.spGetEntryPointCode(req, ep, ctypes.byref(size))
        if not ptr:
            raise TargetError(f"{target}: no code for {entry}")
        raw = ctypes.string_at(ptr, size.value)
        return raw if target == "spirv" else raw.decode(errors="replace")
    finally:
        lib.spDestroyCompileRequest(req)
