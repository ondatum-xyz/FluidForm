#!/usr/bin/env python3
"""
test_window_title.py — issue #102: no frame rate in the window title
====================================================================
A GLFW window title can carry a frame rate ("<name>  <fps> FPS", as Taichi's
GGUI wrote once a second); `fluidform.window_title` overrides `setTitle:` / `setMiniwindowTitle:`
on GLFW's `GLFWWindow` class (macOS) to strip it.

W1  `strip_fps` removes GGUI's suffix (and a bracketed variant), and leaves
    any other title alone
W2  (macOS) The override installs once GLFW is loaded, and installing again
    is a no-op
W3  (macOS) On a real `GLFWWindow` (created off-screen, never shown), a title
    or Dock title with a frame rate is stored without it; others unchanged

Run:
    python Tests/run_tests.py window_title
    python Tests/test_window_title.py
"""

import ctypes
import ctypes.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import glfw  # noqa: F401  (loads the native library that registers GLFWWindow)

from fluidform import window_title

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def test_w1_strip_fps():
    cases = {
        "Gyroid Heat Exchanger  147.959453 FPS": "Gyroid Heat Exchanger",
        "Gyroid Heat Exchanger  60 FPS": "Gyroid Heat Exchanger",
        "Gyroid Heat Exchanger (59.87 FPS)": "Gyroid Heat Exchanger",
        "Gyroid Heat Exchanger": "Gyroid Heat Exchanger",
        "FPS counter demo": "FPS counter demo",
        "Scene 2": "Scene 2",
        "": "",
    }
    for raw, want in cases.items():
        got = window_title.strip_fps(raw)
        _assert(got == want, f"strip_fps({raw!r})", f"got {got!r}, want {want!r}")


def test_w2_installs():
    ok = window_title.strip_fps_from_window_titles()
    _assert(ok, "override installs on GLFWWindow")
    n = len(window_title._callbacks)
    _assert(window_title.strip_fps_from_window_titles() and len(window_title._callbacks) == n,
            "installing twice is a no-op")


class _Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                ("w", ctypes.c_double), ("h", ctypes.c_double)]


def test_w3_glfw_window_title():
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ctypes.CDLL(ctypes.util.find_library("AppKit"))
    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    objc.objc_getClass.restype, objc.objc_getClass.argtypes = vp, [cp]
    objc.sel_registerName.restype, objc.sel_registerName.argtypes = vp, [cp]
    sel = objc.sel_registerName
    send = ctypes.cast(objc.objc_msgSend, vp).value
    msg = ctypes.CFUNCTYPE(vp, vp, vp)(send)
    msg_str = ctypes.CFUNCTYPE(vp, vp, vp, cp)(send)
    msg_set = ctypes.CFUNCTYPE(None, vp, vp, vp)(send)
    msg_utf8 = ctypes.CFUNCTYPE(cp, vp, vp)(send)
    msg_init = ctypes.CFUNCTYPE(vp, vp, vp, _Rect, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_bool)(send)

    msg(objc.objc_getClass(b"NSApplication"), sel(b"sharedApplication"))
    win = msg(objc.objc_getClass(b"GLFWWindow"), sel(b"alloc"))
    # Titled window, buffered backing, deferred: never ordered on screen.
    win = msg_init(win, sel(b"initWithContentRect:styleMask:backing:defer:"),
                   _Rect(0, 0, 64, 64), 1, 2, True)
    _assert(bool(win), "off-screen GLFWWindow created")
    if not win:
        return
    ns_string = objc.objc_getClass(b"NSString")

    def roundtrip(setter, getter, text):
        s = msg_str(ns_string, sel(b"stringWithUTF8String:"), text.encode())
        msg_set(win, sel(setter), s)
        return msg_utf8(msg(win, sel(getter)), sel(b"UTF8String")).decode()

    for setter, getter in ((b"setTitle:", b"title"), (b"setMiniwindowTitle:", b"miniwindowTitle")):
        tag = setter.decode()
        got = roundtrip(setter, getter, "Gyroid Heat Exchanger  147.959453 FPS")
        _assert(got == "Gyroid Heat Exchanger", f"{tag} strips GGUI's frame rate", f"stored {got!r}")
        got = roundtrip(setter, getter, "FPS counter demo")
        _assert(got == "FPS counter demo", f"{tag} leaves other titles alone", f"stored {got!r}")
    msg(win, sel(b"close"))


if __name__ == "__main__":
    print("=" * 60)
    print("Window title tests (issue #102)")
    print("=" * 60)
    test_w1_strip_fps()
    if sys.platform == "darwin":
        test_w2_installs()
        test_w3_glfw_window_title()
    else:
        print("  [SKIP] W2/W3: the override is macOS-only")
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All window title tests passed.")
    sys.exit(0)
