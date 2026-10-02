"""Keep Taichi's GGUI from writing the frame rate into the window title.

GGUI rewrites its window's title about once a second as
"<name>  <fps> FPS" (via `glfwSetWindowTitle`), and
`ti.ui.Window` has no option to stop it. FluidForm's controls panel already
shows the frame rate, so the title should be just the scene's name.

On macOS, GLFW sets a title by sending `setTitle:` (and
`setMiniwindowTitle:`, for the Dock) to its `GLFWWindow`, an `NSWindow`
subclass that Taichi's native library registers when it loads. This module
overrides both on that class, through the Objective-C runtime (plain
`ctypes`, no PyObjC), to strip the frame-rate suffix before passing the
title on. Taichi's own title updates are rewritten at the source, so the
frame rate never shows, not even for a frame, and nothing runs per frame:
the override only runs when Taichi changes the title.

Elsewhere (Linux, Windows) GLFW sets the title natively, with nothing to
hook from Python, so the title keeps its frame rate there.
"""

import ctypes
import ctypes.util
import re
import sys

# GGUI's format (Taichi 1.7) is "<name>  147.959453 FPS". The bracketed
# "<name> (59.87 FPS)" form is matched too, should a release switch to it.
_FPS_SUFFIX = re.compile(r"\s+\(?\d+(?:\.\d+)? FPS\)?$")

# The override's state: the C callbacks (kept alive here, or ctypes would
# free them while the class still points at them) and whether it's in.
_callbacks = []
_installed = False


def strip_fps(title: str) -> str:
    """`title` without GGUI's trailing frame rate, if it has one."""
    return _FPS_SUFFIX.sub("", title)


def strip_fps_from_window_titles() -> bool:
    """Install the override (once). Returns whether it's in place: False
    off macOS, or if Taichi's GLFW window class can't be found (call this
    after importing taichi, before creating the window). Never raises: if
    anything about the runtime is unexpected, the title just keeps its
    frame rate."""
    global _installed
    if _installed:
        return True
    if sys.platform != "darwin":
        return False
    try:
        _installed = _install()
    except Exception:
        _installed = False
    return _installed


def _install() -> bool:
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    ctypes.CDLL(ctypes.util.find_library("Foundation"))  # registers NSString

    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    for name, res, args in (("objc_getClass", vp, [cp]),
                            ("sel_registerName", vp, [cp]),
                            ("class_getInstanceMethod", vp, [vp, vp]),
                            ("class_getMethodImplementation", vp, [vp, vp]),
                            ("method_getTypeEncoding", cp, [vp]),
                            ("class_replaceMethod", vp, [vp, vp, vp, cp])):
        getattr(objc, name).restype = res
        getattr(objc, name).argtypes = args

    window_cls = objc.objc_getClass(b"GLFWWindow")
    string_cls = objc.objc_getClass(b"NSString")
    if not window_cls or not string_cls:
        return False

    # objc_msgSend has no fixed signature (and on arm64 it mustn't be
    # called as variadic), so it's cast to each prototype it's used with.
    send = ctypes.cast(objc.objc_msgSend, vp).value
    msg_obj = ctypes.CFUNCTYPE(vp, vp, vp)(send)              # id  f(id, SEL)
    msg_utf8 = ctypes.CFUNCTYPE(cp, vp, vp)(send)             # char* f(id, SEL)
    msg_init = ctypes.CFUNCTYPE(vp, vp, vp, cp)(send)         # id  f(id, SEL, char*)
    sel = objc.sel_registerName
    sel_utf8, sel_alloc = sel(b"UTF8String"), sel(b"alloc")
    sel_init, sel_release = sel(b"initWithUTF8String:"), sel(b"release")

    setter = ctypes.CFUNCTYPE(None, vp, vp, vp)  # void f(id self, SEL _cmd, id title)
    for name in (b"setTitle:", b"setMiniwindowTitle:"):
        s = sel(name)
        method = objc.class_getInstanceMethod(window_cls, s)
        if not method:
            return False
        types = objc.method_getTypeEncoding(method)
        # What the class answers to now (NSWindow's, inherited): the
        # override hands every title on to it.
        original = setter(objc.class_getMethodImplementation(window_cls, s))

        def stripped(self_, cmd, title, original=original):
            new = None
            try:
                raw = msg_utf8(title, sel_utf8) if title else None
                if raw is not None:
                    text = raw.decode("utf-8", "replace")
                    if strip_fps(text) != text:
                        new = msg_init(msg_obj(string_cls, sel_alloc), sel_init,
                                       strip_fps(text).encode("utf-8"))
            except Exception:
                new = None
            # NSWindow copies the title, so the stripped one is released
            # straight after (made with alloc/init, not autoreleased: this
            # runs inside Taichi's frame, with no autorelease pool).
            original(self_, cmd, new or title)
            if new:
                msg_obj(new, sel_release)

        imp = setter(stripped)
        _callbacks.append(imp)
        objc.class_replaceMethod(window_cls, s, ctypes.cast(imp, vp), types)
    return True
