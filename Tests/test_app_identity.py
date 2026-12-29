"""FluidForm's name and icon (fluidform/app_identity.py), with stand-ins for the OS and the
window: headless scenes don't load it, no failure stops a window opening, and nothing is
changed inside another application. What the Dock and taskbar show is checked by eye.
"""
import os
import sys
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tests"))

from PIL import Image  # noqa: E402

import fluidform as ff  # noqa: E402
from _checks import check, finish  # noqa: E402

MODULE = "fluidform.app_identity"


def boom(*_a, **_k):
    raise RuntimeError("no such call")


def fake_glfw(platform="x11", **extra):
    calls = []
    g = types.SimpleNamespace(
        calls=calls, PLATFORM_WAYLAND="wayland", X11_CLASS_NAME="class", X11_INSTANCE_NAME="instance",
        WAYLAND_APP_ID="app_id", init=lambda: True, get_version=lambda: (3, 4, 0),
        get_platform=lambda: platform,
        window_hint_string=lambda h, v: calls.append((h, v)),
        set_window_icon=lambda w, n, ims: calls.append(("icon", n, [im.size for im in ims])))
    g.__dict__.update(extra)
    return g


def on(platform, glfw, ours=None):
    """Patches for a platform with a stand-in glfw, in a plain Python process."""
    from fluidform import app_identity as ai
    stack = [mock.patch.object(sys, "platform", platform), mock.patch.dict(sys.modules, {"glfw": glfw}),
             mock.patch.object(ai, "_ours", ours), mock.patch.object(ai, "embedded", lambda: False)]
    return stack


class patched:
    def __init__(self, *patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *_):
        for p in reversed(self.patches):
            p.stop()


def test_headless():
    print("Headless")
    ff.Scene(headless=True, objects=[ff.Sphere(center=(0, 0, 0), radius=1.0)])
    check("a headless scene doesn't load it", MODULE not in sys.modules)


def test_package_data():
    print("Icons")
    from fluidform import app_identity as ai
    for name in [f"fluidform{m}-{t}.png" for m in ("", "-macos") for t in ("dark", "light")]:
        with Image.open(os.path.join(ai.ICON_DIR, name)) as im:
            check(name, im.size == (512, 512) and im.mode == "RGBA", f"{im.size} {im.mode}")
    check("in the wheel", "assets/Icon/*.png" in (ROOT / "setup.cfg").read_text())
    check("window icon sizes", [im.size[0] for im in ai._icons()] == list(ai.ICON_SIZES))


def test_embedded():
    print("Inside another application")
    from fluidform import app_identity as ai
    python = mock.patch.object(ai, "_executable", lambda: "/usr/bin/python3.12")
    linux = mock.patch.object(sys, "platform", "linux")
    with patched(python, linux):
        check("a script is not", not ai.embedded())
        with mock.patch.object(sys, "frozen", True, create=True):
            check("a frozen build is", ai.embedded())
        qt = types.SimpleNamespace(QCoreApplication=types.SimpleNamespace(instance=object))
        with mock.patch.dict(sys.modules, {"PySide6.QtCore": qt}):
            check("a running Qt application is", ai.embedded())
        qt.QCoreApplication.instance = lambda: None
        with mock.patch.dict(sys.modules, {"PySide6.QtCore": qt}):
            check("Qt imported but not started is not", not ai.embedded())
        with mock.patch.object(ai, "_executable", lambda: "C:\\Blender\\blender.exe"):
            check("a host program is", ai.embedded())
    g = fake_glfw()
    with patched(*on("linux", g), mock.patch.object(ai, "embedded", lambda: True)):
        ai.before_window()
        ai.after_window(object())
        check("nothing is set there", g.calls == [], g.calls)


def test_platforms():
    print("Linux and Windows calls")
    from fluidform import app_identity as ai
    names = ("class", "instance", "app_id")
    g = fake_glfw()
    with patched(*on("linux", g)):
        ai.before_window()
        check("X11 class and Wayland app id", g.calls == [(n, ai.WM_CLASS) for n in names], g.calls)
        g.calls.clear()
        ai.after_window(object())
        check("hints cleared, then the icon", g.calls[:3] == [(n, "") for n in names]
              and g.calls[3][:2] == ("icon", len(ai.ICON_SIZES)), g.calls)
    g = fake_glfw("wayland")
    with patched(*on("linux", g, ours=True)):
        ai.after_window(object())
        check("no window icon on Wayland", all(c[0] != "icon" for c in g.calls))
    g, ids = fake_glfw(), []
    with patched(*on("win32", g), mock.patch.object(ai, "_windows_app_id", lambda: ids.append(1))):
        ai.before_window()
        ai.before_window()
        ai.after_window(object())
        check("Windows: the app id once, and the icon", ids == [1] and g.calls[0][0] == "icon", g.calls)


def test_macos():
    print("macOS calls")
    from fluidform import app_identity as ai
    items = [mock.MagicMock(title=t) for t in ("About Python", "", "Quit Python")]
    classes = {n: mock.MagicMock() for n in ("NSApplication", "NSImage", "NSProcessInfo")}
    classes["NSProcessInfo"].processInfo.processName = "Python"
    app = classes["NSApplication"].sharedApplication
    app.mainMenu.numberOfItems = 1
    menu = app.mainMenu.itemAtIndex_.return_value.submenu
    menu.numberOfItems, menu.itemAtIndex_ = len(items), lambda i: items[i]
    app.effectiveAppearance.name = "NSAppearanceNameAqua"
    lib = mock.MagicMock()
    lib._LSSetApplicationInformationItem.return_value = 0
    objc = types.SimpleNamespace(ObjCClass=classes.__getitem__)
    dark = []
    with patched(mock.patch.object(sys, "platform", "darwin"), mock.patch.object(ai, "_shown", None),
                 mock.patch.object(ai, "_ours", True),
                 mock.patch.dict(sys.modules, {"rubicon": mock.MagicMock(), "rubicon.objc": objc,
                                               "glfw": fake_glfw()}),
                 mock.patch.object(ai.ctypes, "CDLL", lambda _p: lib),
                 mock.patch.object(ai.ctypes, "c_void_p", mock.MagicMock())):
        ai._macos()                 # not through before_window, which would hide an error
        load = classes["NSImage"].alloc().initWithContentsOfFile_
        path = load.call_args[0][0]
        ai.follow_theme()
        n = app.setApplicationIconImage_.call_count
        app.effectiveAppearance.name = "NSAppearanceNameDarkAqua"
        dark += [ai.follow_theme(), load.call_args[0][0], app.setApplicationIconImage_.call_count - n]
        ai.follow_theme()
        dark.append(app.setApplicationIconImage_.call_count - n)
        with mock.patch.object(ai, "_macos_icon", boom):
            app.effectiveAppearance.name = "NSAppearanceNameAqua"
            dark.append(ai.follow_theme())
    check("the Dock icon, light in light mode", app.setApplicationIconImage_.called
          and path.endswith("fluidform-macos-light.png"), path)
    check("switching to dark changes it, once", dark[0] == "dark" and dark[1].endswith("fluidform-macos-dark.png")
          and dark[2:4] == [1, 1], dark)
    check("a failing icon still gives the theme", dark[4] == "light", dark)
    reg = mock.MagicMock()
    with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(sys.modules, {"winreg": reg}):
        got = []
        for reg.QueryValueEx.return_value in ((1, 4), (0, 4)):
            got.append(ai._theme())
        reg.OpenKey.side_effect = OSError("no key")
        check("Windows: the taskbar's theme, dark without one", got + [ai._theme()] == ["light", "dark", "dark"], got)
    check("the menu's items", [i.setTitle_.call_args and i.setTitle_.call_args[0][0] for i in items]
          == ["About FluidForm", None, "Quit FluidForm"])
    check("the LaunchServices name", lib._LSSetApplicationInformationItem.called)


def test_failures():
    print("Failures")
    from fluidform import app_identity as ai
    from fluidform import viewer
    from fluidform.ir import wgsl_run
    for name in ("embedded", "_macos"):
        with patched(*on("darwin", fake_glfw()), mock.patch.object(ai, name, boom)):
            ai.before_window()
    with patched(*on("linux", fake_glfw(window_hint_string=boom))):
        ai.before_window()
    with patched(*on("linux", fake_glfw(set_window_icon=boom), ours=True)):
        ai.after_window(object())
    with patched(*on("linux", fake_glfw(), ours=True), mock.patch.object(ai, "ICON_DIR", "/nowhere")):
        ai.after_window(object())
    check("none reach the caller", True)

    canvas = mock.MagicMock()
    canvas.get_context.return_value.get_preferred_format.return_value = "bgra8unorm-srgb"
    rc = types.SimpleNamespace(RenderCanvas=lambda **_k: canvas)
    with patched(mock.patch.dict(sys.modules, {"rendercanvas": mock.MagicMock(), "rendercanvas.glfw": rc}),
                 mock.patch.object(wgsl_run, "_get_device", mock.MagicMock()),
                 mock.patch.object(ai, "_ours", None), mock.patch.object(ai, "embedded", boom)):
        w = viewer.Window("t", (64, 48))
    check("the window still opens", w.canvas is canvas and w.format == "bgra8unorm")


if __name__ == "__main__":
    test_headless()          # first: the others import the module
    test_package_data()
    test_embedded()
    test_platforms()
    test_macos()
    test_failures()
    sys.exit(finish())
