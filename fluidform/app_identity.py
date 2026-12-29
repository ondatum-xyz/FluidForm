"""FluidForm's name and icon on the window, the Dock and the taskbar.

A script's window belongs to the Python interpreter, so the OS shows Python's name and
icon. :func:`before_window` and :func:`after_window`, called around the window's creation
(``viewer.Window``), replace what can be replaced while running:

- macOS: the Dock icon, the name in the menu bar, the Dock and the app switcher
  (LaunchServices), and the app menu's items. The bundle is still Python's: its identifier,
  the process name and the Dock's recent applications need a real ``.app`` to change.
- Windows: the window icon, and an AppUserModelID so the taskbar doesn't group the window
  under Python.
- Linux: the window icon (X11), the X11 window class and the Wayland app id. Wayland and
  some docks take the icon from a ``fluidform.desktop`` file, which a pip install can't add.

The icon has a light and a dark version: macOS and Windows get the one that matches the
system's setting, also when it changes while a window is open; Linux gets the dark one.

Nothing changes when FluidForm runs inside an application with an identity of its own
(:func:`embedded`), and no failure here reaches the caller: the window opens regardless.
Headless scenes never import this module.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys

log = logging.getLogger(__name__)

NAME = "FluidForm"
APP_ID = "xyz.fluidform.FluidForm"      # Windows AppUserModelID
WM_CLASS = "fluidform"                  # X11 class and Wayland app id
ICON_DIR = os.path.join(os.path.dirname(__file__), "assets", "Icon")
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)

_ours = None        # whether this process shows FluidForm's identity; decided at the first window
_shown = None                                       # the theme follow_theme() last saw


def before_window():
    """Name the application. Call before the window is made. Never raises."""
    global _ours
    try:
        if _ours is None:
            _ours = not embedded()
            if _ours:
                if sys.platform == "darwin":
                    _macos()
                elif sys.platform == "win32":
                    _windows_app_id()
        if _ours and sys.platform.startswith("linux"):
            _linux_class(WM_CLASS)
    except Exception as e:                           # noqa: BLE001
        log.debug("[FluidForm] could not set the application's name or icon: %s", e)


def after_window(window):
    """Give a glfw ``window`` its icon (Windows and X11). Never raises."""
    try:
        if not _ours or sys.platform == "darwin":
            return
        import glfw
        if sys.platform.startswith("linux"):
            _linux_class("")                         # the hint is the process's: leave none behind
            if hasattr(glfw, "get_platform") and glfw.get_platform() == glfw.PLATFORM_WAYLAND:
                return                               # Wayland has no window icons
        icons = _icons()
        glfw.set_window_icon(window, len(icons), icons)
    except Exception as e:                           # noqa: BLE001
        log.debug("[FluidForm] could not set the window's icon: %s", e)


# ---- is this process an application of its own? ------------------------------------------
def embedded() -> bool:
    """True if the process is an application rather than a Python script: a frozen build, a
    host that embeds Python, or a script that has already started a GUI."""
    if getattr(sys, "frozen", False) or not _is_python(_executable()):
        return True
    if _gui_started():
        return True
    return sys.platform == "darwin" and _macos_embedded()


def _executable() -> str:
    """The program that is running; ``sys.executable`` can name another in an embedded Python."""
    if sys.platform.startswith("linux"):
        return os.readlink("/proc/self/exe")
    if sys.platform == "win32":
        buf = ctypes.create_unicode_buffer(32768)
        ctypes.windll.kernel32.GetModuleFileNameW(None, buf, len(buf))
        return buf.value
    return sys.executable or ""                      # macOS goes by the bundle as well


def _is_python(path) -> bool:
    return os.path.basename(path.replace("\\", "/")).lower().startswith(("python", "pypy"))


def _gui_started() -> bool:
    """Whether Qt, Tk or wx already runs an application in this process."""
    for qt in ("PySide6", "PyQt6", "PySide2", "PyQt5"):
        core = sys.modules.get(qt + ".QtCore")
        if core is not None and core.QCoreApplication.instance() is not None:
            return True
    tk, wx = sys.modules.get("tkinter"), sys.modules.get("wx")
    return (getattr(tk, "_default_root", None) is not None
            or (wx is not None and wx.GetApp() is not None))


def follow_theme(window=None) -> str:
    """The system's theme now, "light" or "dark", after changing the icon to match if it
    differs from the last call. Never raises."""
    global _shown
    theme = _theme()
    if theme != _shown:
        first, _shown = _shown is None, theme
        try:
            if _ours and not first:
                if sys.platform == "darwin":
                    _macos_icon()
                elif sys.platform == "win32" and window is not None:
                    after_window(window)
        except Exception as e:                       # noqa: BLE001
            log.debug("[FluidForm] could not change the icon: %s", e)
    return theme


def _theme() -> str:
    """"light" or "dark", from the system's setting; "dark" where it can't be read."""
    try:
        if sys.platform == "darwin":
            from rubicon.objc import ObjCClass
            app = ObjCClass("NSApplication").sharedApplication
            return "dark" if "Dark" in str(app.effectiveAppearance.name) else "light"
        if sys.platform == "win32":
            import winreg
            path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:     # the taskbar's theme
                return "light" if winreg.QueryValueEx(key, "SystemUsesLightTheme")[0] else "dark"
    except Exception as e:                           # noqa: BLE001
        log.debug("[FluidForm] could not read the system's theme: %s", e)
    return "dark"


# ---- macOS -------------------------------------------------------------------------------
def _macos_embedded() -> bool:
    from rubicon.objc import ObjCClass               # wgpu depends on it on macOS
    appkit = ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    if ctypes.c_void_p.in_dll(appkit, "NSApp").value:
        return True                                  # someone made the application object already
    ident = ObjCClass("NSBundle").mainBundle.bundleIdentifier
    # python.org and Homebrew, then Xcode's; an interpreter outside a bundle has none
    return ident is not None and not str(ident).startswith(("org.python.", "com.apple.python"))


def _macos():
    from rubicon.objc import ObjCClass
    import glfw
    glfw.init()                                      # makes NSApp and its menu bar
    app = ObjCClass("NSApplication").sharedApplication
    _macos_icon()
    # glfw named the menu's items ("Quit Python") from the bundle. Rename them, rather than edit
    # the bundle's dictionary before glfw reads it: an immutable one aborts the process.
    old = str(ObjCClass("NSProcessInfo").processInfo.processName)
    bar = app.mainMenu
    menu = bar.itemAtIndex_(0).submenu if bar is not None and bar.numberOfItems else None
    for i in range(menu.numberOfItems if menu is not None else 0):
        item = menu.itemAtIndex_(i)
        if old and old in str(item.title):
            item.setTitle_(str(item.title).replace(old, NAME))
    _macos_display_name()


def _macos_icon():
    from rubicon.objc import ObjCClass
    path = os.path.join(ICON_DIR, f"fluidform-macos-{_theme()}.png")
    image = ObjCClass("NSImage").alloc().initWithContentsOfFile_(path)
    if image is not None:
        ObjCClass("NSApplication").sharedApplication.setApplicationIconImage_(image)


def _macos_display_name():
    """The bold name in the menu bar, and the one other programs see. LaunchServices took it
    from Python's bundle; only its private call (Chromium uses the same) can change it."""
    ls = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    ls._LSGetCurrentApplicationASN.restype = ctypes.c_void_p
    ls._LSGetCurrentApplicationASN.argtypes = []
    ls._LSSetApplicationInformationItem.restype = ctypes.c_int32
    ls._LSSetApplicationInformationItem.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                                    ctypes.c_void_p, ctypes.c_void_p]
    key = ctypes.c_void_p.in_dll(ls, "_kLSDisplayNameKey")
    asn = ls._LSGetCurrentApplicationASN()
    if not asn:
        return
    name = cf.CFStringCreateWithCString(None, NAME.encode(), 0x08000100)       # UTF-8
    err = ls._LSSetApplicationInformationItem(-2, asn, key, name, None)        # -2: this session
    cf.CFRelease(name)
    if err:
        log.debug("[FluidForm] LaunchServices kept Python's name (error %d)", err)


# ---- Windows and Linux -------------------------------------------------------------------
def _icons():
    from PIL import Image
    with Image.open(os.path.join(ICON_DIR, f"fluidform-{_theme()}.png")) as im:
        im = im.convert("RGBA")
        return [im.resize((s, s), Image.LANCZOS) for s in ICON_SIZES]


def _windows_app_id():
    shell32 = ctypes.windll.shell32
    current = ctypes.c_wchar_p()
    if shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(current)) == 0 and current.value:
        ctypes.windll.ole32.CoTaskMemFree(current)
        return                                       # the script has set its own
    shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(APP_ID))


def _linux_class(name):
    import glfw
    glfw.init()                                      # hints set before it are lost
    hints = ["X11_CLASS_NAME", "X11_INSTANCE_NAME"]
    if glfw.get_version() >= (3, 4, 0):
        hints.append("WAYLAND_APP_ID")
    for hint in hints:
        glfw.window_hint_string(getattr(glfw, hint), name)
