"""The extension hook: how domain libraries and third-party code plug into core.

Core never imports a domain library (``fluidform.medical``, ``fluidform.physics``,
...; see ``fluidform._libraries``). Where core has a place a library fills (a
section of the controls panel, an object type in scene files), it asks this
registry, and the registry imports the libraries that fill that kind of place
the first time one is asked for. ``import fluidform`` alone loads none of them.

A library registers its extensions from one function, listed in
``fluidform._libraries.EXTENSIONS``::

    # fluidform/physics/panel.py
    def register():
        from fluidform import extensions
        extensions.register_panel_section("build", "structure", draw_structure)

Third-party packages do the same through the ``fluidform.extensions`` entry-point
group, which is read the first time anything is looked up::

    # pyproject.toml
    [project.entry-points."fluidform.extensions"]
    mylib = "mylib.fluidform_hooks:register"

What can be registered:

* **Panel sections** (`register_panel_section`): a collapsible section drawn in
  one of the controls panel's tabs, ``draw(gui, renderer, state)``. The Build
  tab draws them after Minimum Feature; a tab of a library's own, named in
  ``scene.extra_tabs``, consists of them.
* **Scene-file object types** (`register_object_type`): a geometry class that
  ``save_scene`` writes and ``load_scene`` rebuilds, by its class name, the
  attributes saved and a factory that makes the object from them.

A register function that fails is reported with a warning and skipped: a broken
extension never breaks core.
"""

from __future__ import annotations

import importlib
import logging
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

from . import _libraries

log = logging.getLogger("fluidform")

#: The entry-point group third-party extensions register under.
ENTRY_POINT_GROUP = "fluidform.extensions"


@dataclass(frozen=True)
class PanelSection:
    """A section of the controls panel drawn by an extension."""
    tab: str                                    # the tab's key, lower case: "build"
    key: str                                    # unique within the tab: "structure"
    draw: Callable[[Any, Any, dict], None]      # draw(gui, renderer, state)


@dataclass(frozen=True)
class ObjectType:
    """A geometry class scene files can hold."""
    name: str                                   # the class name, as saved in the file
    attrs: tuple                                # the attributes saved
    factory: Callable[[Dict[str, Any]], Any]    # factory(attrs) -> the object


_sections: Dict[str, Dict[str, PanelSection]] = {}
_object_types: Dict[str, ObjectType] = {}
_loaded: set = set()                            # libraries whose register() has run
_entry_points_loaded = False


# --- Registering (called by a library's register function) ------------------

def register_panel_section(tab: str, key: str, draw: Callable) -> PanelSection:
    """Draw ``draw(gui, renderer, state)`` as a section of the panel's ``tab``
    (``"build"``). Registering the same ``key`` again replaces it."""
    section = PanelSection(tab.lower(), key, draw)
    _sections.setdefault(section.tab, {})[key] = section
    return section


def register_object_type(name: str, attrs: Sequence[str], factory: Callable) -> ObjectType:
    """Let scene files hold objects of the class called ``name``: ``save_scene``
    writes its ``attrs`` (vectors as lists), ``load_scene`` calls
    ``factory(attrs_dict)`` to rebuild it, then applies its operators, material
    and finish as for a built-in primitive."""
    t = ObjectType(name, tuple(attrs), factory)
    _object_types[name] = t
    return t


# --- Looking up (called by core) ---------------------------------------------

def panel_sections(tab: str) -> list:
    """The extension sections of the panel's ``tab``, in the order registered.
    Loads the libraries that draw panel sections, the first time."""
    _discover("panel")
    return list(_sections.get(tab.lower(), {}).values())


def panel_section(tab: str, key: str) -> Optional[PanelSection]:
    """One extension section of ``tab`` by its key, or None."""
    _discover("panel")
    return _sections.get(tab.lower(), {}).get(key)


def object_type(name: str) -> Optional[ObjectType]:
    """The scene-file object type for the class called ``name``, or None.
    Loads the libraries that register object types, the first time."""
    if name not in _object_types:
        _discover("scene")
    return _object_types.get(name)


# --- Discovery ---------------------------------------------------------------

def _discover(kind: str) -> None:
    for library, (target, kinds) in _libraries.EXTENSIONS.items():
        if kind in kinds and library not in _loaded:
            _loaded.add(library)
            _run(f"fluidform.{library}", target)
    _load_entry_points()


def _load_entry_points() -> None:
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except Exception as e:                          # noqa: BLE001
        log.debug(f"[FluidForm] couldn't read the {ENTRY_POINT_GROUP} entry points: {e}")
        return
    for ep in eps:
        _run(ep.name, ep.value)


def _run(name: str, target: str) -> None:
    """Import ``module:function`` and call the function."""
    try:
        module_name, _, attr = target.partition(":")
        fn = importlib.import_module(module_name)
        for part in filter(None, attr.split(".")):
            fn = getattr(fn, part)
        fn()
    except Exception as e:                          # noqa: BLE001
        warnings.warn(f"[FluidForm] extension {name!r} ({target}) failed to load: "
                      f"{type(e).__name__}: {e}", RuntimeWarning, stacklevel=3)
