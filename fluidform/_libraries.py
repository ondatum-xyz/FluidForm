"""The domain libraries inside the ``fluidform`` package, listed in one place.

The top-level package is the geometry core (geometry, sampling, meshing,
export, the renderer). A domain library is a subpackage beside it:

    fluidform.medical    CT and MRI scans as shapes
    fluidform.physics    finite elements and topology optimisation (experimental)
    fluidform.flow       CFD export and checks (planned)

**The rule:** core never imports a library; a library may import core. Core
reaches a library only through ``fluidform.extensions``, which imports it
when it's first needed, and through the lazy names in ``fluidform/__init__.py``
(``from fluidform import ScanObject``). ``Tests/test_library_boundary.py``
enforces this, reading both lists below.

This module must stay free of imports: the boundary test and
``fluidform.extensions`` read it.
"""

#: The library subpackages, by name under ``fluidform``. A library listed here
#: needn't exist yet (``flow``).
LIBRARIES = ("medical", "physics", "flow")

#: Libraries that plug into core through ``fluidform.extensions``: library ->
#: ``(target, kinds)``. ``target`` is ``"module:function"``, the function that
#: registers the library's extensions (the same form as an entry point in the
#: ``fluidform.extensions`` group); ``kinds`` says what it registers
#: (``"panel"``, ``"scene"``), so the registry imports the library only when
#: something of that kind is asked for.
EXTENSIONS = {
    "physics": ("fluidform.physics.panel:register", frozenset({"panel"})),
}
