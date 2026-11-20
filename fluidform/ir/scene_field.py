"""A Scene's point-cloud field (``Scene(field=...)``) in the IR.

A field-driven lattice lowers to :class:`~.nodes.FieldThickness` or
:class:`~.nodes.FieldBlend` with no field (``from_objects``): the lattice as it
is. :func:`with_field` gives those nodes the scene's field while its Geometry
Influence is on, as the Taichi renderer's ``evaluate_primitive`` samples
``field_obj`` times ``field_influence_strength``. The field's samples are a
:class:`~.grids.Volume` kept on the field object, so one field is one structure;
``PointCloudField.update_field`` bumps ``version`` when it rewrites them.
"""
from __future__ import annotations

import dataclasses

from . import nodes as n


def volume(scene):
    """The scene's field as a ``grids.Volume`` (made once per field), or None."""
    f = getattr(scene, "field_obj", None) if getattr(scene, "has_field", False) else None
    if f is None:
        return None
    v = f.__dict__.get("_ir_volume")
    if v is None or v.field is not f.field:
        from .grids import Volume
        v = f._ir_volume = Volume(field=f.field)
    return v


def box(scene):
    f = scene.field_obj
    return tuple(float(x) for x in f.bounds_min), tuple(float(x) for x in f.bounds_max)


def state(scene):
    """(enabled, strength): the Field tab's Geometry Influence (two Taichi reads)."""
    if not getattr(scene, "has_field", False):
        return False, 0.0
    return bool(scene.enable_field_influence[None]), float(scene.field_influence_strength[None])


def with_field(tree, scene, influence=None):
    """``tree`` with its field nodes given the scene's field, when it has one and
    ``influence`` (``(enabled, strength)``, default :func:`state`) is on."""
    if not any(isinstance(x, (n.FieldThickness, n.FieldBlend)) for x in n.walk(tree)):
        return tree
    on, strength = state(scene) if influence is None else influence
    vol = volume(scene) if on else None
    lo, hi = box(scene) if vol is not None else ((0.0,) * 3, (1.0,) * 3)
    return _give(tree, vol, lo, hi, strength if vol is not None else 1.0)


def _give(node, vol, lo, hi, strength):
    kids = {c: n.map_child(getattr(node, c), lambda x: _give(x, vol, lo, hi, strength)) for c in node.CHILDREN}
    if isinstance(node, (n.FieldThickness, n.FieldBlend)):
        return dataclasses.replace(node, **kids, field=vol, lo=lo, hi=hi, strength=strength)
    if all(kids[c] is getattr(node, c) for c in node.CHILDREN):
        return node
    return dataclasses.replace(node, **kids)
