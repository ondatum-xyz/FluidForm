"""A Taichi ``Scene`` as the WGSL renderer's inputs.

``wgsl_inputs(scene)`` reads what ``wgsl_run.WgslScene`` and its shading need
from a ``scene_renderer.Scene``: the objects' IR trees, the scene's baked grid
when its cache is on (``grid_store.scene_grid``), one ``wgsl_scene.Material``
per object, the lights and the environment, as the Taichi uniforms hold them.
Needs wgpu.
"""
from __future__ import annotations


def _vec(v):
    return tuple(float(x) for x in (v.to_numpy() if hasattr(v, "to_numpy") else v))


def wgsl_inputs(scene, **kw):
    """``(WgslScene, materials, lights, env)`` for ``scene``; ``kw`` goes to
    ``WgslScene``. Bakes the grid first if it is stale."""
    from . import wgsl_run
    from .wgsl_scene import Environment, Light, Material
    from ..grid_store import scene_grid
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    lights = [Light(_vec(scene.lights[i].pos), _vec(scene.lights[i].color), float(scene.lights[i].intensity),
                    int(scene.lights[i].type)) for i in range(scene.num_lights)]
    env = Environment(_vec(u.bg_color), _vec(u.sky_zenith_color), bool(u.use_gradient),
                      bool(u.skylight_enabled), _vec(u.skylight_color), float(u.skylight_intensity))
    mats = [Material(_vec(m.color), float(m.metallic), float(m.roughness), float(m.emissivity),
                     _vec(m.radiance), float(m.alpha), float(m.ior))
            for m in (o.material for o in scene.objects)]
    grid = scene_grid(scene)
    ws = wgsl_run.WgslScene([o.to_ir() for o in scene.objects], grid=grid,
                            grid_store=scene.grid_store if grid is not None else None, **kw)
    return ws, mats, lights, env
