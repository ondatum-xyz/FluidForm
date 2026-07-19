"""Live SDF editing — edit scene_live.py while this is running.

    python Examples/Basics/example_hot_reload.py
"""
import os

from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.SceneWatcher import SceneWatcher

SCENE_FILE = os.path.join(os.path.dirname(__file__), "scene_live.py")

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[60.0, 25.0, 20.0], shape='box')
camera = Camera(pos=(0, 20, 55), target=(0, 6, 0))

scene = Scene(
    name="FluidForm — Live Reload",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[],
)

watcher = SceneWatcher(scene, SCENE_FILE, entry="build")

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        watcher.poll()
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
