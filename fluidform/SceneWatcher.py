"""Hot-reload a scene-definition file into a running Scene.

Usage:
    from fluidform.SceneWatcher import SceneWatcher
    watcher = SceneWatcher(scene, "Examples/Basics/scene_live.py", entry="build")
    while scene.window.running:
        watcher.poll()        # call once per frame on the main thread
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()

The watched file must define ``entry()`` returning ``list[GeometryObject]``.
On save, the module is reloaded and ``Scene.replace_objects`` is called.
"""
import importlib.util
import os
import traceback


class SceneWatcher:
    def __init__(self, scene, path: str, entry: str = "build", interval: float = 0.25):
        self.scene = scene
        self.path = os.path.abspath(path)
        self.entry = entry
        self.interval = interval
        self._mtime = 0.0
        self._last_check = 0.0
        self._module = None
        self._load(initial=True)

    def _load(self, initial: bool = False):
        spec = importlib.util.spec_from_file_location("_fluidform_live_scene", self.path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            objs = getattr(module, self.entry)()
        except Exception:
            print(f"[SceneWatcher] reload failed:\n{traceback.format_exc()}", flush=True)
            return
        self._module = module
        if not initial:
            self.scene.replace_objects(objs)
            print(f"[SceneWatcher] reloaded {self.path} ({len(objs)} objects)", flush=True)
        else:
            self.scene.replace_objects(objs)

    def poll(self):
        import time
        now = time.time()
        if now - self._last_check < self.interval:
            return
        self._last_check = now
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return
        if mtime != self._mtime:
            if self._mtime != 0.0:
                self._load()
            self._mtime = mtime
