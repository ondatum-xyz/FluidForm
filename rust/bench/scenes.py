from common import *
import numpy as np

def simple_scene():
    from fluidform.primitives import Box, Cylinder, Sphere, Torus
    from fluidform.scene_renderer import Scene
    body = Box(center=(0, 0, 0), bounds=(30, 15, 20)).union(Sphere(center=(20, 10, 0), radius=12.0), k=3.0)
    body = body.subtraction(Cylinder(center=(0, 0, 0), radius=6.0, height=60.0), k=1.0)
    objs = [body, Torus(center=(0, 30, 0), tx=10.0, ty=3.0)]
    return Scene(objects=objs, res=(64, 48), headless=True, build_volume=None, sdf_cache=False)

def lattice_scene():
    from fluidform.primitives import Box, Sphere
    from fluidform.infills import Gyroid, SchwarzP
    from fluidform.scene_renderer import Scene
    a = Box(center=(0, 0, 0), bounds=(25, 25, 25)).intersection(Gyroid(period=6.0, thickness=0.8))
    b = Sphere(center=(55, 0, 0), radius=25.0).intersection(SchwarzP(period=5.0, thickness=0.6))
    shell = Box(center=(0, 0, 0), bounds=(25, 25, 25)).subtraction(Box(center=(0, 0, 0), bounds=(24, 24, 24)))
    return Scene(objects=[a, b, shell], res=(64, 48), headless=True, build_volume=None, sdf_cache=False)

def hx_objects(seal=False):
    sys.path.insert(0, REPO + "/Examples/Advanced")
    import example_heat_exchanger as hx
    return hx.build_heat_exchanger_objects(seal_closed_cells=seal)

def hx_scene(seal=False):
    from fluidform.scene_renderer import Scene
    return Scene(objects=hx_objects(seal), res=(64, 48), headless=True, build_volume=None, sdf_cache=False)

SCENES = {"simple": simple_scene, "lattice": lattice_scene, "hx": hx_scene}
