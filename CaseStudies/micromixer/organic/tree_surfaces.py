"""Export the fluid volume of each tree (A, B) from the example's SDF as a patch-labelled STL for OpenFOAM.

The tree is cut flat at the inlet (inside the flared port) and a little short of the channel face, where each leaf
slot ends; its faces are then labelled `inlet`, `leaf0 .. leafN` (one patch per leaf, by position across the channel)
and `wall`.

    python tree_surfaces.py A 700      # writes cfd_tree/A/surface.stl  (resolution = samples along the longest axis)
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))
sys.path.insert(0, str(ROOT))

X_CUT = -0.03        # leaves are cut here, mm (the slots end flush at 0)


def tree_mesh(which, resolution):
    import example_organic_mixer as ex
    from fluidform.marching_cubes import MarchingCubes
    from fluidform.scene_renderer import Camera, Scene
    objs, g = ex.build_objects()
    part = {"A": objs[0], "B": objs[1]}[which]
    scene = Scene(name="tree", res=(64, 36), camera=Camera(pos=(0, 5, 5), target=(0, 0, 0)), objects=[part],
                  show_controls=False, rt_enabled=False, headless=True)
    mesh = MarchingCubes.mesh_scene(scene, resolution)
    return mesh, part, g


def write_solids(path, mesh, groups):
    """ASCII STL, one solid per patch name; groups maps name -> face indices."""
    v, f, n = mesh.vertices, mesh.faces, mesh.face_normals
    with open(path, "w") as fh:
        for name, idx in groups.items():
            fh.write(f"solid {name}\n")
            for i in idx:
                fh.write(" facet normal %g %g %g\n  outer loop\n" % tuple(n[i]))
                for k in f[i]:
                    fh.write("   vertex %.7g %.7g %.7g\n" % tuple(v[k]))
                fh.write("  endloop\n endfacet\n")
            fh.write(f"endsolid {name}\n")


def main(which, resolution):
    out = HERE / "cfd_tree" / which
    out.mkdir(parents=True, exist_ok=True)
    mesh, part, g = tree_mesh(which, resolution)
    print("raw mesh: %d faces, watertight %s" % (len(mesh.faces), mesh.is_watertight), flush=True)
    x_in = part.x_root - part.stem_len - 0.5
    mesh = mesh.slice_plane([x_in, 0, 0], [1, 0, 0], cap=True)
    mesh = mesh.slice_plane([X_CUT, 0, 0], [-1, 0, 0], cap=True)
    mesh.merge_vertices()
    print("cut mesh: %d faces, watertight %s, volume %.4f mm3" % (len(mesh.faces), mesh.is_watertight, mesh.volume), flush=True)
    vx = mesh.vertices[mesh.faces][:, :, 0]
    on_in = np.all(np.abs(vx - x_in) < 1e-6, axis=1)
    on_out = np.all(np.abs(vx - X_CUT) < 1e-6, axis=1)
    groups = {"inlet": np.where(on_in)[0]}
    cz = mesh.triangles_center[:, 2]
    lz = np.array(part.leaf_z)
    own = np.argmin(np.abs(cz[:, None] - lz[None, :]), axis=1)
    for j in range(len(lz)):
        groups["leaf%d" % j] = np.where(on_out & (own == j))[0]
    used = np.zeros(len(mesh.faces), bool)
    for idx in groups.values():
        used[idx] = True
    groups["wall"] = np.where(~used)[0]
    write_solids(out / "surface.stl", mesh, groups)
    bb = mesh.bounds
    inside = mesh.vertices[mesh.faces[groups["wall"][0]]].mean(axis=0)
    # a point certainly inside the fluid: on the centreline of the stem, a little downstream of the inlet cut
    loc = [x_in + 0.2, 0.0 if which == "A" else 0.0, part.side * 0.9]
    info = dict(which=which, x_in=float(x_in), x_cut=X_CUT, bounds=bb.tolist(), volume_mm3=float(mesh.volume),
                leaf_z=[float(v) for v in lz], inside=loc, faces={k: int(len(v)) for k, v in groups.items()})
    (out / "surface.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info["faces"]), "volume", info["volume_mm3"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500)
