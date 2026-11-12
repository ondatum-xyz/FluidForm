"""Path-trace the organic micromixer with FluidForm's own renderer (headless).
    python Examples/Advanced/example_organic_mixer.py --render out.png [--quick]"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))
import taichi as ti


def render_view(objs, eye, target, res, spp, bounces=6, bg=(0.0, 0.0, 0.0), zenith=None, sky=0.35):
    from fluidform.scene_renderer import Camera, Scene
    W, H = res
    cam = Camera(pos=eye, target=target)
    scene = Scene(name="organic", res=(W, H), camera=cam, objects=objs, headless=True, sdf_cache=False,
                  build_volume=None, background_color=bg, use_gradient=zenith is not None)
    scene.show_bbox = False; scene.show_floor = False
    scene.active_theme_bg = ti.Vector(list(bg)); scene.active_theme_sky = ti.Vector(list(zenith or bg))
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=sky)
    scene.set_sun_lighting(direction=(-0.6, 0.8, 0.5), color=(1.0, 0.97, 0.92), intensity=5.0)
    scene.set_render_tier(1); scene.sync_uniforms(); scene._build_bvh(); scene._rt_clear_full(); scene._rt_tonemap()
    for i in range(spp):
        scene.render_raytrace_sample(cam.pos, cam.target, i, 1, bounces)
        if (i + 1) % 16 == 0: print(f"  {i+1}/{spp}", flush=True)
    scene._rt_tonemap()
    px = scene.pixels_accum.to_numpy()                    # (W, H, 3) [x, y], y up
    return np.transpose(px, (1, 0, 2))[::-1]


# mixture-fraction colours: B blue -> violet (fully mixed, the channel's own colour) -> A orange, as in organic_cfd.png
C_B, C_MIX, C_A = (0.08, 0.28, 0.92), (0.55, 0.32, 0.85), (0.92, 0.38, 0.08)


def cfd_objects(body=False):
    """The device coloured by the end-to-end CFD's mixture fraction (device_cfd.py): each tree its own pole colour,
    the channel and outlet coloured point by point from the depth-averaged map."""
    import example_organic_mixer as ex
    from fluidform.geometry_object import Material
    m = np.load(HERE / "cfd_device" / "mixture_map.npz")
    c = m["c"].copy()
    # fill cells outside the fluid with their nearest neighbour across the channel, so sampling at the walls is clean
    for i in range(c.shape[0]):
        row = c[i]
        ok = ~np.isnan(row)
        if ok.any():
            row[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), row[ok])
        c[i] = row
    for j in range(c.shape[1]):
        col = c[:, j]
        ok = ~np.isnan(col)
        if ok.any():
            col[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), col[ok])
    c = np.nan_to_num(c, nan=0.25).astype(np.float32)

    @ti.data_oriented
    class MixedCFD(ex.MixerPart):
        def setup(self, cmap, x0, x1, z0, z1, f):
            self.cf = ti.field(ti.f32, shape=cmap.shape)
            self.cf.from_numpy(cmap)
            self.mx0, self.mx1, self.mz0, self.mz1, self.fmix = float(x0), float(x1), float(z0), float(z1), float(f)
            self.nx, self.nz = cmap.shape

        @ti.func
        def get_material(self, p: ti.math.vec3) -> Material:
            mat = self.material
            u = ti.math.clamp((p.x - self.mx0) / (self.mx1 - self.mx0) * self.nx - 0.5, 0.0, self.nx - 1.001)
            v = ti.math.clamp((p.z - self.mz0) / (self.mz1 - self.mz0) * self.nz - 0.5, 0.0, self.nz - 1.001)
            i, j = int(u), int(v)
            fu, fv = u - i, v - j
            cv = (self.cf[i, j] * (1 - fu) * (1 - fv) + self.cf[i + 1, j] * fu * (1 - fv) +
                  self.cf[i, j + 1] * (1 - fu) * fv + self.cf[i + 1, j + 1] * fu * fv)
            cb, cm, ca = ti.Vector(list(C_B)), ti.Vector(list(C_MIX)), ti.Vector(list(C_A))
            col = cm
            if cv < self.fmix:
                col = cb + (cm - cb) * ti.math.clamp(cv / self.fmix, 0.0, 1.0)
            else:
                col = cm + (ca - cm) * ti.math.clamp((cv - self.fmix) / (1.0 - self.fmix), 0.0, 1.0)
            mat.color = col
            mat.radiance = col * 0.35
            return mat

    objs, g = ex.build_objects(body=body)
    mixed = MixedCFD(ex._M, g, None, name="Mixed")
    mixed.setup(c, m["x0"], m["x1"], m["z0"], m["z1"], g["f"])
    mixed.material = Material(color=ti.Vector(list(C_MIX)), alpha=1.0, metallic=0.0, roughness=0.15, ior=1.4)
    mixed.material.emissivity = 0.05
    for obj, col in ((objs[0], C_A), (objs[1], C_B)):
        obj.material.color = ti.Vector(list(col))
        obj.material.radiance = [0.35 * v for v in col]
    return [objs[0], objs[1], mixed] + objs[3:], g


def main(out, quick=False, view="hero", res=None, spp=None):
    import example_organic_mixer as ex
    if view in ("cfd", "hero", "hero_bare"):
        objs, g = cfd_objects(body=(view == "hero"))
    else:
        objs, g = ex.build_objects(body=(view in ("hero", "chip")))
    L = g["L_taper_mm"] + g["L_straight_mm"]
    x_lo = -(3.0 + 0.9 + g["lam_mm"] * 8 * 0.5)
    cx = 0.5 * (x_lo + L)
    res, spp = res or ((640, 360) if quick else (1920, 1080)), spp or (24 if quick else 160)
    cx_m = 0.5 * (-1.0 + L + 2.4)              # the mixing section, from the leaf slots to the outlet port
    eyes = {"hero": ((cx - 9.0, 8.4, 9.4), (cx - 1.4, 0.0, 0.0)),
            "chip": ((cx - 6.0, 7.5, 9.0), (cx - 1.0, 0.0, 0.0)),
            "hero_bare": ((cx - 9.0, 8.4, 9.4), (cx - 1.4, 0.0, 0.0)),     # the hero without the resin, for a slider
            "cfd": ((cx - 6.6, 9.0, 8.0), (cx - 0.4, 0.0, 0.0)),
            "top": ((cx, 14.0, 0.01), (cx, 0.0, 0.0)),
            "junction": ((-1.2, 2.2, 2.4), (0.2, 0.0, 0.0)),
            "branches": ((0.1, 5.4, 0.01), (0.1, 0.0, 0.0)),
            "mixing": ((cx_m, 11.6, 0.01), (cx_m, 0.0, 0.0))}
    eye, tgt = eyes[view]
    if view in ("hero", "chip", "hero_bare"):
        # light passes through the clear chip several times, so allow more bounces
        img = render_view(objs, eye, tgt, res, spp, bounces=10, sky=0.6)
    else:
        img = render_view(objs, eye, tgt, res, spp)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], quick="--quick" in sys.argv, view=(sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "hero"))
