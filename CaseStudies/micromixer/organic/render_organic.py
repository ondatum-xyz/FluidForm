"""Path-trace the organic micromixer with FluidForm's own renderer (headless).
    python Examples/Advanced/example_organic_mixer.py --render out.png [--quick]"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))
import taichi as ti


def render_view(objs, eye, target, res, spp, bounces=6, bg=(0.0, 0.0, 0.0)):
    from fluidform.scene_renderer import Camera, Scene
    W, H = res
    cam = Camera(pos=eye, target=target)
    scene = Scene(name="organic", res=(W, H), camera=cam, objects=objs, headless=True, sdf_cache=False,
                  build_volume=None, background_color=bg, use_gradient=False)
    scene.show_bbox = False; scene.show_floor = False
    scene.active_theme_bg = ti.Vector(list(bg)); scene.active_theme_sky = ti.Vector(list(bg))
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(-0.6, 0.8, 0.5), color=(1.0, 0.97, 0.92), intensity=5.0)
    scene.set_render_tier(1); scene.sync_uniforms(); scene._build_bvh(); scene._rt_clear_full(); scene._rt_tonemap()
    for i in range(spp):
        scene.render_raytrace_sample(cam.pos, cam.target, i, 1, bounces)
        if (i + 1) % 16 == 0: print(f"  {i+1}/{spp}", flush=True)
    scene._rt_tonemap()
    px = scene.pixels_accum.to_numpy()                    # (W, H, 3) [x, y], y up
    return np.transpose(px, (1, 0, 2))[::-1]


def main(out, quick=False, view="hero", res=None, spp=None):
    import example_organic_mixer as ex
    objs, g = ex.build_objects()
    L = g["L_taper_mm"] + g["L_straight_mm"]
    x_lo = -(3.0 + 0.9 + g["lam_mm"] * 8 * 0.5)
    cx = 0.5 * (x_lo + L)
    res, spp = res or ((640, 360) if quick else (1920, 1080)), spp or (24 if quick else 160)
    cx_m = 0.5 * (-1.0 + L + 2.4)              # the mixing section, from the leaf slots to the outlet port
    eyes = {"hero": ((cx - 7.4, 6.5, 7.0), (cx - 2.4, 0.0, 0.0)),
            "top": ((cx, 14.0, 0.01), (cx, 0.0, 0.0)),
            "junction": ((-1.2, 2.2, 2.4), (0.2, 0.0, 0.0)),
            "branches": ((0.1, 5.4, 0.01), (0.1, 0.0, 0.0)),
            "mixing": ((cx_m, 11.6, 0.01), (cx_m, 0.0, 0.0))}
    eye, tgt = eyes[view]
    img = render_view(objs, eye, tgt, res, spp)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], quick="--quick" in sys.argv, view=(sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "hero"))
