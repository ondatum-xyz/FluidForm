"""Flow: coolant through a cooling passage, drawn on its walls or in the passage itself.

A block with an S-shaped 5 mm passage is solved as it is modelled, with no mesh or
export, and cut open to show what the coolant does: to the walls, as streamlines with
moving pulses, on a slice, or as a cloud.
It needs the flow solver, Streamwise:
https://github.com/ondatum-xyz/Streamwise

    python Examples/Features/example_flow.py                    # the viewer
    python Examples/Features/example_flow.py --heat             # heat instead of pressure
    python Examples/Features/example_flow.py --lines            # streamlines; --slice and --volume too
    python Examples/Features/example_flow.py --lines --render out.png

The window's Flow tab switches between them and moves the slice. The solve comes first and takes about a minute on an Apple M4.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import fluidform  # noqa: E402
from fluidform import Box, Camera, Scene, Spline  # noqa: E402
from fluidform.openfoam import Fluid  # noqa: E402
from fluidform.physics import flow  # noqa: E402

GLYCOL = Fluid("50% water-glycol at 20 C", rho=1070.0, mu=5e-3, k=0.38, cp=3300.0)


def block():
    part = Box(center=(0, 0, 0), bounds=(12, 24, 6), color=(0.62, 0.65, 0.70), roughness=0.4)
    path = [(0, -32, 0), (0, -25, 0), (0, -18, 0), (6, -8, 0), (-6, 8, 0), (0, 18, 0), (0, 25, 0), (0, 32, 0)]
    part.subtraction(Spline(path, radius=2.5, grid_res=320))          # fine enough for a smooth wall
    return part


def build_scene(show="pressure", **kw):
    part = block()
    # 1 m/s in at the bottom. The bends need the fine mesh: at the default 16 across, the film coefficient reads half.
    result = flow.analyse(part, 1.0, along="y", fluid=GLYCOL, across=48)
    scene = Scene(name="Flow", objects=[part], camera=Camera(pos=(30, 16, 84), target=(0, -3, 0)), build_volume=None,
                  enable_slicing=True, **kw)
    scene.show_bbox = False
    cut = scene.slices[0]                                    # keep z <= 0: half the passage
    cut.data, cut.state, cut.visuals = (0.0, 0.0, 1.0, 0.0), 1, 0
    if show in ("pressure", "heat"):
        colours = flow.show_flow(part, result, show)
        scene.sync_materials()
    else:
        colours = {"lines": flow.show_lines, "slice": flow.show_slice, "volume": flow.show_volume}[show](scene, result)
    print(result)
    print(colours)
    if not kw.get("headless"):                               # the Flow tab, to change all this in the window
        flow.show_panel(scene, result, lines=show == "lines", slices=show == "slice", volume=show == "volume")
    return scene, colours


def render(path, show):
    from PIL import Image, ImageDraw, ImageFont
    from fluidform.physics import stress_ramp
    font = os.path.join(os.path.dirname(fluidform.__file__), "assets", "Fonts", "IBMPlexMono-Regular.ttf")
    scene, colours = build_scene(show, headless=True, res=(1200, 900), background_color=(0.93, 0.94, 0.95),
                                 use_gradient=False)
    scene.save_image(path, samples=96)
    img = Image.open(path).convert("RGB")
    bar = Image.fromarray((stress_ramp([i / 399 for i in range(400)])[None] * 255).astype("uint8")).resize((400, 18))
    img.paste(bar, (400, 850))
    ImageDraw.Draw(img).text((600, 838), str(colours), fill=(40, 40, 40), anchor="mb", font=ImageFont.truetype(font, 20))
    img.save(path)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    show = next((k for k in ("heat", "lines", "slice", "volume") if f"--{k}" in args), "pressure")
    if "--render" in args:
        render(args[args.index("--render") + 1], show)
    else:
        build_scene(show, show_controls=True)[0].start()
