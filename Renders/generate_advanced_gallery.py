#!/usr/bin/env python3
"""The advanced examples' renders as one contact sheet.

Runs each example in Examples/Advanced with ``--render`` (one process each,
one after another: they share the GPU), keeps the full-size PNGs in
``--out`` (not committed), and tiles them three across, each captioned,
into ``Renders/advanced_examples.jpg`` for the README and the wiki.

    python Renders/generate_advanced_gallery.py                  # 1600 x 1000, 256 spp each (an hour or so)
    python Renders/generate_advanced_gallery.py --quick          # 800 x 500, 24 spp: a preview in minutes
    python Renders/generate_advanced_gallery.py --sheet-only     # re-tile the PNGs already in --out
    python Renders/generate_advanced_gallery.py --only midsole manifold

Every example's ``render()`` follows the same staging so the sheet reads as a
set: 1600 x 1000, the path tracer in full mode, a dark backdrop with no floor,
grid or build-volume box, materials in the part's own colours, and one cutaway.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADVANCED = ROOT / "Examples" / "Advanced"
FONT = ROOT / "fluidform" / "assets" / "Fonts" / "IBMPlexSans[wdth,wght].ttf"

# (example, caption), in the sheet's reading order.
EXAMPLES = [
    ("heat_exchanger", "Gyroid heat exchanger"),
    ("midsole", "Graded lattice midsole"),
    ("coral_vent", "Coral fuel-gas injector"),
    ("manifold", "Auto-routed hydraulic manifold"),
    ("micromixer", "Multilamination micromixer"),
    ("generative_bracket", "Generative engine bracket"),
    ("conformal_cooling", "Conformal-cooled core insert"),
    ("mechanical_assembly", "Printed gearbox housing"),
    ("scan_to_casting", "Scan to casting: the sand mould"),
    ("am_showcase", "SCARA arm link"),
    ("porous_implant", "Graded scaffold and lattice cage"),
    ("cold_plate", "Graded lattice cold plate"),
    ("ct_vertebra", "CT vertebra with a gyroid core"),
]

TILE = (640, 400)          # each render, scaled from 1600 x 1000
GAP = 10                   # px between tiles and round the edge
CAPTION_H = 34             # px under each tile
BACKDROP = (17, 17, 22)    # a shade under the renders' own background


def render_all(out: Path, names, quick: bool) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for name in names:
        png = out / f"{name}.png"
        cmd = [sys.executable, str(ADVANCED / f"example_{name}.py"), "--render", str(png)]
        if quick:
            cmd.append("--quick")
        t = time.time()
        print(f"  {name} ...", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
        print(f"  {name}: {time.time() - t:.0f} s", flush=True)


def contact_sheet(out: Path, path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    cols, rows = 3, (len(EXAMPLES) + 2) // 3
    w = cols * TILE[0] + (cols + 1) * GAP
    h = rows * (TILE[1] + CAPTION_H) + (rows + 1) * GAP
    sheet = Image.new("RGB", (w, h), BACKDROP)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(FONT), 17)
    for k, (name, caption) in enumerate(EXAMPLES):
        r, c = divmod(k, cols)
        x = GAP + c * (TILE[0] + GAP)
        y = GAP + r * (TILE[1] + CAPTION_H + GAP)
        png = out / f"{name}.png"
        if png.exists():
            img = Image.open(png).convert("RGB").resize(TILE, Image.LANCZOS)
            sheet.paste(img, (x, y))
        else:
            draw.rectangle((x, y, x + TILE[0] - 1, y + TILE[1] - 1), outline=(80, 80, 90))
        draw.text((x + 2, y + TILE[1] + 8), caption, fill=(215, 215, 222), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88, optimize=True, progressive=True)
    print(f"  wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "gallery", help="where the full-size PNGs go")
    ap.add_argument("--sheet", type=Path, default=ROOT / "Renders" / "advanced_examples.jpg")
    ap.add_argument("--quick", action="store_true", help="800 x 500 at 24 spp")
    ap.add_argument("--sheet-only", action="store_true", help="tile the PNGs already in --out")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="render only these examples")
    a = ap.parse_args(argv)
    known = [n for n, _ in EXAMPLES]
    if a.only and set(a.only) - set(known):
        ap.error(f"unknown example(s) {sorted(set(a.only) - set(known))}; known: {', '.join(known)}")
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.sheet_only:
        render_all(a.out, a.only or known, a.quick)
    contact_sheet(a.out, a.sheet)


if __name__ == "__main__":
    main()
