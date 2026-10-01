"""Boot/loading screen, drawn on the CPU with Pillow.

It is shown *while kernels compile*, so it must not need any kernel of its
own: the frame is rasterised with Pillow and handed to the canvas as the
same packed-RGBA8 host buffer ``canvas.set_image`` builds internally.
"""

import numpy as np
from PIL import Image, ImageDraw

from . import style as S

_SS = 3  # supersampling for the card's rounded edges


def _c8(c, a=1.0):
    return tuple(int(round(v * 255)) for v in c[:3]) + (int(round(a * 255)),)


def render(res, fonts, log, elapsed=None, scale=1.0):
    """Return the loading frame as a (W, H) uint32 array (field layout, y up)."""
    W, H = res
    bg = (0.055, 0.067, 0.078)
    img = Image.new("RGBA", (W, H), _c8(bg))
    s = scale
    pad = int(22 * s)
    lh = int(fonts.height("body") + 7 * s)
    last = log[-1] if log else {"message": "", "detail": None, "progress": None}
    n_lines = len(log) + (1 if last.get("detail") else 0)
    n_lines += 1 if last.get("progress") is not None else 0
    n_lines += 1 if elapsed is not None else 0
    cw = int(440 * s)
    ch = int(pad * 2 + fonts.height("brand") + 14 * s + lh * n_lines)
    cx0, cy0 = (W - cw) // 2, (H - ch) // 2

    # card: supersampled rounded rect + soft edge
    card = Image.new("RGBA", (cw * _SS, ch * _SS), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(
        (0, 0, cw * _SS - 1, ch * _SS - 1), radius=int(16 * s * _SS),
        fill=_c8(S.PANEL_BG, 1.0), outline=_c8((1, 1, 1), 0.08), width=_SS)
    card = card.resize((cw, ch), Image.LANCZOS)
    img.alpha_composite(card, (cx0, cy0))

    d = ImageDraw.Draw(img)
    x = cx0 + pad
    y = cy0 + pad
    brand = fonts.face("brand")
    d.text((x, y), "Fluid", font=brand, fill=_c8(S.INK))
    d.text((x + fonts.width("Fluid", "brand") - 1, y), "Form", font=brand, fill=_c8(S.FLUX))
    d.text((cx0 + cw - pad, y + 1), "Starting", font=fonts.face("small"), fill=_c8(S.FAINT), anchor="ra")
    y += fonts.height("brand") + 14 * s

    body, mono = fonts.face("body"), fonts.face("mono")
    for i, e in enumerate(log):
        is_last = i == len(log) - 1
        mark, mcol, tcol = ("›", S.FLUX, S.INK) if is_last else ("✓", S.POSITIVE, S.MUTED)
        d.text((x, y), mark, font=body, fill=_c8(mcol))
        d.text((x + 16 * s, y), e["message"], font=body, fill=_c8(tcol))
        y += lh
    if last.get("detail"):
        d.text((x + 16 * s, y), str(last["detail"]), font=fonts.face("small"), fill=_c8(S.FAINT))
        y += lh
    if last.get("progress") is not None:
        p = max(0.0, min(1.0, float(last["progress"])))
        bx0, bx1 = x + 16 * s, cx0 + cw - pad - 44 * s
        bh = 4 * s
        by = y + fonts.height("body") * 0.5 - bh * 0.5
        d.rounded_rectangle((bx0, by, bx1, by + bh), radius=bh / 2, fill=_c8((1, 1, 1), 0.10))
        if p > 0:
            d.rounded_rectangle((bx0, by, bx0 + max(bh, (bx1 - bx0) * p), by + bh), radius=bh / 2, fill=_c8(S.FLUX))
        d.text((cx0 + cw - pad, y), f"{int(p * 100)}%", font=mono, fill=_c8(S.INK), anchor="ra")
        y += lh
    if elapsed is not None:
        d.text((x + 16 * s, y), f"Elapsed {elapsed:.1f} s", font=fonts.face("small"), fill=_c8(S.FAINT))

    arr = np.asarray(img, dtype=np.uint8)[::-1].transpose(1, 0, 2)
    return np.ascontiguousarray(arr).view(np.uint32).reshape(W, H)
