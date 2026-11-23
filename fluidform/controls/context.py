"""Shared drawing resources for everything the custom UI draws in a Scene."""

from .style import Metrics, ui_scale_for
from .text import Fonts, TextAtlas


def _default_overlay(res, atlas):
    """A ``WgpuOverlay`` on the WGSL renderer's device (needs wgpu with an adapter)."""
    from ..ir import wgsl_run
    from .wgpu_overlay import WgpuOverlay
    return WgpuOverlay(wgsl_run._get_device(), res, atlas)


class UIContext:
    """Fonts, the string atlas and the GPU overlay, shared by the controls
    panel and the selection HUD so they rasterise into one layer."""

    def __init__(self, res, overlay=None):
        self.res = (int(res[0]), int(res[1]))
        self.scale = ui_scale_for(self.res[1])
        self.metrics = Metrics(self.scale)
        self.fonts = Fonts(self.scale)
        self.atlas = TextAtlas(self.fonts)
        # overlay(res, atlas): the layer's owner, the window's (viewer.Viewer.overlay),
        # else a WgpuOverlay on the renderer's device
        self.overlay = (overlay or _default_overlay)(self.res, self.atlas)
