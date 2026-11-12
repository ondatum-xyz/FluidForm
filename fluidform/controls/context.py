"""Shared drawing resources for everything the custom UI draws in a Scene."""

from .canvas import UIOverlay
from .style import Metrics, ui_scale_for
from .text import Fonts, TextAtlas


class UIContext:
    """Fonts, the string atlas and the GPU overlay, shared by the controls
    panel and the selection HUD so they rasterise into one layer."""

    def __init__(self, res, overlay=None):
        self.res = (int(res[0]), int(res[1]))
        self.scale = ui_scale_for(self.res[1])
        self.metrics = Metrics(self.scale)
        self.fonts = Fonts(self.scale)
        self.atlas = TextAtlas(self.fonts)
        # overlay(res, atlas): the layer's owner, a Taichi UIOverlay unless the
        # window is wgpu's (viewer.Viewer.overlay)
        self.overlay = (overlay or UIOverlay)(self.res, self.atlas)
