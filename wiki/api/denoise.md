# Denoising

Intel Open Image Denoise for path-traced renders, imported from `fluidform.denoise`.
It needs the `denoise` extra (`pip install "fluidform[denoise]"`). Most code uses it
through `Scene.render_image(denoise=True)`. See [Rendering modes](../Rendering-Modes.md).

!!! warning "Experimental"
    `fluidform.denoise` is experimental: its API may change between minor releases, and it may move to a
    separate package. If it moves, the old import keeps working, with a deprecation warning, for at
    least one release. Changes are listed in the changelog.

::: fluidform.denoise.available

::: fluidform.denoise.device_name

::: fluidform.denoise.denoise
