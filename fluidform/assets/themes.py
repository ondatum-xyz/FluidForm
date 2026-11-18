themes = {
    "Dark": {
        # A true black backdrop gives transparent and emissive materials a
        # clean product-visualisation silhouette.  The renderer preserves
        # surface skylight while treating an all-black environment as intent.
        "bg_color": [0.0, 0.0, 0.0],
        "sky_color": [0.0, 0.0, 0.0],
        "floor_color": [0.5, 0.5, 0.5],
        "bbox_color": [0.8, 0.8, 0.8],
        "slice_in": [1.0, 0.4, 0.1],
        "slice_out": [0.1, 0.4, 1.0],
        "mesh_core": [0.0, 0.8, 0.4],
        "mesh_boundary": [0.9, 0.3, 0.1],
        "mesh_inflation": [
            [0.1, 0.3, 0.7],
            [0.2, 0.5, 0.9],
            [0.4, 0.7, 1.0]
        ],
        # Kept low and cool-neutral so it doesn't wash out the dark aesthetic.
        "skylight_color": [0.25, 0.28, 0.38],
        "skylight_intensity": 0.15,
        "lights": [
            {'pos': [0.5, 0.8, 0.5], 'color': [1.0, 0.92, 0.83], 'intensity': 3.0, 'type': 'directional'},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.8, 0.8, 1.0], 'intensity': 2500.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Classic": {
        # Warm white background (both horizon/ambient bg_color and zenith
        # sky_color — see get_background()'s horizon->zenith gradient) rather
        # than a cold grey. Kept close together so Classic reads as a flat
        # warm-white studio backdrop instead of an outdoor sky gradient.
        "bg_color": [0.92, 0.88, 0.8],
        "sky_color": [0.93, 0.89, 0.81],
        "floor_color": [0.45, 0.42, 0.4],
        "bbox_color": [0.2, 0.18, 0.15],
        "slice_in": [0.8, 0.3, 0.1],
        "slice_out": [0.1, 0.3, 0.8],
        "mesh_core": [0.0, 0.8, 0.4],
        "mesh_boundary": [0.9, 0.3, 0.1],
        "mesh_inflation": [
            [0.1, 0.3, 0.7],
            [0.2, 0.5, 0.9],
            [0.4, 0.7, 1.0]
        ],
        # Warm white ambient fill, matching bg_color — this used to default
        # to a hardcoded cool grey (0.55, 0.62, 0.72) regardless of theme,
        # which is what actually made the background read cold/grey even
        # after bg_color/sky_color were warmed up (skylight adds on top of
        # them in get_background()).
        "skylight_color": [0.9, 0.85, 0.75],
        "skylight_intensity": 0.12,
        # The backdrop stays pale for the camera, but lights the scene at a
        # sixth, with the skylight cut from 0.4: unscaled they made a white
        # dome around every part, and the parts washed out (issue #255).
        "light_env": 0.15,
        "lights": [
            # Warm directional key — slightly softer than the prior 3.5 so the
            # softer matte metals don't blow out under midday-sun intensity.
            {'pos': [0.5, 0.8, 0.5], 'color': [1.0, 0.9, 0.8], 'intensity': 3.0, 'type': 'directional'},
            # Cool-leaning fill — introduces warm/cool contrast so forms model
            # properly against the warm parchment background.  Prior fill was
            # warm-on-warm, which flattened shapes.
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.85, 0.9, 1.0], 'intensity': 1800.0},
            # Cool rim from behind — boosted to give metals a crisp silhouette
            # now that their body highlights are dimmer under the new BSDF.
            {'pos': [0.0, 100.0, -50.0], 'color': [0.85, 0.9, 1.0], 'intensity': 2800.0}
        ]
    },
    "Golden Hour": {
        # Warm, low-sun look — dimmer overall than Classic, with the strong
        # cool backlight replaced by a soft warm rim.
        #
        # bg_color is the HORIZON tone: it doubles as the ambient IBL term for
        # diffuse/metallic shading (get_background/render_raytrace_sample use
        # it as the HDRI-off fallback) AND as the base the build-plate floor
        # overlay blends over at floor_alpha (0.8 by default) — a pale
        # bg_color made the whole scene, floor included, wash out toward
        # white after ACES + gamma. Kept darker/more saturated than a "sky"
        # colour would suggest so ambient/floor brightness stays in check.
        #
        # sky_color is the ZENITH tone: get_background() blends bg_color ->
        # sky_color by the ray's vertical component, so the sky actually
        # reads as a gradient (warm glow low down, cooling into dusk higher
        # up) instead of one flat orange wash over everything.
        "bg_color": [0.55, 0.32, 0.18],
        "sky_color": [0.16, 0.14, 0.22],
        "floor_color": [0.28, 0.2, 0.13],
        "bbox_color": [0.2, 0.12, 0.06],
        "slice_in": [1.0, 0.45, 0.15],
        "slice_out": [0.2, 0.35, 0.6],
        "mesh_core": [0.0, 0.8, 0.4],
        "mesh_boundary": [0.9, 0.3, 0.1],
        "mesh_inflation": [
            [0.1, 0.3, 0.7],
            [0.2, 0.5, 0.9],
            [0.4, 0.7, 1.0]
        ],
        # Warm, muted dusk ambient — matches the theme's bg/floor tones
        # rather than the constructor's cool-grey default.
        "skylight_color": [0.6, 0.45, 0.32],
        "skylight_intensity": 0.2,
        "lights": [
            # Key: low, warm sun. `pos` is a direction for directional lights —
            # low y relative to x/z gives the shallow, near-horizon angle of
            # golden hour.
            {'pos': [0.7, 0.25, 0.35], 'color': [1.0, 0.65, 0.35], 'intensity': 1.6, 'type': 'directional'},
            # Fill: soft warm bounce light. Raised from y=15 to y=30 and
            # dimmed further — at y=15 (close to the y=0 build plate) it read
            # as light bouncing up off the plate rather than ambient fill.
            {'pos': [-30.0, 30.0, 20.0], 'color': [1.0, 0.78, 0.55], 'intensity': 400.0},
            # Rim: Classic uses a strong cool backlight (intensity 2800) here —
            # that's the "back light" that makes a scene feel cold/overlit
            # from behind. Warmed up and dropped to a subtle amber edge.
            {'pos': [0.0, 40.0, -50.0], 'color': [1.0, 0.55, 0.3], 'intensity': 350.0}
        ]
    }
}
