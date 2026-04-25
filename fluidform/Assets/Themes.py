themes = {
    "Light": {
        "bg_color": [0.9, 0.9, 0.95],
        "sky_color": [0.4, 0.7, 1.0],
        "floor_color": [0.6, 0.6, 0.6],
        "bbox_color": [0.1, 0.1, 0.1],
        "slice_in": [1.0, 0.4, 0.1],
        "slice_out": [0.1, 0.4, 1.0],
        # Wireframe: dark ink edges on near-white background
        "wf_edge_color": [0.05, 0.05, 0.08],
        "wf_base_color": [0.88, 0.88, 0.92],
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [1.0, 0.92, 0.83], 'intensity': 6000.0},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.8, 0.8, 1.0], 'intensity': 2500.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Dark": {
        "bg_color": [0.05, 0.05, 0.08],
        "sky_color": [0.02, 0.02, 0.05],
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
        # Wireframe: bright cyan-white edges on near-black background
        "wf_edge_color": [0.75, 0.90, 1.0],
        "wf_base_color": [0.10, 0.14, 0.20],
        "lights": [
            {'pos': [0.5, 0.8, 0.5], 'color': [1.0, 0.92, 0.83], 'intensity': 3.0, 'type': 'directional'},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.8, 0.8, 1.0], 'intensity': 2500.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Cyberpunk": {
        "bg_color": [0.05, 0.0, 0.1],
        "sky_color": [0.1, 0.0, 0.2],
        "floor_color": [0.1, 0.0, 0.15],
        "bbox_color": [0.0, 1.0, 0.8], # Cyan
        "slice_in": [1.0, 0.0, 0.5],   # Neon Pink
        "slice_out": [0.5, 0.0, 1.0],  # Purple
        # Wireframe: neon cyan edges on deep-purple background
        "wf_edge_color": [0.0, 1.0, 0.8],
        "wf_base_color": [0.08, 0.0, 0.14],
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [1.0, 0.0, 1.0], 'intensity': 8000.0},   # Magenta
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.0, 1.0, 1.0], 'intensity': 8000.0},  # Cyan
            {'pos': [0.0, 100.0, -50.0], 'color': [0.5, 0.5, 1.0], 'intensity': 8000.0} # Blue
        ]
    },
    "Modern": {
        "bg_color": [0.15, 0.16, 0.20],
        "sky_color": [0.1, 0.1, 0.15],
        "floor_color": [0.25, 0.26, 0.30],
        "bbox_color": [0.9, 0.9, 0.95],
        "slice_in": [1.0, 0.2, 0.5],
        "slice_out": [0.2, 0.8, 1.0],
        # Wireframe: soft white edges on dark slate background
        "wf_edge_color": [0.85, 0.85, 0.92],
        "wf_base_color": [0.18, 0.19, 0.24],
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [0.83, 0.83, 1.0], 'intensity': 6000.0},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.67, 0.67, 1.0], 'intensity': 3000.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Retro": {
        "bg_color": [0.1, 0.05, 0.0],
        "sky_color": [0.2, 0.1, 0.0],
        "floor_color": [0.3, 0.2, 0.1],
        "bbox_color": [1.0, 0.6, 0.2],
        "slice_in": [1.0, 0.8, 0.0],
        "slice_out": [0.0, 0.8, 0.2],
        # Wireframe: warm amber edges on dark sepia background
        "wf_edge_color": [1.0, 0.65, 0.15],
        "wf_base_color": [0.12, 0.07, 0.02],
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [1.0, 0.67, 0.33], 'intensity': 6000.0},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.5, 1.0, 0.5], 'intensity': 2000.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 2000.0}
        ]
    },
    "Classic": {
        "bg_color": [0.8, 0.78, 0.75],
        "sky_color": [0.6, 0.65, 0.7],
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
        # Wireframe: dark charcoal edges on warm parchment background
        "wf_edge_color": [0.15, 0.12, 0.10],
        "wf_base_color": [0.78, 0.74, 0.70],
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
    }
}