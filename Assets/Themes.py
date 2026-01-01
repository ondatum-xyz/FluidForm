themes = {
    "Light": {
        "bg_color": [0.9, 0.9, 0.95],
        "floor_color": [0.6, 0.6, 0.6],
        "bbox_color": [0.1, 0.1, 0.1],
        "slice_in": [1.0, 0.4, 0.1],
        "slice_out": [0.1, 0.4, 1.0],
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [1.0, 0.92, 0.83], 'intensity': 6000.0},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.8, 0.8, 1.0], 'intensity': 2500.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Dark": {
        "bg_color": [0.05, 0.05, 0.08],
        "floor_color": [0.5, 0.5, 0.5],
        "bbox_color": [0.8, 0.8, 0.8],
        "slice_in": [1.0, 0.4, 0.1],
        "slice_out": [0.1, 0.4, 1.0],
        "lights": [
            {'pos': [0.5, 0.8, 0.5], 'color': [1.0, 0.92, 0.83], 'intensity': 3.0, 'type': 'directional'},
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.8, 0.8, 1.0], 'intensity': 2500.0},
            {'pos': [0.0, 100.0, -50.0], 'color': [1.0, 1.0, 1.0], 'intensity': 3000.0}
        ]
    },
    "Cyberpunk": {
        "bg_color": [0.05, 0.0, 0.1],
        "floor_color": [0.1, 0.0, 0.15],
        "bbox_color": [0.0, 1.0, 0.8], # Cyan
        "slice_in": [1.0, 0.0, 0.5],   # Neon Pink
        "slice_out": [0.5, 0.0, 1.0],  # Purple
        "lights": [
            {'pos': [50.0, 80.0, 50.0], 'color': [1.0, 0.0, 1.0], 'intensity': 8000.0},   # Magenta
            {'pos': [-30.0, 50.0, 30.0], 'color': [0.0, 1.0, 1.0], 'intensity': 8000.0},  # Cyan
            {'pos': [0.0, 100.0, -50.0], 'color': [0.5, 0.5, 1.0], 'intensity': 8000.0} # Blue
        ]
    }
}