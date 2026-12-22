"""
Materials of the 3D floor plan (Homish house style: warm whites, light oak, charcoal wall caps - the same
palette family as the 2D redraw) and the floor finish per room type.

Colours are sRGB 0-255. glTF stores linear factors, the CPU renderer shades in linear light; both convert
with srgb_to_linear().
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Material:
    color: tuple[int, int, int]
    roughness: float = 0.85
    metallic: float = 0.0
    alpha: float = 1.0
    pattern: str | None = None             # floor finish (patterns.PATTERNS)
    double_sided: bool = False


MATERIALS: dict[str, Material] = {
    # shell
    "wall": Material((244, 242, 237), 0.92),
    "wall_cap": Material((62, 62, 62), 0.8),
    "sill": Material((236, 233, 227), 0.5),
    "slab_top": Material((228, 225, 218), 0.7),          # thresholds under door gaps
    "slab_side": Material((198, 196, 191), 0.9),
    "ground": Material((250, 250, 248), 1.0),
    # floors
    "floor_wood": Material((206, 174, 133), 0.6, pattern="planks"),
    "floor_tile": Material((236, 233, 226), 0.35, pattern="tiles600"),
    "floor_kitchen": Material((228, 225, 218), 0.35, pattern="tiles600"),
    "floor_wet": Material((214, 220, 222), 0.4, pattern="tiles300"),
    "floor_utility": Material((222, 220, 214), 0.5, pattern="tiles300"),
    "floor_deck": Material((178, 136, 98), 0.7, pattern="deck"),
    "floor_shaft": Material((128, 128, 128), 0.95),
    # openings
    "glass": Material((188, 214, 228), 0.05, alpha=0.32, double_sided=True),
    "frame": Material((92, 96, 100), 0.4, 0.6),
    "rail": Material((150, 154, 158), 0.3, 0.8),
    "door": Material((184, 146, 106), 0.6),
    "door_entrance": Material((120, 86, 60), 0.55),
    # furniture
    "wood": Material((150, 112, 80), 0.6),
    "wood_light": Material((218, 196, 162), 0.6),
    "fabric": Material((160, 166, 170), 0.95),
    "fabric_dark": Material((112, 118, 124), 0.95),
    "cushion": Material((226, 219, 206), 0.95),
    "linen": Material((248, 247, 244), 0.95),
    "blanket": Material((128, 172, 154), 0.95),          # muted Homish green
    "rug": Material((222, 210, 194), 1.0),
    "ceramic": Material((250, 250, 250), 0.15),
    "steel": Material((194, 198, 202), 0.3, 0.8),
    "steel_dark": Material((140, 144, 148), 0.35, 0.8),
    "black": Material((44, 44, 46), 0.3),
    "screen": Material((30, 32, 36), 0.15),
    "granite": Material((176, 173, 166), 0.3),            # light grey quartz worktop
    "cabinet": Material((238, 236, 231), 0.6),
    "water": Material((205, 228, 238), 0.05),
    "plant": Material((98, 152, 112), 0.9),
    "plant_dark": Material((72, 122, 88), 0.9),
    "pot": Material((192, 122, 88), 0.85),
    "fixture": Material((228, 228, 226), 0.8),
}

# floor finish per room type (render.room_kinds)
FLOOR_BY_KIND: dict[str, str] = {
    "bedroom": "floor_wood", "servant": "floor_wood", "study": "floor_wood",
    "living": "floor_tile", "dining": "floor_tile", "foyer": "floor_tile", "other": "floor_tile",
    "kitchen": "floor_kitchen", "toilet": "floor_wet", "utility": "floor_utility", "balcony": "floor_deck",
    "shaft": "floor_shaft",
}


def material(name: str) -> Material:
    return MATERIALS.get(name) or MATERIALS["fixture"]


def srgb_to_linear(c):
    c = np.asarray(c, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb8(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(s * 255.0 + 0.5, 0, 255).astype(np.uint8)
