"""Simple CPU mesh photo renderer."""

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw

from .camera import camera_frame
from .geometry import SurfaceMesh


def render_mesh_photo(
    surface: SurfaceMesh,
    origin: np.ndarray,
    output_path: Path,
    image_size: int = 256,
    half_width: float = 1.18,
    background: Tuple[int, int, int] = (248, 248, 246),
) -> None:
    """Render a mesh with a simple orthographic painter's algorithm."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    forward, right, up = camera_frame(origin)

    vertices = surface.vertices
    faces = surface.faces
    normals = surface.face_normals

    x = vertices @ right
    y = vertices @ up
    depth = (vertices - origin) @ forward

    sx = (x + half_width) / (2.0 * half_width) * (image_size - 1)
    sy = (1.0 - (y + half_width) / (2.0 * half_width)) * (image_size - 1)

    face_depth = depth[faces].mean(axis=1)
    view_to_camera = -forward
    facing = normals @ view_to_camera
    top = np.maximum(0.0, normals[:, 2])
    shade = np.clip(0.28 + 0.58 * np.abs(facing) + 0.14 * top, 0.0, 1.0)
    base = np.array([84.0, 115.0, 150.0])

    image = Image.new("RGB", (image_size, image_size), background)
    draw = ImageDraw.Draw(image)

    # Larger depth is farther from the camera; draw far faces first.
    order = np.argsort(face_depth)[::-1]
    for face_idx in order:
        face = faces[face_idx]
        coords = [(float(sx[i]), float(sy[i])) for i in face]
        if _polygon_outside_image(coords, image_size):
            continue

        color = tuple(np.clip(base * shade[face_idx] + 26.0, 0, 255).astype(np.uint8).tolist())
        draw.polygon(coords, fill=color)

    image.save(str(output_path))


def _polygon_outside_image(coords, image_size: int) -> bool:
    xs = [xy[0] for xy in coords]
    ys = [xy[1] for xy in coords]
    return (
        max(xs) < 0
        or min(xs) >= image_size
        or max(ys) < 0
        or min(ys) >= image_size
    )

