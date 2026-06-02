"""Spherical camera and ray geometry."""

import math
from typing import Tuple

import numpy as np


MIN_ELEVATION_DEG = -75.0
MAX_ELEVATION_DEG = 75.0


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / norm


def validate_angles(azimuth_deg: float, elevation_deg: float) -> Tuple[float, float]:
    azimuth = float(azimuth_deg)
    elevation = float(elevation_deg)
    if not -180.0 <= azimuth <= 180.0:
        raise ValueError("azimuth_deg must be in [-180, 180].")
    if not MIN_ELEVATION_DEG <= elevation <= MAX_ELEVATION_DEG:
        raise ValueError("elevation_deg must be in [-75, 75].")
    return azimuth, elevation


def spherical_origin(
    azimuth_deg: float,
    elevation_deg: float,
    radius: float,
) -> np.ndarray:
    """Return a point on the camera sphere.

    Coordinate convention:
    - azimuth 0 views from +x
    - azimuth 90 views from +y
    - positive elevation views from +z
    """

    azimuth, elevation = validate_angles(azimuth_deg, elevation_deg)
    azimuth_rad = math.radians(azimuth)
    elevation_rad = math.radians(elevation)

    return np.array(
        [
            radius * math.cos(elevation_rad) * math.cos(azimuth_rad),
            radius * math.cos(elevation_rad) * math.sin(azimuth_rad),
            radius * math.sin(elevation_rad),
        ],
        dtype=np.float64,
    )


def camera_frame(
    origin: np.ndarray,
    target: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return forward, right, and up vectors for a camera looking at target."""

    if target is None:
        target = np.zeros(3, dtype=np.float64)

    forward = normalize_vector(target - origin)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)

    if np.linalg.norm(right) < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)

    right = normalize_vector(right)
    up = normalize_vector(np.cross(right, forward))
    return forward, right, up


def center_ray(
    azimuth_deg: float,
    elevation_deg: float,
    radius: float,
) -> Tuple[np.ndarray, np.ndarray]:
    origin = spherical_origin(azimuth_deg, elevation_deg, radius)
    direction = normalize_vector(-origin)
    return origin, direction

