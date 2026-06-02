"""Agent-facing ModelNet10 world with photo and raycast tools."""

import itertools
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .camera import center_ray, spherical_origin, validate_angles
from .data import ModelRecord, resolve_record_path
from .geometry import SurfaceMesh, load_surface
from .render import render_mesh_photo


def _round_vector(vector: np.ndarray, decimals: int = 6):
    return [round(float(x), decimals) for x in vector.tolist()]


class ModelNetWorld:
    """A single hidden ModelNet10 object in a normalized 3D world."""

    def __init__(
        self,
        surface: SurfaceMesh,
        radius: float = 2.5,
        image_dir: Path = None,
        image_size: int = 256,
        class_name: Optional[str] = None,
        model_id: Optional[str] = None,
        split: Optional[str] = None,
    ) -> None:
        self.surface = surface
        self.radius = float(radius)
        self.image_dir = Path(image_dir or "outputs/images")
        self.image_size = int(image_size)
        self.class_name = class_name
        self.model_id = model_id
        self.split = split
        self._photo_counter = itertools.count()

    @classmethod
    def from_record(
        cls,
        record: ModelRecord,
        dataset_root: Path = None,
        radius: float = 2.5,
        image_dir: Path = None,
        image_size: int = 256,
    ) -> "ModelNetWorld":
        surface = load_surface(resolve_record_path(record, dataset_root), record.data_type)
        return cls(
            surface=surface,
            radius=radius,
            image_dir=image_dir,
            image_size=image_size,
            class_name=record.class_name,
            model_id=record.model_id,
            split=record.split,
        )

    def private_metadata(self) -> Dict[str, Optional[str]]:
        """Metadata for evaluation code. Do not expose this to agents."""

        return {
            "class_name": self.class_name,
            "model_id": self.model_id,
            "split": self.split,
            "source_path": self.surface.source_path,
            "surface_type": "mesh_off",
        }

    def raycast(self, azimuth_deg: float, elevation_deg: float, cost: float = 0.1) -> Dict:
        azimuth_deg, elevation_deg = validate_angles(azimuth_deg, elevation_deg)
        origin, direction = center_ray(azimuth_deg, elevation_deg, self.radius)
        hit = self._raycast_mesh(origin, direction)

        result = {
            "type": "raycast",
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "radius": self.radius,
            "origin": _round_vector(origin),
            "direction": _round_vector(direction),
            "hit": hit is not None,
            "distance": None,
            "point": None,
            "normal": None,
            "cost": float(cost),
        }

        if hit is not None:
            point, normal, distance = hit
            result.update(
                {
                    "distance": round(float(distance), 6),
                    "point": _round_vector(point),
                    "normal": _round_vector(normal),
                }
            )
        return result

    def photo(
        self,
        azimuth_deg: float,
        elevation_deg: float,
        cost: float = 1.0,
        image_name: Optional[str] = None,
    ) -> Dict:
        azimuth_deg, elevation_deg = validate_angles(azimuth_deg, elevation_deg)
        origin = spherical_origin(azimuth_deg, elevation_deg, self.radius)

        if image_name is None:
            prefix = self.model_id or "sample"
            image_name = "{}_photo_{:04d}_az{:+04.0f}_el{:+04.0f}.png".format(
                prefix,
                next(self._photo_counter),
                azimuth_deg,
                elevation_deg,
            )

        output_path = self.image_dir / image_name
        render_mesh_photo(
            self.surface,
            origin=origin,
            output_path=output_path,
            image_size=self.image_size,
        )

        return {
            "type": "photo",
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "radius": self.radius,
            "image_path": str(output_path),
            "cost": float(cost),
        }

    def _raycast_mesh(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
    ):
        vertices = self.surface.vertices
        faces = self.surface.faces
        normals = self.surface.face_normals
        triangles = vertices[faces]

        v0 = triangles[:, 0]
        edge1 = triangles[:, 1] - v0
        edge2 = triangles[:, 2] - v0
        pvec = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
        det = np.einsum("ij,ij->i", edge1, pvec)

        eps = 1e-9
        valid = np.abs(det) > eps
        if not np.any(valid):
            return None

        inv_det = np.zeros_like(det)
        inv_det[valid] = 1.0 / det[valid]
        tvec = origin - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        qvec = np.cross(tvec, edge1)
        v = np.einsum("j,ij->i", direction, qvec) * inv_det
        t = np.einsum("ij,ij->i", edge2, qvec) * inv_det

        hits = valid & (u >= -eps) & (v >= -eps) & ((u + v) <= 1.0 + eps) & (t > eps)
        if not np.any(hits):
            return None

        hit_indices = np.where(hits)[0]
        best_idx = int(hit_indices[np.argmin(t[hit_indices])])
        distance = float(t[best_idx])
        point = origin + distance * direction
        normal = normals[best_idx]
        if float(np.dot(normal, direction)) > 0.0:
            normal = -normal
        return point, normal, distance
