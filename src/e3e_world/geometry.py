"""ModelNet10 OFF mesh loading and normalization."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class SurfaceMesh:
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray
    source_path: Optional[str] = None
    bbox_center: Optional[np.ndarray] = None
    scale: float = 1.0

    @classmethod
    def from_file(cls, path: Path, data_type: str = "mesh_off") -> "SurfaceMesh":
        if data_type != "mesh_off":
            raise ValueError("ModelNet10 backend only supports mesh_off data.")
        return cls.from_off(path)

    @classmethod
    def from_off(cls, path: Path) -> "SurfaceMesh":
        vertices, faces = read_off(path)
        return cls(
            vertices=vertices,
            faces=faces,
            face_normals=compute_face_normals(vertices, faces),
            source_path=str(path),
        ).normalized()

    def normalized(self) -> "SurfaceMesh":
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)

        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        center = (bbox_min + bbox_max) * 0.5
        extent = bbox_max - bbox_min
        max_extent = float(np.max(extent))
        if max_extent <= 0.0:
            raise ValueError("Mesh has zero extent: {}".format(self.source_path))

        scale = 2.0 / max_extent
        normalized_vertices = (vertices - center) * scale
        return SurfaceMesh(
            vertices=normalized_vertices,
            faces=faces,
            face_normals=compute_face_normals(normalized_vertices, faces),
            source_path=self.source_path,
            bbox_center=center,
            scale=scale,
        )

    @property
    def bounds(self) -> np.ndarray:
        return np.stack([self.vertices.min(axis=0), self.vertices.max(axis=0)], axis=0)


def load_surface(path: Path, data_type: str = "mesh_off") -> SurfaceMesh:
    return SurfaceMesh.from_file(path, data_type)


def read_off(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read an OFF file and triangulate polygon faces with a fan."""

    tokens = _read_off_tokens(path)
    if not tokens:
        raise ValueError("Empty OFF file: {}".format(path))

    header = tokens[0]
    cursor = 1
    if header == "OFF":
        pass
    elif header.startswith("OFF") and len(header) > 3:
        # Some OFF files place counts on the same line, e.g. OFF8 6 12.
        tokens = ["OFF", header[3:]] + tokens[1:]
    else:
        raise ValueError("Expected OFF header in {}".format(path))

    if len(tokens) < cursor + 3:
        raise ValueError("Missing OFF counts in {}".format(path))

    vertex_count = int(tokens[cursor])
    face_count = int(tokens[cursor + 1])
    cursor += 3  # skip edge count as well

    vertex_values = vertex_count * 3
    if len(tokens) < cursor + vertex_values:
        raise ValueError("OFF file has fewer vertices than declared: {}".format(path))

    vertices = np.asarray(tokens[cursor : cursor + vertex_values], dtype=np.float64).reshape(
        vertex_count, 3
    )
    cursor += vertex_values

    triangles: List[List[int]] = []
    for _ in range(face_count):
        if cursor >= len(tokens):
            raise ValueError("OFF file has fewer faces than declared: {}".format(path))
        n = int(tokens[cursor])
        cursor += 1
        if n < 3:
            cursor += n
            continue
        indices = [int(x) for x in tokens[cursor : cursor + n]]
        cursor += n
        for i in range(1, n - 1):
            triangles.append([indices[0], indices[i], indices[i + 1]])

    faces = np.asarray(triangles, dtype=np.int64)
    if vertices.size == 0 or faces.size == 0:
        raise ValueError("OFF file has no usable vertices or faces: {}".format(path))
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("OFF face index out of bounds: {}".format(path))
    return vertices, faces


def _read_off_tokens(path: Path) -> List[str]:
    tokens: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            tokens.extend(line.split())
    return tokens


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return values / norms


def compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return normalize_rows(normals)

