import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from e3e_world.camera import center_ray, spherical_origin
from e3e_world.data import ModelRecord, iter_modelnet10_records
from e3e_world.geometry import SurfaceMesh, read_off
from e3e_world.tools import ExplorationEpisode
from e3e_world.world import ModelNetWorld


class CameraTests(unittest.TestCase):
    def test_spherical_origin_convention(self):
        self.assertTrue(np.allclose(spherical_origin(0, 0, 2.5), [2.5, 0.0, 0.0]))
        self.assertTrue(np.allclose(spherical_origin(90, 0, 2.5), [0.0, 2.5, 0.0], atol=1e-8))
        self.assertGreater(spherical_origin(0, 30, 2.5)[2], 0.0)

    def test_center_ray_points_to_origin(self):
        origin, direction = center_ray(0, 0, 2.5)
        self.assertTrue(np.allclose(origin, [2.5, 0.0, 0.0]))
        self.assertTrue(np.allclose(direction, [-1.0, -0.0, -0.0]))


class GeometryTests(unittest.TestCase):
    def test_read_off_triangulates_quads(self):
        with tempfile.TemporaryDirectory() as tmp:
            off_path = Path(tmp) / "cube.off"
            _write_cube_off(off_path)

            vertices, faces = read_off(off_path)
            self.assertEqual(vertices.shape, (8, 3))
            self.assertEqual(faces.shape, (12, 3))

    def test_surface_mesh_normalizes_to_unit_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            off_path = Path(tmp) / "cube.off"
            _write_cube_off(off_path, scale=3.0)

            surface = SurfaceMesh.from_off(off_path)
            bounds = surface.bounds
            self.assertTrue(np.allclose(bounds[0], [-1.0, -1.0, -1.0]))
            self.assertTrue(np.allclose(bounds[1], [1.0, 1.0, 1.0]))


class WorldTests(unittest.TestCase):
    def test_mesh_raycast_and_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            off_path = Path(tmp) / "cube.off"
            _write_cube_off(off_path)

            surface = SurfaceMesh.from_off(off_path)
            world = ModelNetWorld(surface=surface, image_dir=Path(tmp))

            hit = world.raycast(0, 0)
            self.assertTrue(hit["hit"])
            self.assertAlmostEqual(hit["distance"], 1.5, places=6)
            self.assertTrue(np.allclose(hit["point"], [1.0, 0.0, 0.0], atol=1e-6))

            photo = world.photo(45, 20)
            self.assertTrue(Path(photo["image_path"]).exists())

    def test_from_record_resolves_relative_path_with_dataset_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ModelNet10"
            off_path = root / "chair" / "test" / "chair_0001.off"
            off_path.parent.mkdir(parents=True)
            _write_cube_off(off_path)

            record = ModelRecord(
                class_name="chair",
                model_id="chair_0001",
                split="test",
                data_path="chair/test/chair_0001.off",
            )
            world = ModelNetWorld.from_record(record, dataset_root=root, image_dir=Path(tmp) / "images")

            self.assertTrue(world.raycast(0, 0)["hit"])


class EpisodeTests(unittest.TestCase):
    def test_budget_check_happens_before_photo_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            off_path = Path(tmp) / "cube.off"
            image_dir = Path(tmp) / "images"
            _write_cube_off(off_path)

            surface = SurfaceMesh.from_off(off_path)
            world = ModelNetWorld(surface=surface, image_dir=image_dir)
            episode = ExplorationEpisode(world, setting="A1", budget=0.0)

            with self.assertRaises(ValueError):
                episode.call_tool("photo", {"azimuth_deg": 0, "elevation_deg": 20})

            self.assertEqual(list(image_dir.glob("*.png")), [])
            self.assertEqual(episode.history, [])
            self.assertEqual(episode.remaining_budget, 0.0)


class DataTests(unittest.TestCase):
    def test_iter_modelnet10_records_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            off_path = root / "chair" / "test" / "chair_0001.off"
            off_path.parent.mkdir(parents=True)
            _write_cube_off(off_path)

            records = list(iter_modelnet10_records(root=root, split="test"))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].class_name, "chair")
            self.assertEqual(records[0].split, "test")
            self.assertEqual(records[0].data_type, "mesh_off")
            self.assertEqual(records[0].model_id, "chair_0001")
            self.assertEqual(records[0].data_path, "chair/test/chair_0001.off")
            self.assertFalse(Path(records[0].data_path).is_absolute())

    def test_iter_modelnet10_records_rejects_unknown_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            off_path = root / "airplane" / "test" / "airplane_0001.off"
            off_path.parent.mkdir(parents=True)
            _write_cube_off(off_path)

            with self.assertRaises(ValueError):
                list(iter_modelnet10_records(root=root, split="test", classes=["airplane"]))


def _write_cube_off(path: Path, scale: float = 1.0) -> None:
    vertices = [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ]
    faces = [
        (4, 0, 1, 2, 3),
        (4, 4, 7, 6, 5),
        (4, 0, 4, 5, 1),
        (4, 1, 5, 6, 2),
        (4, 2, 6, 7, 3),
        (4, 3, 7, 4, 0),
    ]
    lines = ["OFF", "8 6 0"]
    lines.extend("{} {} {}".format(x * scale, y * scale, z * scale) for x, y, z in vertices)
    lines.extend(" ".join(str(value) for value in face) for face in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
