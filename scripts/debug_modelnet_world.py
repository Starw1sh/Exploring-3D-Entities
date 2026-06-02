#!/usr/bin/env python3
"""Run per-class ModelNet10 world checks and write a debug report."""

import argparse
import json
from collections import OrderedDict
import os
from pathlib import Path
import sys

from PIL import Image, ImageStat

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from e3e_world.data import load_manifest
from e3e_world.world import ModelNetWorld


PHOTO_ANGLES = [(0, 20), (90, 20), (180, 20), (-90, 20)]
RAYCAST_ANGLES = [
    (0, 0),
    (90, 0),
    (180, 0),
    (-90, 0),
    (45, 30),
    (-180, -60),
    (0, -60),
    (90, 60),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None, help="ModelNet10 dataset root.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "debug_images")
    parser.add_argument("--report", type=Path, default=Path("outputs") / "modelnet_debug_report.json")
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = args.root or _env_dataset_root()
    records = load_manifest(args.manifest)
    if not records:
        print("error: manifest is empty", file=sys.stderr)
        return 1

    first_by_class = OrderedDict()
    for record in records:
        first_by_class.setdefault(record.class_name, record)

    report = {"classes": {}, "ok": True}
    for class_name, record in first_by_class.items():
        class_dir = args.output_dir / class_name
        world = ModelNetWorld.from_record(
            record,
            dataset_root=dataset_root,
            image_dir=class_dir,
            image_size=args.image_size,
        )

        photos = [world.photo(azimuth, elevation) for azimuth, elevation in PHOTO_ANGLES]
        rays = [world.raycast(azimuth, elevation) for azimuth, elevation in RAYCAST_ANGLES]
        photo_checks = [_check_image(Path(item["image_path"])) for item in photos]
        class_ok = all(item["nonblank"] for item in photo_checks) and any(item["hit"] for item in rays)
        report["ok"] = bool(report["ok"] and class_ok)
        report["classes"][class_name] = {
            "metadata": world.private_metadata(),
            "photos": photos,
            "photo_checks": photo_checks,
            "raycasts": rays,
            "ok": class_ok,
        }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    print(json.dumps({"ok": report["ok"], "classes": list(report["classes"].keys())}, indent=2))
    return 0 if report["ok"] else 1


def _check_image(path: Path):
    image = Image.open(path)
    stat = ImageStat.Stat(image)
    extrema = stat.extrema
    ranges = [hi - lo for lo, hi in extrema]
    return {
        "image_path": str(path),
        "size": list(image.size),
        "mean": [round(float(x), 3) for x in stat.mean],
        "channel_ranges": [int(x) for x in ranges],
        "nonblank": any(value > 8 for value in ranges),
    }


def _env_dataset_root():
    value = os.environ.get("MODELNET10_ROOT")
    return Path(value) if value else None


if __name__ == "__main__":
    raise SystemExit(main())
