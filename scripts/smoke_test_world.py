#!/usr/bin/env python3
"""Render a few photos and run a few raycasts for one manifest record."""

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from e3e_world.data import load_manifest
from e3e_world.world import ModelNetWorld


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None, help="ModelNet10 dataset root.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "images")
    parser.add_argument("--class-name", default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--history-output", type=Path, default=Path("outputs") / "smoke_history.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = args.root or _env_dataset_root()
    records = load_manifest(args.manifest)
    if args.class_name:
        records = [record for record in records if record.class_name == args.class_name]
    if not records:
        print("error: no matching records", file=sys.stderr)
        return 1
    if args.index < 0 or args.index >= len(records):
        print("error: index out of range", file=sys.stderr)
        return 1

    record = records[args.index]
    world = ModelNetWorld.from_record(
        record,
        dataset_root=dataset_root,
        image_dir=args.output_dir,
        image_size=args.image_size,
    )

    observations = []
    for azimuth, elevation in [(0, 20), (90, 20), (180, 20)]:
        observations.append(world.photo(azimuth, elevation))
    for azimuth, elevation in [(0, 0), (90, 0), (45, 30)]:
        observations.append(world.raycast(azimuth, elevation))

    history = {
        "private_metadata": world.private_metadata(),
        "observations": observations,
    }
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    with args.history_output.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, sort_keys=True)

    print(json.dumps(history, indent=2, sort_keys=True))
    return 0


def _env_dataset_root():
    value = os.environ.get("MODELNET10_ROOT")
    return Path(value) if value else None


if __name__ == "__main__":
    raise SystemExit(main())
