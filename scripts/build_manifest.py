#!/usr/bin/env python3
"""Build a JSONL manifest for ModelNet10 OFF meshes."""

import argparse
from collections import Counter
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from e3e_world.data import iter_modelnet10_records, write_manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="ModelNet10 dataset root.")
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--class-name", action="append", default=None)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = list(
        iter_modelnet10_records(
            root=args.root,
            split=args.split,
            classes=args.class_name,
            limit_per_class=args.limit_per_class,
        )
    )
    if not records:
        print("error: no records found", file=sys.stderr)
        return 1

    write_manifest(records, args.output)
    counts = Counter((record.class_name, record.split) for record in records)
    print("wrote {} records to {}".format(len(records), args.output))
    for class_name, split in sorted(counts):
        print("{}/{}: {}".format(class_name, split, counts[(class_name, split)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

