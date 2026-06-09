"""ModelNet10 manifest utilities (random-sampling copy)."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


MODELNET10_CLASSES = (
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
)


@dataclass(frozen=True)
class ModelRecord:
    class_name: str
    model_id: str
    split: str
    data_path: str
    data_type: str = "mesh_off"

    def to_json(self):
        return {
            "class_name": self.class_name,
            "model_id": self.model_id,
            "split": self.split,
            "data_path": self.data_path,
            "data_type": self.data_type,
        }

    @classmethod
    def from_json(cls, item) -> "ModelRecord":
        return cls(
            class_name=item["class_name"],
            model_id=item["model_id"],
            split=item["split"],
            data_path=item["data_path"],
            data_type=item.get("data_type", "mesh_off"),
        )


def discover_classes(root: Path) -> List[str]:
    root = root.resolve()
    classes = []
    for class_name in MODELNET10_CLASSES:
        class_dir = root / class_name
        if (class_dir / "train").is_dir() or (class_dir / "test").is_dir():
            classes.append(class_name)
    return sorted(classes)


def _collect_off_paths(class_dir: Path, splits: Sequence[str]) -> List[Tuple[str, Path]]:
    collected: List[Tuple[str, Path]] = []
    for split_name in splits:
        split_dir = class_dir / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError("ModelNet10 split directory not found: {}".format(split_dir))
        for off_path in sorted(split_dir.glob("*.off")):
            collected.append((split_name, off_path))
    return collected


def iter_modelnet10_records(
    root: Path,
    split: str = "test",
    classes: Optional[Sequence[str]] = None,
    limit_per_class: Optional[int] = None,
    random_sample_per_class: bool = True,
    seed: Optional[int] = 42,
) -> Iterable[ModelRecord]:
    """
    Iterate ModelNet10 records.

    Differences from the original data.py copy:
    - Supports random per-class sampling when limit_per_class is set.
    - Sampling is reproducible with seed.
    """
    root = root.resolve()
    if split not in {"train", "test", "all"}:
        raise ValueError("split must be one of: train, test, all")

    class_names = sorted(classes) if classes else discover_classes(root)
    unknown_classes = sorted(set(class_names) - set(MODELNET10_CLASSES))
    if unknown_classes:
        raise ValueError(
            "Unknown ModelNet10 class name(s): {}".format(", ".join(unknown_classes))
        )

    splits = ("train", "test") if split == "all" else (split,)
    rng = random.Random(seed)

    for class_name in class_names:
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError("ModelNet10 class directory not found: {}".format(class_dir))

        all_paths = _collect_off_paths(class_dir, splits)

        if limit_per_class is not None:
            k = min(limit_per_class, len(all_paths))
            if random_sample_per_class:
                selected = rng.sample(all_paths, k=k)
            else:
                selected = all_paths[:k]
        else:
            selected = all_paths

        for split_name, off_path in selected:
            yield ModelRecord(
                class_name=class_name,
                model_id=off_path.stem,
                split=split_name,
                data_path=off_path.relative_to(root).as_posix(),
            )


def write_manifest(records: Sequence[ModelRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), sort_keys=True) + "\n")


def load_manifest(path: Path) -> List[ModelRecord]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(ModelRecord.from_json(json.loads(line)))
    return records


def resolve_record_path(record: ModelRecord, dataset_root: Optional[Path] = None) -> Path:
    data_path = Path(record.data_path)
    if data_path.is_absolute():
        return data_path
    if dataset_root is None:
        raise ValueError(
            "Record data_path is relative; pass dataset_root to locate the ModelNet10 files."
        )
    return Path(dataset_root) / data_path
