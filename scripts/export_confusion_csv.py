"""
export_confusion_csv.py
=======================
Read experiment result JSON file(s) and export confusion-matrix probabilities to CSV.

Definition:
- Rows: true class
- Columns: predicted class
- Cell(i, j): P(predicted=j | true=i)

Usage examples:
python scripts/export_confusion_csv.py
python scripts/export_confusion_csv.py results/qwen_a2_1perclass_budget5_3.json
python scripts/export_confusion_csv.py results/*.json
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def _default_classes() -> Tuple[str, ...]:
    # Keep this local so the script can run standalone without src imports.
    return (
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


def parse_args():
    p = argparse.ArgumentParser(description="Export confusion probabilities from result JSON to CSV.")
    p.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Result JSON files. If omitted, use results/*.json.",
    )
    p.add_argument(
        "--classes",
        nargs="+",
        default=list(_default_classes()),
        help="Class order for rows/columns (default: ModelNet10 10 classes).",
    )
    p.add_argument(
        "--decimals",
        type=int,
        default=6,
        help="Decimal places in CSV values.",
    )
    return p.parse_args()


def discover_input_files(inputs: Sequence[Path]) -> List[Path]:
    if inputs:
        files = [p for p in inputs if p.suffix.lower() == ".json" and p.exists()]
    else:
        files = sorted(Path("results").glob("*.json"))
    return sorted(set(files))


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def collect_groups(data: Dict) -> Dict[Tuple[str, str], List[Dict]]:
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for model_name, settings in data.items():
        if not isinstance(settings, dict):
            continue
        for setting, payload in settings.items():
            if not isinstance(payload, dict):
                continue
            episodes = payload.get("episodes", [])
            if isinstance(episodes, list):
                groups[(str(model_name), str(setting))] = episodes
    return groups


def probability_matrix(
    episodes: Sequence[Dict],
    classes: Sequence[str],
) -> List[List[float]]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    counts = [[0 for _ in range(n)] for _ in range(n)]
    row_totals = [0 for _ in range(n)]

    for ep in episodes:
        true_class = ep.get("true_class")
        pred_class = ep.get("predicted_class")
        if true_class not in class_to_idx:
            continue

        i = class_to_idx[true_class]
        row_totals[i] += 1

        if pred_class in class_to_idx:
            j = class_to_idx[pred_class]
            counts[i][j] += 1

    probs: List[List[float]] = []
    for i in range(n):
        if row_totals[i] == 0:
            probs.append([0.0 for _ in range(n)])
            continue
        probs.append([counts[i][j] / row_totals[i] for j in range(n)])
    return probs


def write_csv(output_path: Path, classes: Sequence[str], probs: Sequence[Sequence[float]], decimals: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_class", *classes])
        for i, cls in enumerate(classes):
            writer.writerow([cls, *[f"{probs[i][j]:.{decimals}f}" for j in range(len(classes))]])


def export_one_file(path: Path, classes: Sequence[str], decimals: int) -> List[Path]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    groups = collect_groups(data)
    if not groups:
        return []

    outputs: List[Path] = []
    if len(groups) == 1:
        (model_name, setting), episodes = next(iter(groups.items()))
        _ = (model_name, setting)  # Keep names for symmetry with multi-group branch.
        probs = probability_matrix(episodes, classes)
        out_path = path.with_suffix(".csv")
        write_csv(out_path, classes, probs, decimals)
        outputs.append(out_path)
        return outputs

    for (model_name, setting), episodes in groups.items():
        probs = probability_matrix(episodes, classes)
        suffix = f"__{_safe_name(model_name)}__{_safe_name(setting)}.csv"
        out_path = path.with_name(path.stem + suffix)
        write_csv(out_path, classes, probs, decimals)
        outputs.append(out_path)
    return outputs


def main() -> int:
    args = parse_args()
    files = discover_input_files(args.inputs)
    if not files:
        print("No JSON files found.")
        return 1

    all_outputs: List[Path] = []
    for path in files:
        try:
            outputs = export_one_file(path, args.classes, args.decimals)
        except Exception as exc:
            print(f"[ERROR] {path}: {exc}")
            continue

        if not outputs:
            print(f"[SKIP] {path}: no (model, setting, episodes) data found.")
            continue

        for out_path in outputs:
            print(f"[OK] {out_path}")
        all_outputs.extend(outputs)

    return 0 if all_outputs else 2


if __name__ == "__main__":
    raise SystemExit(main())
