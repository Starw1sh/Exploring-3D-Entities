"""
average_confusion_csv.py
========================
Read confusion-matrix CSV files, compute element-wise sum and mean, and save both.

Default input set:
  results/qwen_a2_1perclass_budget5_1.csv
  results/qwen_a2_1perclass_budget5_2.csv
  results/qwen_a2_1perclass_budget5_3.csv
  results/qwen_a2_1perclass_budget5_4.csv
  results/qwen_a2_1perclass_budget5_5.csv

Usage:
  python scripts/average_confusion_csv.py
  python scripts/average_confusion_csv.py --inputs results/a.csv results/b.csv
"""

import argparse
import csv
from pathlib import Path
from typing import List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Element-wise sum and mean for confusion-matrix CSV files."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[
            Path("results/qwen_a2_1perclass_budget5_1.csv"),
            Path("results/qwen_a2_1perclass_budget5_2.csv"),
            Path("results/qwen_a2_1perclass_budget5_3.csv"),
            Path("results/qwen_a2_1perclass_budget5_4.csv"),
            Path("results/qwen_a2_1perclass_budget5_5.csv"),
        ],
        help="Input confusion CSV files.",
    )
    parser.add_argument(
        "--sum-output",
        type=Path,
        default=Path("results/qwen_a2_1perclass_budget5_sum.csv"),
        help="Output CSV path for element-wise sum.",
    )
    parser.add_argument(
        "--mean-output",
        type=Path,
        default=Path("results/qwen_a2_1perclass_budget5_mean.csv"),
        help="Output CSV path for element-wise mean.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=6,
        help="Decimal places for output values.",
    )
    return parser.parse_args()


def read_confusion_csv(path: Path) -> Tuple[List[str], List[str], List[List[float]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows or len(rows) < 2:
        raise ValueError(f"Invalid CSV (empty or missing data): {path}")

    header = rows[0]
    if len(header) < 2 or header[0] != "true_class":
        raise ValueError(f"Invalid CSV header in {path}: expected first column true_class")

    pred_classes = header[1:]
    true_classes: List[str] = []
    matrix: List[List[float]] = []

    for r in rows[1:]:
        if len(r) != len(header):
            raise ValueError(f"Row length mismatch in {path}: {r}")
        true_classes.append(r[0])
        matrix.append([float(x) for x in r[1:]])

    return true_classes, pred_classes, matrix


def validate_shapes(
    base_true: Sequence[str],
    base_pred: Sequence[str],
    true_classes: Sequence[str],
    pred_classes: Sequence[str],
    path: Path,
) -> None:
    if list(base_true) != list(true_classes):
        raise ValueError(f"Row labels (true classes) mismatch in {path}")
    if list(base_pred) != list(pred_classes):
        raise ValueError(f"Column labels (pred classes) mismatch in {path}")


def write_confusion_csv(
    path: Path,
    true_classes: Sequence[str],
    pred_classes: Sequence[str],
    matrix: Sequence[Sequence[float]],
    decimals: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_class", *pred_classes])
        for cls, row in zip(true_classes, matrix):
            writer.writerow([cls, *[f"{v:.{decimals}f}" for v in row]])


def main() -> int:
    args = parse_args()
    input_paths = [Path(p) for p in args.inputs]

    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")

    base_true, base_pred, base_matrix = read_confusion_csv(input_paths[0])
    n_rows = len(base_matrix)
    n_cols = len(base_matrix[0]) if n_rows > 0 else 0

    sum_matrix = [[0.0 for _ in range(n_cols)] for _ in range(n_rows)]

    for idx, p in enumerate(input_paths):
        true_classes, pred_classes, matrix = read_confusion_csv(p)
        validate_shapes(base_true, base_pred, true_classes, pred_classes, p)

        for i in range(n_rows):
            for j in range(n_cols):
                sum_matrix[i][j] += matrix[i][j]

    count = float(len(input_paths))
    mean_matrix = [[sum_matrix[i][j] / count for j in range(n_cols)] for i in range(n_rows)]

    write_confusion_csv(args.sum_output, base_true, base_pred, sum_matrix, args.decimals)
    write_confusion_csv(args.mean_output, base_true, base_pred, mean_matrix, args.decimals)

    print(f"Wrote sum CSV: {args.sum_output}")
    print(f"Wrote mean CSV: {args.mean_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
