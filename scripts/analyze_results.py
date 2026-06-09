"""
analyze_results.py
==================
Load a saved experiment JSON and produce summary tables and charts.

Usage
-----
python scripts/analyze_results.py results/experiment.json
python scripts/analyze_results.py results/experiment.json --plot --out results/figures
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from e3e_agent.evaluate import ExperimentReport, print_summary_table


def parse_args():
    p = argparse.ArgumentParser(description="Analyze E3E experiment results.")
    p.add_argument("results", type=Path, help="Path to experiment results JSON.")
    p.add_argument("--plot", action="store_true", help="Generate matplotlib charts.")
    p.add_argument("--out", type=Path, default=Path("results/figures"),
                   help="Output directory for figures.")
    return p.parse_args()


def plot_results(rows: list, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping plots. pip install matplotlib")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    models = sorted({r["model"] for r in rows})
    settings = sorted({r["setting"] for r in rows})
    colors = plt.cm.tab10.colors

    # ── Accuracy bar chart ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(settings))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        accs = []
        for setting in settings:
            match = [r for r in rows if r["model"] == model and r["setting"] == setting]
            accs.append(match[0]["accuracy"] if match else 0.0)
        ax.bar(x + i * width, accs, width, label=model, color=colors[i % len(colors)])
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(settings)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classification Accuracy by Model and Setting")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'accuracy.png'}")

    # ── Tool usage bar chart ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, label in [
        (axes[0], "avg_photo_calls", "Avg Photo Calls"),
        (axes[1], "avg_raycast_calls", "Avg Raycast Calls"),
    ]:
        for i, model in enumerate(models):
            vals = []
            for setting in settings:
                match = [r for r in rows if r["model"] == model and r["setting"] == setting]
                vals.append(match[0].get(metric, 0.0) if match else 0.0)
            ax.bar(x + i * width, vals, width, label=model, color=colors[i % len(colors)])
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(settings)
        ax.set_ylabel(label)
        ax.set_title(label + " by Model and Setting")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "tool_usage.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'tool_usage.png'}")


def main():
    args = parse_args()
    if not args.results.exists():
        print(f"File not found: {args.results}")
        sys.exit(1)

    report = ExperimentReport.load(args.results)
    rows = report.summary_table()

    print(f"\n=== Results from {args.results} ===")
    print_summary_table(rows)

    if args.plot:
        plot_results(rows, args.out)


if __name__ == "__main__":
    main()
