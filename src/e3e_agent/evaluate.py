"""Evaluation utilities: aggregate EpisodeResult lists into summary tables."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .runner import EpisodeResult


# ─── Single-result serialization ──────────────────────────────────────────────

def result_to_dict(r: EpisodeResult) -> dict:
    return {
        "predicted_class": r.predicted_class,
        "true_class": r.true_class,
        "correct": r.correct,
        "n_photo": r.n_photo,
        "n_raycast": r.n_raycast,
        "n_tool_calls": r.n_photo + r.n_raycast,
        "budget_used": r.budget_used,
        "budget_initial": r.budget_initial,
        "error": r.error,
        "tool_calls": r.tool_calls,
        "llm_responses": r.llm_responses,
        "final_response": r.final_response,
        "interaction_trace": r.interaction_trace,
    }


# ─── Aggregate summary ────────────────────────────────────────────────────────

def summarize(results: Sequence[EpisodeResult]) -> dict:
    """Return aggregate metrics for a list of results."""
    n = len(results)
    if n == 0:
        return {"n": 0}

    n_correct = sum(1 for r in results if r.correct)
    n_photo_total = sum(r.n_photo for r in results)
    n_raycast_total = sum(r.n_raycast for r in results)
    n_calls_total = n_photo_total + n_raycast_total
    budget_used_total = sum(r.budget_used for r in results)
    n_error = sum(1 for r in results if r.error)

    return {
        "n": n,
        "accuracy": round(n_correct / n, 4),
        "n_correct": n_correct,
        "avg_tool_calls": round(n_calls_total / n, 3),
        "avg_photo_calls": round(n_photo_total / n, 3),
        "avg_raycast_calls": round(n_raycast_total / n, 3),
        "avg_budget_used": round(budget_used_total / n, 3),
        "n_error": n_error,
    }


def per_class_accuracy(results: Sequence[EpisodeResult]) -> Dict[str, dict]:
    """Return accuracy broken down by true class."""
    buckets: Dict[str, List[EpisodeResult]] = defaultdict(list)
    for r in results:
        buckets[r.true_class or "unknown"].append(r)
    return {cls: summarize(rs) for cls, rs in sorted(buckets.items())}


# ─── Multi-model / multi-setting report ───────────────────────────────────────

class ExperimentReport:
    """
    Accumulates episode results keyed by (model_name, setting) and
    produces summary tables.
    """

    def __init__(self):
        # {model_name: {setting: [EpisodeResult]}}
        self._data: Dict[str, Dict[str, List[EpisodeResult]]] = defaultdict(
            lambda: defaultdict(list)
        )

    def add(self, model_name: str, setting: str, result: EpisodeResult):
        self._data[model_name][setting].append(result)

    def summary_table(self) -> List[dict]:
        """Return a flat list of dicts, one row per (model, setting)."""
        rows = []
        for model, settings in sorted(self._data.items()):
            for setting, results in sorted(settings.items()):
                row = {"model": model, "setting": setting}
                row.update(summarize(results))
                rows.append(row)
        return rows

    def to_json(self) -> dict:
        """Full serializable report with per-episode detail."""
        out: dict = {}
        for model, settings in self._data.items():
            out[model] = {}
            for setting, results in settings.items():
                out[model][setting] = {
                    "summary": summarize(results),
                    "per_class": per_class_accuracy(results),
                    "episodes": [result_to_dict(r) for r in results],
                }
        return out

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "ExperimentReport":
        """Load a previously saved report (only summary data, no EpisodeResult objects)."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        report = cls()
        # Reconstruct lightweight EpisodeResult objects for re-summarization
        for model, settings in data.items():
            for setting, payload in settings.items():
                for ep in payload.get("episodes", []):
                    r = EpisodeResult(
                        predicted_class=ep.get("predicted_class", "unknown"),
                        true_class=ep.get("true_class"),
                        correct=ep.get("correct", False),
                        n_photo=ep.get("n_photo", 0),
                        n_raycast=ep.get("n_raycast", 0),
                        budget_used=ep.get("budget_used", 0.0),
                        budget_initial=ep.get("budget_initial", 0.0),
                        error=ep.get("error"),
                    )
                    report.add(model, setting, r)
        return report


def print_summary_table(rows: List[dict]) -> None:
    """Pretty-print the summary table to stdout."""
    if not rows:
        print("(no results)")
        return
    headers = ["model", "setting", "n", "accuracy", "avg_tool_calls",
               "avg_photo_calls", "avg_raycast_calls", "avg_budget_used"]
    col_w = {h: max(len(h), max(len(str(r.get(h, ""))) for r in rows)) + 2 for h in headers}
    header_line = "".join(h.ljust(col_w[h]) for h in headers)
    sep = "-" * len(header_line)
    print(sep)
    print(header_line)
    print(sep)
    for row in rows:
        print("".join(str(row.get(h, "")).ljust(col_w[h]) for h in headers))
    print(sep)
