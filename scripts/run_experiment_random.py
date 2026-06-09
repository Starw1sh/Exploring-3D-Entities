"""
run_experiment_random.py
========================
Entry point for running the E3E 3D exploration experiment.

This is a non-invasive copy of scripts/run_experiment.py.
Differences:
- Uses random per-class sampling from e3e_world.data_random
- Adds --seed for reproducible sampling
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure project source is importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tqdm import tqdm

from e3e_world.data_random import iter_modelnet10_records, MODELNET10_CLASSES
from e3e_world.world import ModelNetWorld
from e3e_agent.llm_client import build_client
from e3e_agent.prompt import PromptBuilder
from e3e_agent.runner import EpisodeRunner
from e3e_agent.evaluate import ExperimentReport, print_summary_table

# Tool budget per setting
from e3e_world.tools import ExplorationEpisode

logger = logging.getLogger(__name__)


# API key resolution
_PROVIDER_ENV = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def get_api_key(provider: str) -> str:
    env_var = _PROVIDER_ENV.get(provider)
    if not env_var:
        raise ValueError(f"Unknown provider: {provider}")
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise EnvironmentError(
            f"Environment variable {env_var} is not set. "
            f"Set it before running the experiment."
        )
    return key


def parse_args():
    parser = argparse.ArgumentParser(description="Run E3E 3D exploration experiment (random sampling copy).")
    parser.add_argument("--dataset", required=True, type=Path,
                        help="Path to the ModelNet10 dataset root.")
    parser.add_argument("--models", nargs="+",
                        default=["gpt-5.5", "deepseek-v4-pro", "claude-opus-4.8"],
                        help="Model names to evaluate.")
    parser.add_argument("--settings", nargs="+", default=["A0", "A1", "A2", "A3"],
                        choices=["A0", "A1", "A2", "A3"],
                        help="Experiment settings to run.")
    parser.add_argument("--classes", nargs="+", default=list(MODELNET10_CLASSES),
                        help="Subset of ModelNet10 classes to evaluate (default: all).")
    parser.add_argument("--samples-per-class", type=int, default=5,
                        help="Number of test samples per class.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible per-class sampling.")
    parser.add_argument("--budget", type=float, default=10.0,
                        help="Tool budget per episode.")
    parser.add_argument("--image-dir", type=Path, default=Path("outputs/images"),
                        help="Directory to save rendered images.")
    parser.add_argument("--image-size", type=int, default=256,
                        help="Rendered image resolution (square).")
    parser.add_argument("--output", type=Path, default=Path("results/experiment_random.json"),
                        help="Path to save the results JSON.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Loading dataset from %s", args.dataset)
    records = list(
        iter_modelnet10_records(
            root=args.dataset,
            split="test",
            classes=args.classes,
            limit_per_class=args.samples_per_class,
            random_sample_per_class=True,
            seed=args.seed,
        )
    )
    logger.info("Loaded %d records across %d classes.", len(records), len(set(r.class_name for r in records)))

    report = ExperimentReport()
    builder = PromptBuilder()

    for model_name in args.models:
        logger.info("=== Model: %s ===", model_name)
        try:
            from e3e_agent.llm_client import get_model_spec
            spec = get_model_spec(model_name)
            api_key = get_api_key(spec.provider)
            client = build_client(model_name, api_key)
        except Exception as exc:
            logger.error("Failed to build client for %s: %s", model_name, exc)
            continue

        runner = EpisodeRunner(client=client, builder=builder)

        for setting in args.settings:
            logger.info("  Setting: %s", setting)
            pbar = tqdm(records, desc=f"{model_name}/{setting}", unit="sample")

            for record in pbar:
                try:
                    world = ModelNetWorld.from_record(
                        record,
                        dataset_root=args.dataset,
                        image_dir=args.image_dir / model_name / setting,
                        image_size=args.image_size,
                    )
                    episode = ExplorationEpisode(
                        world=world,
                        setting=setting,
                        budget=args.budget,
                    )
                    result = runner.run(episode)
                    report.add(model_name, setting, result)

                    status = "✓" if result.correct else "✗"
                    pbar.set_postfix(
                        last=f"{status} {record.class_name}→{result.predicted_class}",
                        photo=result.n_photo,
                        ray=result.n_raycast,
                    )
                    logger.debug(
                        "  [%s] %s/%s → predicted=%s correct=%s",
                        setting, record.class_name, record.model_id,
                        result.predicted_class, result.correct,
                    )
                except Exception as exc:
                    logger.error(
                        "Error on %s/%s: %s", record.class_name, record.model_id, exc,
                        exc_info=True,
                    )

    report.save(args.output)
    logger.info("Results saved to %s", args.output)

    table = report.summary_table()
    print("\n=== Experiment Summary ===")
    print_summary_table(table)


if __name__ == "__main__":
    main()
