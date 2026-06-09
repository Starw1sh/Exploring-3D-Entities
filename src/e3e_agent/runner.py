"""EpisodeRunner: drives a single exploration episode using an LLM agent."""

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from e3e_world.tools import ExplorationEpisode, TOOL_COSTS
from .llm_client import LLMClient
from .prompt import PromptBuilder

logger = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    """All information produced by one episode."""
    predicted_class: str
    true_class: Optional[str]
    correct: bool

    # Per-step tool call log
    tool_calls: List[Dict] = field(default_factory=list)  # [{tool, args, obs}]

    # Aggregate counters
    n_photo: int = 0
    n_raycast: int = 0
    budget_used: float = 0.0
    budget_initial: float = 0.0

    # Raw LLM outputs for debugging
    llm_responses: List[dict] = field(default_factory=list)

    # Per-step interaction trace: each entry stores one LLM response and
    # the corresponding tool execution result (or finish/failure metadata).
    interaction_trace: List[Dict] = field(default_factory=list)

    # Final judgment response (may differ from last action response)
    final_response: Optional[dict] = None

    # Any error that occurred
    error: Optional[str] = None


class EpisodeRunner:
    """
    Runs one exploration episode: repeatedly prompts the LLM to pick an action,
    executes it via ExplorationEpisode, and loops until the agent calls 'finish'
    or the budget is exhausted.
    """

    def __init__(
        self,
        client: LLMClient,
        builder: Optional[PromptBuilder] = None,
    ):
        self.client = client
        self.builder = builder or PromptBuilder()

    def run(self, episode: ExplorationEpisode) -> EpisodeResult:
        """Execute the episode and return an EpisodeResult."""
        budget_initial = episode.remaining_budget
        result = EpisodeResult(
            predicted_class="unknown",
            true_class=episode.world.class_name,
            correct=False,
            budget_initial=budget_initial,
        )

        # ── A0: no tools, single-shot judgment ──────────────────────────────
        if episode.setting == "A0":
            return self._a0_single_shot(episode, result)

        # ── A1 / A2 / A3: interactive loop ──────────────────────────────────
        try:
            self._interactive_loop(episode, result)
        except Exception as exc:
            logger.error("Episode loop error: %s", exc, exc_info=True)
            result.error = str(exc)
            # If we already have some history, still try to judge
            if episode.history:
                self._final_judgment(episode, result)

        result.budget_used = budget_initial - episode.remaining_budget
        result.n_photo = sum(1 for e in episode.history if e["tool"] == "photo")
        result.n_raycast = sum(1 for e in episode.history if e["tool"] == "raycast")
        result.correct = result.predicted_class == result.true_class
        return result

    # ── Private ───────────────────────────────────────────────────────────────

    def _a0_single_shot(self, episode: ExplorationEpisode, result: EpisodeResult) -> EpisodeResult:
        """A0: one random-view photo, then single-shot classification."""
        azimuth_deg = random.uniform(-180.0, 180.0)
        elevation_deg = random.uniform(-75.0, 75.0)
        args = {
            "azimuth_deg": round(azimuth_deg, 3),
            "elevation_deg": round(elevation_deg, 3),
        }
        obs = episode.world.photo(args["azimuth_deg"], args["elevation_deg"], cost=0.0)
        episode.history.append(
            {
                "tool": "photo",
                "args": args,
                "observation": obs,
                "remaining_budget": round(episode.remaining_budget, 6),
            }
        )
        result.tool_calls.append({"tool": "photo", "args": args, "obs": obs})

        system, user, image_paths = self.builder.final_messages(episode.history)
        user = "You are given exactly one random-view photo in the observation history.\n\n" + user
        try:
            resp = self.client.chat(system, user, image_paths)
            result.final_response = resp
            result.predicted_class = resp.get("predicted_class", "unknown")
            result.llm_responses.append(resp)
            result.interaction_trace.append(
                {
                    "stage": "a0_single_shot",
                    "llm_response": resp,
                    "tool_result": obs,
                }
            )
        except Exception as exc:
            result.error = str(exc)
            result.interaction_trace.append(
                {
                    "stage": "a0_single_shot",
                    "llm_error": str(exc),
                    "tool_result": obs,
                }
            )
        result.correct = result.predicted_class == result.true_class
        result.n_photo = 1
        result.n_raycast = 0
        result.budget_used = 0.0
        return result

    def _interactive_loop(self, episode: ExplorationEpisode, result: EpisodeResult) -> None:
        """Main action loop for A1/A2/A3."""
        max_steps = 50  # hard safety cap
        for _step in range(max_steps):
            if episode.remaining_budget <= 0:
                break

            system, user, image_paths = self.builder.action_messages(
                episode.history, episode.setting, episode.remaining_budget
            )
            resp = self.client.chat(system, user, image_paths)
            result.llm_responses.append(resp)
            logger.debug("Step %d response: %s", _step + 1, resp)

            action = resp.get("action", {})
            action_type = action.get("type", "")
            args = action.get("args", {})
            trace_entry = {
                "stage": "interactive_step",
                "step": _step + 1,
                "llm_response": resp,
                "action_type": action_type,
                "action_args": args,
            }

            if action_type == "finish":
                result.predicted_class = args.get("predicted_class", "unknown")
                result.final_response = resp
                trace_entry["tool_result"] = None
                result.interaction_trace.append(trace_entry)
                return

            if action_type not in ("photo", "raycast"):
                logger.warning("Unknown action type '%s'; stopping loop.", action_type)
                trace_entry["tool_error"] = f"unknown_action_type:{action_type}"
                result.interaction_trace.append(trace_entry)
                break

            # Validate budget before calling
            min_cost = TOOL_COSTS.get(action_type, 1.0)
            if episode.remaining_budget < min_cost:
                logger.info("Budget too low for '%s'; breaking.", action_type)
                trace_entry["tool_error"] = "insufficient_budget"
                result.interaction_trace.append(trace_entry)
                break

            try:
                obs = episode.call_tool(action_type, args)
                result.tool_calls.append({"tool": action_type, "args": args, "obs": obs})
                trace_entry["tool_result"] = obs
                result.interaction_trace.append(trace_entry)
            except Exception as exc:
                logger.warning("Tool call failed: %s", exc)
                trace_entry["tool_error"] = str(exc)
                result.interaction_trace.append(trace_entry)
                break

        # Budget exhausted or loop ended without finish → final judgment
        self._final_judgment(episode, result)

    def _final_judgment(self, episode: ExplorationEpisode, result: EpisodeResult) -> None:
        """Call the LLM one last time with the full history to get a final class."""
        system, user, image_paths = self.builder.final_messages(episode.history)
        try:
            resp = self.client.chat(system, user, image_paths)
            result.llm_responses.append(resp)
            result.final_response = resp
            result.predicted_class = resp.get("predicted_class", "unknown")
            result.interaction_trace.append(
                {
                    "stage": "final_judgment",
                    "llm_response": resp,
                    "tool_result": None,
                }
            )
        except Exception as exc:
            logger.error("Final judgment failed: %s", exc)
            result.error = (result.error or "") + f" | final_judgment: {exc}"
            result.interaction_trace.append(
                {
                    "stage": "final_judgment",
                    "llm_error": str(exc),
                    "tool_result": None,
                }
            )
