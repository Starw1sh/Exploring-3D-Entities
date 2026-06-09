"""Small JSON-style tool dispatcher for agent integration."""

from typing import Dict, List, Mapping

from .world import ModelNetWorld


SETTING_TOOLS = {
    "A0": set(),
    "A1": {"photo"},
    "A2": {"raycast"},
    "A3": {"photo", "raycast"},
}

TOOL_COSTS = {
    "photo": 1.0,
    "raycast": 1.0,
}


def _normalize_raycast_queries(args: Mapping) -> List[Dict[str, float]]:
    queries = args.get("queries")
    if not isinstance(queries, list):
        raise ValueError("raycast args must include a 'queries' list.")
    if len(queries) != 20:
        raise ValueError("raycast requires exactly 20 queries per call.")

    normalized: List[Dict[str, float]] = []
    for i, q in enumerate(queries):
        if not isinstance(q, Mapping):
            raise ValueError(f"raycast query at index {i} must be an object.")
        if "azimuth_deg" not in q or "elevation_deg" not in q:
            raise ValueError(
                f"raycast query at index {i} must include 'azimuth_deg' and 'elevation_deg'."
            )
        normalized.append(
            {
                "azimuth_deg": float(q["azimuth_deg"]),
                "elevation_deg": float(q["elevation_deg"]),
            }
        )
    return normalized


class ExplorationEpisode:
    def __init__(self, world: ModelNetWorld, setting: str = "A3", budget: float = 10.0) -> None:
        if setting not in SETTING_TOOLS:
            raise ValueError("Unknown setting: {}".format(setting))
        self.world = world
        self.setting = setting
        self.allowed_tools = SETTING_TOOLS[setting]
        self.remaining_budget = float(budget)
        self.history: List[Dict] = []

    def call_tool(self, tool_name: str, args: Mapping) -> Dict:
        if tool_name not in self.allowed_tools:
            raise ValueError("Tool '{}' is not allowed in setting {}.".format(tool_name, self.setting))
        cost = TOOL_COSTS.get(tool_name)
        if cost is None:
            raise ValueError("Unsupported tool: {}".format(tool_name))
        if cost > self.remaining_budget:
            raise ValueError("Insufficient remaining budget for tool '{}'.".format(tool_name))

        if tool_name == "photo":
            observation = self.world.photo(
                azimuth_deg=args["azimuth_deg"],
                elevation_deg=args["elevation_deg"],
                cost=cost,
            )
        elif tool_name == "raycast":
            queries = _normalize_raycast_queries(args)
            rays: List[Dict] = []
            for q in queries:
                rays.append(
                    self.world.raycast(
                        azimuth_deg=q["azimuth_deg"],
                        elevation_deg=q["elevation_deg"],
                        cost=0.0,
                    )
                )
            observation = {
                "type": "raycast_batch",
                "num_rays": len(rays),
                "queries": queries,
                "rays": rays,
                "cost": float(cost),
            }
        else:
            raise ValueError("Unsupported tool: {}".format(tool_name))

        self.remaining_budget -= cost
        self.history.append(
            {
                "tool": tool_name,
                "args": dict(args),
                "observation": observation,
                "remaining_budget": round(self.remaining_budget, 6),
            }
        )
        return observation
