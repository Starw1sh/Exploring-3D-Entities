"""Prompt construction for E3E agent interactions."""

from pathlib import Path
from typing import Dict, List, Tuple

from e3e_world.data import MODELNET10_CLASSES


DEFAULT_TOOL_RADIUS = 2.5

# ─── Templates ────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an agent solving a 3D object classification task under partial observation.

The hidden object is centered at (0, 0, 0) and approximately fits inside [-1, 1]^3.
You cannot directly access the mesh.
You can only use the tools provided below.

Allowed object classes:
{classes}

Coordinate convention:
Both tools operate from a fixed sphere of radius {tool_radius:.1f} around the object.
You choose a viewing direction using:
- azimuth_deg: horizontal angle in degrees, range [-180, 180]
- elevation_deg: vertical angle in degrees, range [-75, 75]

Meaning of azimuth:
- 0 degrees: view from +x direction
- 90 degrees: view from +y direction
- 180 or -180 degrees: view from -x direction
- -90 degrees: view from -y direction

Meaning of elevation:
- 0 degrees: horizontal view
- positive values: view from above
- negative values: view from below

Available tools:

1. photo
Takes an image from the selected spherical direction, looking at the object center.

Action format:
{{
  "tool": "photo",
  "args": {{
    "azimuth_deg": float,
    "elevation_deg": float
  }}
}}

2. raycast
Casts 20 rays in one call. For each query, a ray is cast from the selected
spherical direction toward the object center.
It returns 20 records (hit, distance, point, normal for each ray).

Action format:
{{
  "tool": "raycast",
  "args": {{
    "queries": [
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}},
      {{"azimuth_deg": float, "elevation_deg": float}}
    ]
  }}
}}

Important rules:
- The raycast tool only gives raw geometric information.
- Neither tool returns semantic labels.
- You must infer the object class from the observations.
- Prefer photo when you need global shape or silhouette.
- Prefer raycast when you want geometric evidence from multiple directions in one call.
- Do not repeat exactly the same action unless there is a clear reason.
- Use simple angles such as multiples of 15 or 30 degrees.
- If you are confident enough, finish instead of using more tools.

Class-disambiguation hints (use these carefully):
- toilet vs chair: toilet usually has a more closed/connected lower body, while chair bottoms are often open.
- toilet vs chair: the toilet tank/back body is often thicker than a typical chair backrest.
- table/desk vs dresser/night_stand: table and desk are usually longer in one horizontal dimension, while dresser and night_stand are closer to square footprints.
- table vs desk: table is usually more symmetric/regular and designed for seating from multiple sides, with one main tabletop.
- table vs desk: desk is often less symmetric, mainly oriented for one-sided use, and may include drawers/cabinets.
- dresser vs night_stand: dresser is usually taller; night_stand is often lower than desk/table.
- desk vs bed: desk often has under-table open space and localized support structures; bed is more likely to show a broad, continuous upper support volume.
- desk vs bathtub: bathtub is a hollow container-like body (inner cavity / sloped inner surfaces), while desk tends to show flat tabletop + supports rather than a deep basin interior.
- desk vs bathtub: from top-down raycasts, desk usually gives a smaller distance than bathtub because the ray hits the tabletop sooner (often below the 2.5m sphere radius).
- desk vs bathtub: from bottom-up raycasts, bathtub usually gives the smaller distance because the ray hits the basin/body from below more directly.
- night_stand vs table/desk: night_stand is usually more compact and box-like, with less leg-dominated empty underside than many tables/desks.
- night_stand vs dresser: both can be box-like, but dresser is typically taller and often more elongated in one horizontal direction.
- sofa vs bed/chair/desk: sofa often shows seat + backrest profile with asymmetric vertical structures; avoid deciding sofa from only one flat face.
- bed vs sofa: bed usually has larger, flatter top support area and less pronounced backrest-like vertical rise than sofa.
- sofa vs bathtub: bathtub is a hollow container (inner cavity / basin-like depth), while sofa is usually a solid seating structure with seat + backrest and no deep basin interior.
- sofa vs bathtub: if top-down rays repeatedly indicate cavity-like geometry and inner-wall normals, prefer bathtub; if geometry looks like seat/back volumes without a true inner basin, prefer sofa.
- monitor vs dresser/night_stand: monitor has a very thin panel-like region plus localized stand/base; dresser/night_stand are volumetric cabinets with thicker bodies.
- For these similar classes, be more cautious. If needed, use extra tool calls before finish (without exceeding budget).

Size-and-thickness estimation hints:
- You can estimate object size using opposite-direction raycasts (top/bottom, left/right, front/back).
- With sphere radius 2.5m and returned distance values, estimate approximate length/width/height.
- Be careful: for desk/table, bottom rays may miss due to open space under the tabletop.
- Use raycast to probe local thickness (for example tabletop thickness or backrest/tank thickness) as additional evidence.
- For bathtub-like shapes, compare top-down vs bottom-up distances: bathtub should often look "deeper" from below, while desk should often look "shallower" from above.
"""

_ACTION_USER_PROMPT = """\
Current setting: {setting}

Setting-specific guidance:
{setting_guidance}

Remaining budget: {budget:.2f}

Observation history:
{history}

Choose the next action.
For similar-looking classes (toilet/chair, table/desk, desk/bed, desk/bathtub, sofa/bathtub, dresser/night_stand, sofa/bed, monitor/dresser/night_stand), be conservative and gather enough geometric evidence before finishing.
Use opposite-direction raycasts to estimate size and use local raycasts to compare thickness cues when needed.
Before finish, verify at least one class-specific structural cue (for example cavity vs solid body, continuous box volume vs leg-dominated underside, thin panel vs thick cabinet body).

Return valid JSON only. Do not include Markdown, comments, or extra text.

Output format:
{{
  "current_hypotheses": [
    {{"class": "one of the allowed classes", "confidence": 0.0}}
  ],
  "uncertainty": "what is still unclear",
  "action": {{
    "type": "photo | raycast | finish",
    "args": {{}}
  }},
  "reason": "why this action is useful"
}}

If action.type is photo, use:
{{
  "azimuth_deg": 0.0,
  "elevation_deg": 0.0
}}

If action.type is raycast, use exactly 20 queries:
{{
  "queries": [
    {{"azimuth_deg": 0.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": 30.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": -30.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": 0.0, "elevation_deg": 30.0}},
    {{"azimuth_deg": 0.0, "elevation_deg": -30.0}},
    {{"azimuth_deg": 60.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": -60.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": 90.0, "elevation_deg": 15.0}},
    {{"azimuth_deg": -90.0, "elevation_deg": 15.0}},
    {{"azimuth_deg": 180.0, "elevation_deg": 0.0}},
    {{"azimuth_deg": 15.0, "elevation_deg": 15.0}},
    {{"azimuth_deg": -15.0, "elevation_deg": 15.0}},
    {{"azimuth_deg": 45.0, "elevation_deg": 30.0}},
    {{"azimuth_deg": -45.0, "elevation_deg": 30.0}},
    {{"azimuth_deg": 120.0, "elevation_deg": -15.0}},
    {{"azimuth_deg": -120.0, "elevation_deg": -15.0}},
    {{"azimuth_deg": 150.0, "elevation_deg": 20.0}},
    {{"azimuth_deg": -150.0, "elevation_deg": 20.0}},
    {{"azimuth_deg": 75.0, "elevation_deg": -30.0}},
    {{"azimuth_deg": -75.0, "elevation_deg": -30.0}}
  ]
}}

If you choose finish, use this format:
{{
  "current_hypotheses": [
    {{"class": "one of the allowed classes", "confidence": 0.0}}
  ],
  "uncertainty": "low | medium | high",
  "action": {{
    "type": "finish",
    "args": {{
      "predicted_class": "one of the allowed classes",
      "confidence": 0.0
    }}
  }},
  "reason": "why the current evidence is sufficient"
}}
"""

_FINAL_SYSTEM_PROMPT = """\
You are given the full observation history from a 3D object exploration episode.

The hidden object belongs to exactly one of the following classes:
{classes}

The object is centered at (0, 0, 0) and approximately fits inside [-1, 1]^3.
Both tools operate from a fixed sphere of radius {tool_radius:.1f} around the object.

Observation types:
- photo: an image rendered from a chosen spherical direction
- raycast: a batch of 20 rays from chosen spherical directions toward the
  object center, returning 20 records of hit, distance, point, and normal

Important:
- Tools do not provide semantic labels.
- You must classify the object based only on the observation history.
- If evidence is ambiguous, choose the most likely class and list alternatives.
"""

_FINAL_USER_PROMPT = """\
Observation history:
{history}

Return valid JSON only. Do not include Markdown, comments, or extra text.

Output format:
{{
  "predicted_class": "one of the allowed classes",
  "confidence": 0.0,
  "evidence": [
    "specific evidence from the observations"
  ],
  "alternative_classes": [
    {{"class": "one of the allowed classes", "reason": "why it could also be this class"}}
  ]
}}
"""

# ─── History formatter ────────────────────────────────────────────────────────

def _format_raycast(obs: Dict) -> str:
  if "rays" in obs and isinstance(obs.get("rays"), list):
    lines = ["Action: raycast_batch(20 queries)", "Observation:"]
    for idx, ray in enumerate(obs["rays"], start=1):
      lines.append(
        "  [{}] azimuth_deg={} elevation_deg={} radius={} hit={}".format(
          idx,
          ray.get("azimuth_deg"),
          ray.get("elevation_deg"),
          ray.get("radius"),
          ray.get("hit"),
        )
      )
      lines.append(
        "      origin={} direction={}".format(
          ray.get("origin"),
          ray.get("direction"),
        )
      )
      if ray.get("hit"):
        lines.append(
          "      distance={} point={} normal={}".format(
            ray.get("distance"),
            ray.get("point"),
            ray.get("normal"),
          )
        )
      else:
        lines.append("      distance=null point=null normal=null")
    return "\n".join(lines)

  return "Action: raycast_batch(observation unavailable)"


def _format_photo(obs: Dict) -> str:
    return (
        f"Action: photo(azimuth_deg={obs['azimuth_deg']}, elevation_deg={obs['elevation_deg']})\n"
        f"Observation: image attached (see image input)"
    )


def format_history(history: List[Dict]) -> Tuple[str, List[Path]]:
    """Return (text_history, list_of_image_paths)."""
    parts = []
    image_paths: List[Path] = []

    for i, entry in enumerate(history, start=1):
        tool = entry["tool"]
        obs = entry["observation"]
        parts.append(f"Step {i}:")
        if tool == "raycast":
            parts.append(_format_raycast(obs))
        elif tool == "photo":
            parts.append(_format_photo(obs))
            img_path = obs.get("image_path")
            if img_path:
                image_paths.append(Path(img_path))
        parts.append("")

    return "\n".join(parts).strip(), image_paths


def _setting_guidance(setting: str, history: List[Dict]) -> str:
    n_raycast = sum(1 for h in history if h.get("tool") == "raycast")

    if setting == "A0":
        return "No tool calls are allowed in A0. Choose finish directly."
    if setting == "A1":
        return "Only photo is allowed in A1. Never call raycast."
    if setting == "A2":
        return "Only raycast is allowed in A2. Never call photo."
    if setting == "A3":
        if n_raycast == 0:
            return (
                "A3 requires multi-tool exploration. You have not used raycast yet. "
                "Before choosing finish, call raycast at least once from a discriminative direction "
                "(different from previous photo views)."
            )
        return (
            "A3 requires multi-tool exploration. Keep combining photo and raycast when uncertain. "
            "Do not rely on photo-only evidence if classes are visually similar."
        )
    return "Follow the current setting's allowed tools and budget constraints."


# ─── PromptBuilder ────────────────────────────────────────────────────────────

class PromptBuilder:
    """Builds system and user prompts for action-step and final-judgment calls."""

    def __init__(self, classes: tuple = MODELNET10_CLASSES, tool_radius: float = DEFAULT_TOOL_RADIUS):
        self.classes = classes
        self.tool_radius = float(tool_radius)
        self._classes_str = ", ".join(classes)

    def action_messages(
        self,
        history: List[Dict],
        setting: str,
        budget: float,
    ) -> Tuple[str, str, List[Path]]:
        """Return (system_text, user_text, image_paths) for next-action call."""
        history_text, image_paths = format_history(history)
        system = _SYSTEM_PROMPT.format(
            classes=self._classes_str,
            tool_radius=self.tool_radius,
        )
        user = _ACTION_USER_PROMPT.format(
            setting=setting,
            setting_guidance=_setting_guidance(setting, history),
            budget=budget,
            history=history_text if history_text else "(no observations yet)",
        )
        return system, user, image_paths

    def final_messages(
        self,
        history: List[Dict],
    ) -> Tuple[str, str, List[Path]]:
        """Return (system_text, user_text, image_paths) for final-judgment call."""
        history_text, image_paths = format_history(history)
        system = _FINAL_SYSTEM_PROMPT.format(
            classes=self._classes_str,
            tool_radius=self.tool_radius,
        )
        user = _FINAL_USER_PROMPT.format(history=history_text)
        return system, user, image_paths
