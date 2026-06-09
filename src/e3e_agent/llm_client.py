"""Unified LLM client supporting OpenAI-compatible, DeepSeek, Qwen, and Anthropic."""

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ─── Model registry ───────────────────────────────────────────────────────────

@dataclass
class ModelSpec:
    """Description of a model and how to call it."""
    name: str           # human-readable label used in results
    model_id: str       # model string passed to the API
    provider: str       # "openai" | "deepseek" | "anthropic"
    base_url: Optional[str] = None  # override endpoint (for DeepSeek / Azure)
    base_url_envs: tuple[str, ...] = ()
    max_tokens: int = 1024
    temperature: float = 0.2
    extra_kwargs: dict = field(default_factory=dict)


# Pre-defined specs – adjust model_id strings when newer versions are released
KNOWN_MODELS: dict[str, ModelSpec] = {
    "gpt-5.5": ModelSpec(
        name="gpt-5.5",
        model_id="gpt-5.5",
        provider="openai",
    ),
    "deepseek-v4-pro": ModelSpec(
        name="deepseek-v4-pro",
        model_id="deepseek-chat",   # update when V4 Pro is released
        provider="deepseek",
        base_url="https://api.deepseek.com",
    ),
    "qwen3.7-plus": ModelSpec(
        name="qwen3.7-plus",
        model_id="qwen3.7-plus",
        provider="openai",
        base_url_envs=("QWEN_BASE_URL", "OPENAI_BASE_URL"),
    ),
    "claude-opus-4.8": ModelSpec(
        name="claude-opus-4.8",
        model_id="claude-opus-4-8-20261001",   # placeholder; update with actual slug
        provider="anthropic",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    if name in KNOWN_MODELS:
        spec = KNOWN_MODELS[name]
        if spec.base_url or not spec.base_url_envs:
            return spec
        for env_var in spec.base_url_envs:
            base_url = os.environ.get(env_var, "").strip()
            if base_url:
                return ModelSpec(
                    name=spec.name,
                    model_id=spec.model_id,
                    provider=spec.provider,
                    base_url=base_url,
                    base_url_envs=spec.base_url_envs,
                    max_tokens=spec.max_tokens,
                    temperature=spec.temperature,
                    extra_kwargs=dict(spec.extra_kwargs),
                )
        return spec
    # Allow passing a raw model_id for unknown / future models.
    # Infer provider from prefix.
    if name.startswith("claude"):
        return ModelSpec(name=name, model_id=name, provider="anthropic")
    if name.startswith("deepseek"):
        return ModelSpec(name=name, model_id=name, provider="deepseek",
                         base_url="https://api.deepseek.com")
    if name.startswith("qwen"):
        return ModelSpec(name=name, model_id=name, provider="openai",
                         base_url_envs=("QWEN_BASE_URL", "OPENAI_BASE_URL"))
    return ModelSpec(name=name, model_id=name, provider="openai")


# ─── Image helpers ─────────────────────────────────────────────────────────────

def _encode_image_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _image_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
             "webp": "image/webp", "gif": "image/gif"}.get(suffix.lstrip("."), "image/png")


# ─── JSON extraction ──────────────────────────────────────────────────────────

def extract_json(text: str) -> dict:
    """Robustly extract the first JSON object from a model response."""
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.replace("```", "")
    # Find the outermost { ... }
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response:\n" + text[:300])
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Unbalanced JSON in response:\n" + text[:300])


# ─── Base class ───────────────────────────────────────────────────────────────

class LLMClient:
    """Send a system + user message (with optional images) and return parsed JSON."""

    def __init__(self, spec: ModelSpec, api_key: str):
        self.spec = spec
        self.api_key = api_key

    def chat(
        self,
        system: str,
        user: str,
        image_paths: Optional[List[Path]] = None,
        retries: int = 3,
        retry_delay: float = 5.0,
    ) -> dict:
        """Call the model and return the parsed JSON dict from its response."""
        for attempt in range(retries):
            try:
                raw = self._call(system, user, image_paths or [])
                return extract_json(raw)
            except (ValueError, json.JSONDecodeError) as e:
                if attempt == retries - 1:
                    raise
                time.sleep(retry_delay)
            except Exception as e:
                # Rate-limit or transient errors
                if attempt == retries - 1:
                    raise
                time.sleep(retry_delay * (attempt + 1))
        raise RuntimeError("Should not reach here")

    def _call(self, system: str, user: str, image_paths: List[Path]) -> str:
        raise NotImplementedError


# ─── OpenAI / DeepSeek ────────────────────────────────────────────────────────

class OpenAIClient(LLMClient):
    """Works for OpenAI GPT models and DeepSeek (OpenAI-compatible API)."""

    def __init__(self, spec: ModelSpec, api_key: str):
        super().__init__(spec, api_key)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("Install openai: pip install openai") from e

        kwargs = {"api_key": api_key}
        base_url = spec.base_url
        if not base_url and spec.base_url_envs:
            for env_var in spec.base_url_envs:
                base_url = os.environ.get(env_var, "").strip()
                if base_url:
                    break
        if not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def _call(self, system: str, user: str, image_paths: List[Path]) -> str:
        # Build user message content
        content: list = [{"type": "text", "text": user}]
        for p in image_paths:
            if p.exists():
                b64 = _encode_image_base64(p)
                media = _image_media_type(p)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{media};base64,{b64}"},
                })

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        resp = self._client.chat.completions.create(
            model=self.spec.model_id,
            messages=messages,
            max_tokens=self.spec.max_tokens,
            temperature=self.spec.temperature,
            **self.spec.extra_kwargs,
        )
        return resp.choices[0].message.content


# ─── Anthropic ────────────────────────────────────────────────────────────────

class AnthropicClient(LLMClient):
    """Works for Claude models via the Anthropic API."""

    def __init__(self, spec: ModelSpec, api_key: str):
        super().__init__(spec, api_key)
        try:
            import anthropic as _anthropic
        except ImportError as e:
            raise ImportError("Install anthropic: pip install anthropic") from e
        self._client = _anthropic.Anthropic(api_key=api_key)

    def _call(self, system: str, user: str, image_paths: List[Path]) -> str:
        content: list = []
        for p in image_paths:
            if p.exists():
                b64 = _encode_image_base64(p)
                media = _image_media_type(p)
                content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": media, "data": b64},
                })
        content.append({"type": "text", "text": user})

        resp = self._client.messages.create(
            model=self.spec.model_id,
            max_tokens=self.spec.max_tokens,
            temperature=self.spec.temperature,
            system=system,
            messages=[{"role": "user", "content": content}],
            **self.spec.extra_kwargs,
        )
        return resp.content[0].text


# ─── Factory ─────────────────────────────────────────────────────────────────

def build_client(model_name: str, api_key: str) -> LLMClient:
    """Create the appropriate LLMClient for the given model name."""
    spec = get_model_spec(model_name)
    if spec.provider in ("openai", "deepseek"):
        return OpenAIClient(spec, api_key)
    if spec.provider == "anthropic":
        return AnthropicClient(spec, api_key)
    raise ValueError(f"Unknown provider: {spec.provider}")
