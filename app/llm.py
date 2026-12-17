"""LLM providers.

``ClaudeLLM`` calls the Anthropic Messages API. ``FakeLLM`` is deterministic and
offline, used by the test suite and for demos without credentials.
"""

import json
import logging
from typing import Any, Dict, Protocol

from app.config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not produce a usable answer (refusal, truncation, API failure)."""


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...

    def complete_json(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]: ...


class ClaudeLLM:
    # Server-side fallback: if the primary model declines on policy grounds, the API
    # re-runs the request on a fallback model chosen by refusal category.
    _BETAS = ["server-side-fallback-2026-07-01"]

    def __init__(self, settings: Settings):
        import anthropic  # imported lazily so tests never need the SDK

        self._anthropic = anthropic
        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = anthropic.Anthropic()
        self._settings = settings

    def _create(self, system: str, prompt: str, output_config: Dict[str, Any]):
        a = self._anthropic
        try:
            response = self._client.beta.messages.create(
                model=self._settings.claude_model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config=output_config,
                betas=self._BETAS,
                fallbacks="default",
            )
        except a.RateLimitError as e:
            raise LLMError("rate limited by the Claude API, try again later") from e
        except a.APIStatusError as e:
            log.error("Claude API error %s (request id %s)", e.status_code, getattr(e, "request_id", None))
            raise LLMError(f"Claude API error {e.status_code}") from e
        except a.APIConnectionError as e:
            raise LLMError("could not reach the Claude API") from e

        if response.stop_reason == "refusal":
            raise LLMError("the model declined this request")
        if response.stop_reason == "max_tokens":
            raise LLMError("the model response was truncated")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            raise LLMError("the model returned no text")
        return text

    def complete(self, system: str, prompt: str) -> str:
        return self._create(system, prompt, {"effort": self._settings.answer_effort})

    def complete_json(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        text = self._create(
            system,
            prompt,
            {
                "effort": self._settings.sentiment_effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("the model returned invalid JSON") from e


_BULLISH = ("beat", "beats", "surge", "record", "upgrade", "growth", "rally", "raises", "strong", "profit")
_BEARISH = ("miss", "misses", "plunge", "downgrade", "lawsuit", "cut", "cuts", "weak", "loss", "probe", "recall")


class FakeLLM:
    """Keyword-based stand-in with the same interface as ClaudeLLM."""

    @staticmethod
    def _score(text: str) -> float:
        words = text.lower().split()
        pos = sum(w.strip(".,!?") in _BULLISH for w in words)
        neg = sum(w.strip(".,!?") in _BEARISH for w in words)
        return 0.0 if pos == neg else round((pos - neg) / (pos + neg), 2)

    @staticmethod
    def _label(score: float) -> str:
        return "bullish" if score > 0.15 else "bearish" if score < -0.15 else "neutral"

    def complete(self, system: str, prompt: str) -> str:
        context = prompt.split("<context>", 1)[-1].split("</context>", 1)[0].strip()
        first = context.split("\n\n", 1)[0] if context else ""
        return f"Based on the retrieved sources: {first[:400]}" if first else "I don't have enough information."

    def complete_json(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        titles = [line[2:] for line in prompt.splitlines() if line.startswith("- ")]
        heads = [{"title": t, "score": self._score(t), "label": self._label(self._score(t))} for t in titles]
        overall = round(sum(h["score"] for h in heads) / len(heads), 2) if heads else 0.0
        return {
            "overall_label": self._label(overall),
            "overall_score": overall,
            "summary": f"{len(heads)} headlines analysed (offline keyword model).",
            "headlines": heads,
        }


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "fake":
        return FakeLLM()
    if settings.llm_provider == "claude":
        return ClaudeLLM(settings)
    raise ValueError(f"unknown llm_provider: {settings.llm_provider!r}")
