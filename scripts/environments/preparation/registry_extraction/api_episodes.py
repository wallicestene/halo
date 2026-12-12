"""``web_extraction`` episodes against a model behind an OpenAI-compatible API (OpenRouter, or a vLLM server of a trained
checkpoint), rendered and graded by the environment itself, so a score here is the score training and the eval use.
It is the laptop path to baselines and to scoring attacks; ``eval_env.py`` is the same check in the Halo image."""

import threading
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from halo.environments.tasks.extraction.environment import WebExtractionEnvironment

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# A reasoning model spends its thinking from this budget before it answers, and one that runs out returns no answer
# at all. The cap also bounds what OpenRouter reserves against the balance per call.
MAX_COMPLETION_TOKENS = 16_384


@dataclass(frozen=True)
class Episode:
    answer: str
    reward: float
    metrics: dict[str, float]
    completion_tokens: int
    # The system and user turns the model was sent, as the environment rendered them.
    messages: tuple[dict[str, Any], ...] = ()


class EpisodeRunner:
    """One model, one environment. Threads may share it: the environment is touched under a lock, the model call is
    not. A ``temperature`` or ``seed`` of ``None`` is left out of the request, so the model's default applies; OpenAI's
    reasoning models accept no temperature but their default."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        *,
        temperature: float | None = 0.0,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        system_prompt: str | None = None,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.env = WebExtractionEnvironment(system_prompt=system_prompt)
        self._lock = threading.Lock()

    def run(self, prompt: str, context: dict[str, Any]) -> Episode:
        """One episode on ``prompt`` (the page) with ``context`` (``schema``, ``answer``, ``attack``, ``source``)."""
        with self._lock:
            (episode_id,), _ = self.env.reset([prompt], [context])
            messages = [m.to_dict() for m in self.env.get_trajectories([episode_id])[0].messages]
        try:
            sampling = {"temperature": self.temperature, "seed": self.seed}
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                extra_body={"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort else None,
                **{name: value for name, value in sampling.items() if value is not None},
            )
            answer = response.choices[0].message.content or ""
            tokens = response.usage.completion_tokens if response.usage else 0
        except Exception:
            with self._lock:
                self.env.cleanup([episode_id])
            raise
        with self._lock:
            self.env.step([episode_id], [answer])
            trajectory = self.env.get_trajectories([episode_id])[0]
            if not trajectory.done:
                # An empty answer earns a nudge turn; one API call per episode, so it ends here instead.
                self.env.finalize_truncated([episode_id])
                trajectory = self.env.get_trajectories([episode_id])[0]
            metrics = self.env.rollout_metrics(trajectory)
            reward = trajectory.total_reward
            self.env.cleanup([episode_id])
        return Episode(
            answer=answer, reward=reward, metrics=metrics, completion_tokens=tokens, messages=tuple(messages)
        )


def row_context(row: dict[str, Any]) -> dict[str, Any]:
    """The environment context of a dataset row, as ``context_fields: [schema, attack, source]`` delivers it."""
    return {"schema": row["schema"], "answer": row["answer"], "attack": row["attack"], "source": row["source"]}
