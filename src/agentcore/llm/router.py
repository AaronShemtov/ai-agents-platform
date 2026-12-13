"""Which backend serves which model.

The loop asks for a model by name and does not care where it runs. Keeping that
decision here means a second provider is a table entry rather than a branch inside the
loop — which was the point of the LLMClient protocol in the first place.

Routing is by exact model name, taken from configuration rather than guessed from the
name. Guessing would be wrong the first time a local deployment is called something that
looks like a hosted one, and a wrong guess here surfaces as a 404 from the wrong
provider.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agentcore.config import Settings
from agentcore.llm.azure import AzureFoundryClient
from agentcore.llm.base import LLMClient, LLMResponse

logger = logging.getLogger(__name__)

# Sent to the self-hosted backend instead of the OpenAI SDK's own User-Agent.
#
# Two reasons, and the first is simply that it is true: this is not the OpenAI Python
# library talking, it is our agent, and the origin's logs should say so. The second is
# that it is load-bearing. Cloudflare blocks known AI-client User-Agents, and it does
# that to traffic reaching your own origin through your own zone: measured against
# llm-host.1ms.my, an otherwise identical POST is 200 with httpx's default agent and 403
# with "OpenAI/Python 3.0.0", which the SDK surfaces as an opaque
# "PermissionDeniedError: Your request was blocked."
USER_AGENT = "agentcore (ai-agents-platform)"


@dataclass(frozen=True)
class Backend:
    """One place models can run. `models` is empty for the fallback backend."""

    label: str
    client: LLMClient
    models: frozenset[str] = frozenset()


class ModelRouter:
    """Sends each `complete()` to the backend that serves the requested model."""

    def __init__(self, *, default: Backend, extra: Sequence[Backend] = ()) -> None:
        self._default = default
        self._by_model: dict[str, Backend] = {
            model: backend for backend in extra for model in backend.models
        }

    def backend_for(self, model: str) -> Backend:
        return self._by_model.get(model, self._default)

    def provider_for(self, model: str) -> str:
        """Which provider serves this model, for the GenAI metric labels."""
        return self.backend_for(model).client.provider_for(model)

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        backend = self.backend_for(model)
        logger.debug("model %s -> backend %s", model, backend.label)
        return await backend.client.complete(model=model, messages=messages, tools=tools)


def build_llm(settings: Settings) -> LLMClient:
    """The LLM client for this process: Azure, and Ollama when it is configured.

    With no Ollama models configured this returns the Azure client itself rather than a
    router wrapping it, so the ordinary deployment keeps exactly the call path it had.
    """
    azure = AzureFoundryClient(
        base_url=settings.base_url(),
        api_key=settings.azure_openai_api_key,
        responses_models=settings.responses_api_models(),
        # Azure's own tools — web search above all. Not passed to Ollama below: these
        # are executed by the provider, and a self-hosted Ollama has nothing to run.
        hosted_tools=settings.hosted_tool_specs(),
    )

    local = settings.ollama_models()
    if not local:
        return azure

    ollama = Backend(
        label="ollama",
        client=AzureFoundryClient(
            base_url=settings.ollama_url(),
            api_key=settings.ollama_api_key,
            # Empty on purpose: Ollama has no /responses. Settings refuses a model
            # listed in both MODELS_OLLAMA and MODELS_RESPONSES_API, so this cannot
            # silently disagree with configuration.
            responses_models=set(),
            headers={"User-Agent": USER_AGENT, **settings.ollama_request_headers()},
            # Empty string means "send nothing and take the model's default", which is
            # how a deployment opts back into thinking.
            extra_params=(
                {"reasoning_effort": settings.ollama_reasoning_effort}
                if settings.ollama_reasoning_effort
                else {}
            ),
            timeout=settings.ollama_timeout_seconds,
            # One retry, not the three the hosted path uses. A cold prefill of a large
            # prompt takes longer than Cloudflare will wait for an origin — 160s
            # measured against 100s allowed — so the first call after the model is
            # unloaded comes back 524. Retrying that three times turns one slow request
            # into four, and the user watches "Думаю…" for the better part of seven
            # minutes with nothing to read at the end. One retry still forgives a
            # genuine blip; beyond that, failing with the error is kinder.
            max_retries=1,
            label="OLLAMA",
            provider="ollama",
            # A line per file instead of the file: see AzureFoundryClient.
            attachments=False,
        ),
        models=frozenset(local),
    )
    logger.info("routing %s to ollama at %s", sorted(local), settings.ollama_base_url)
    return ModelRouter(default=Backend(label="azure", client=azure), extra=[ollama])
