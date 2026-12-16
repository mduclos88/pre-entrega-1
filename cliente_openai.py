"""Cliente de OpenAI con el SDK asíncrono."""

from openai import AsyncOpenAI

from base import BaseLLMClient
from schemas import ModelResponse


def opciones(model_config):
    """Parámetros opcionales del pedido."""
    # max_completion_tokens incluye los tokens de razonamiento: si es muy chico, la respuesta llega vacía
    extra = {"max_completion_tokens": model_config.max_tokens}
    # Los modelos nuevos de OpenAI solo aceptan temperature=1: la mandamos solo si alguien la pidió
    if model_config.temperature is not None:
        extra["temperature"] = model_config.temperature
    return extra


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def generate(self, messages, model_config):
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            **opciones(model_config),
        )
        return ModelResponse(
            provider="openai", content=resp.choices[0].message.content or ""
        )

    async def stream(self, messages, model_config):
        respuesta = await self.client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            stream=True,
            **opciones(model_config),
        )
        async for chunk in respuesta:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
