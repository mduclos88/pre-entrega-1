"""Cliente de OpenAI con el SDK asíncrono."""

from openai import AsyncOpenAI

from llm.clientes.base import BaseLLMClient
from llm.schemas import ModelResponse, Uso


def opciones(model_config):
    """Parámetros opcionales del pedido."""
    # max_completion_tokens incluye los tokens de razonamiento: si es muy chico, la respuesta llega vacía
    extra = {"max_completion_tokens": model_config.max_tokens}
    # Los modelos nuevos de OpenAI solo aceptan temperature=1: la mandamos solo si alguien la pidió
    if model_config.temperature is not None:
        extra["temperature"] = model_config.temperature
    return extra


def uso(usage):
    if usage is None:
        return None
    return Uso(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def close(self):
        await self.client.close()  # libera el pool de conexiones del SDK

    async def generate(self, messages, model_config):
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            **opciones(model_config),
        )
        return ModelResponse(
            provider="openai",
            content=resp.choices[0].message.content or "",
            uso=uso(resp.usage),
        )

    async def stream(self, messages, model_config):
        respuesta = await self.client.chat.completions.create(
            model=self.model,
            messages=[m.model_dump() for m in messages],
            stream=True,
            stream_options={"include_usage": True},  # el último chunk trae los tokens
            **opciones(model_config),
        )
        async for chunk in respuesta:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                yield uso(chunk.usage)
