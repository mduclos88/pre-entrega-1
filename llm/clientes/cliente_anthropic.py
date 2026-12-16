"""Cliente de Anthropic (Claude) con el SDK asíncrono."""

from anthropic import NOT_GIVEN, AsyncAnthropic

from llm.clientes.base import BaseLLMClient
from llm.schemas import ModelResponse, Uso


def separar_system(messages):
    """Anthropic recibe el mensaje "system" aparte, no dentro de la lista."""
    system = " ".join(m.content for m in messages if m.role == "system")
    resto = [m.model_dump() for m in messages if m.role != "system"]
    return system or NOT_GIVEN, resto


def uso(usage):
    return Uso(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model

    async def close(self):
        await self.client.close()  # libera el pool de conexiones del SDK

    async def generate(self, messages, model_config):
        system, resto = separar_system(messages)
        # La API actual de Anthropic ya no acepta temperature, por eso no se manda
        resp = await self.client.messages.create(
            model=self.model,
            system=system,
            messages=resto,
            max_tokens=model_config.max_tokens,
        )
        return ModelResponse(
            provider="anthropic", content=resp.content[0].text, uso=uso(resp.usage)
        )

    async def stream(self, messages, model_config):
        system, resto = separar_system(messages)
        async with self.client.messages.stream(
            model=self.model,
            system=system,
            messages=resto,
            max_tokens=model_config.max_tokens,
        ) as respuesta:
            async for pedazo in respuesta.text_stream:
                yield pedazo
            yield uso((await respuesta.get_final_message()).usage)
