"""Cliente FALSO: no llama a ninguna API. Sirve para practicar sin internet y sin gastar."""

import asyncio

from llm.clientes.base import BaseLLMClient
from llm.schemas import ModelResponse, Uso

RESPUESTA = "La entropía mide el desorden de un sistema. Cuanto más desordenado está, mayor es su entropía."


def uso_estimado(messages):
    """El mock no tiene tokenizer: cuenta palabras como si fueran tokens."""
    entrada = sum(len(m.content.split()) for m in messages)
    return Uso(input_tokens=entrada, output_tokens=len(RESPUESTA.split()))


class MockClient(BaseLLMClient):
    model = "mock"

    async def generate(self, messages, model_config):
        await asyncio.sleep(0.5)  # simulamos que esperamos a la red
        return ModelResponse(provider="mock", content=RESPUESTA, uso=uso_estimado(messages))

    async def stream(self, messages, model_config):
        for palabra in RESPUESTA.split():
            await asyncio.sleep(0.1)
            yield palabra + " "  # yield: entrega un pedacito y sigue con el próximo
        yield uso_estimado(messages)
