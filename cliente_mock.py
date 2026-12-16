"""Cliente FALSO: no llama a ninguna API. Sirve para practicar sin internet y sin gastar."""

import asyncio

from base import BaseLLMClient
from schemas import ModelResponse

RESPUESTA = "La entropía mide el desorden de un sistema. Cuanto más desordenado está, mayor es su entropía."


class MockClient(BaseLLMClient):
    async def generate(self, messages, model_config):
        await asyncio.sleep(0.5)  # simulamos que esperamos a la red
        return ModelResponse(provider="mock", content=RESPUESTA)

    async def stream(self, messages, model_config):
        for palabra in RESPUESTA.split():
            await asyncio.sleep(0.1)
            yield palabra + " "  # yield: entrega un pedacito y sigue con el próximo
