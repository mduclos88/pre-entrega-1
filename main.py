"""Pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
El proveedor sale de LLM_PROVIDER en el .env (openai | anthropic | mock): este archivo no cambia.
"""

import asyncio

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def main():
    try:
        manager = AsyncLLMManager()  # lee el .env
    except ValueError as error:  # ej.: falta la API key
        print(f"[error] {error}")
        return

    mensajes = [
        ChatMessage(role="system", content="Sos un profesor de física. Respondé en dos oraciones."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    model_config = ModelConfig(max_tokens=1000)

    print(f"--- Modo normal ({manager.provider}) ---")
    respuesta = await manager.generate(mensajes, model_config)
    print(f"[error] {respuesta.error}" if respuesta.error else respuesta.content)

    print(f"\n--- Modo streaming ({manager.provider}) ---")
    async for pedazo in manager.stream(mensajes, model_config):
        print(pedazo, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
