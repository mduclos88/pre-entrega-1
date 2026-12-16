"""Pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
El proveedor sale de LLM_PROVIDER en el .env (openai | anthropic | mock): este archivo no cambia.
"""

import asyncio
import logging
from pathlib import Path

from llm.manager import AsyncLLMManager
from llm.prompts import cargar_prompt
from llm.schemas import ChatMessage, ModelConfig


def configurar_logs():
    """Consola: resumen (INFO). logs/llm.log: además lo enviado y lo respondido (DEBUG)."""
    carpeta = Path(__file__).parent / "logs"
    carpeta.mkdir(exist_ok=True)
    formato = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    consola = logging.StreamHandler()
    consola.setLevel(logging.INFO)
    # el log del stream llega justo después del último token, sin salto de línea
    consola.setFormatter(logging.Formatter("\n%(asctime)s %(levelname)s %(message)s"))
    archivo = logging.FileHandler(carpeta / "llm.log", encoding="utf-8")
    log = logging.getLogger("llm")
    log.setLevel(logging.DEBUG)
    archivo.setFormatter(formato)
    log.addHandler(consola)
    log.addHandler(archivo)


async def main():
    try:
        manager = AsyncLLMManager()  # lee el .env
    except ValueError as error:  # ej.: falta la API key
        print(f"[error] {error}")
        return

    mensajes = [
        ChatMessage(role="system", content=cargar_prompt("profesor_fisica")),
        ChatMessage(role="user", content=cargar_prompt("pregunta_entropia")),
    ]
    model_config = ModelConfig(max_tokens=1000)

    async with manager:  # las dos llamadas usan la misma conexión; se cierra al salir
        print(f"--- Modo normal ({manager.provider}) ---")
        respuesta = await manager.generate(mensajes, model_config)
        print(f"[error] {respuesta.error}" if respuesta.error else respuesta.content)

        print(f"\n--- Modo streaming ({manager.provider}) ---")
        async for pedazo in manager.stream(mensajes, model_config):
            print(pedazo, end="", flush=True)
        print()


if __name__ == "__main__":
    configurar_logs()
    asyncio.run(main())
