"""AsyncLLMManager: elige el cliente según LLM_PROVIDER y maneja los errores.

Nunca deja escapar un error de red, rate limit o de la API: los devuelve como
mensaje controlado para que el programa siga.
"""

import asyncio
from collections.abc import AsyncIterator

import anthropic
import openai

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import Settings, settings
from schemas import ChatMessage, ModelConfig, ModelResponse

RATE_LIMIT = (openai.RateLimitError, anthropic.RateLimitError)
RED = (openai.APIConnectionError, anthropic.APIConnectionError, TimeoutError)
ERRORES_TEMPORALES = RATE_LIMIT + RED  # vale la pena reintentar
ERRORES_API = (openai.APIError, anthropic.APIError)  # ej. key inválida: reintentar no sirve


def describir(error: Exception) -> str:
    if isinstance(error, RATE_LIMIT):
        return "Límite de tasa alcanzado (429). Probá de nuevo en unos segundos."
    if isinstance(error, RED):
        return "Error de red o timeout: no se pudo hablar con el proveedor."
    return f"Error del proveedor: {type(error).__name__}"


class AsyncLLMManager:
    def __init__(self, config: Settings = settings):
        self.provider = config.llm_provider
        self.client = self.crear_cliente(config)

    @staticmethod
    def crear_cliente(config: Settings) -> BaseLLMClient:
        if config.llm_provider == "openai":
            if not config.openai_api_key:
                raise ValueError("Falta OPENAI_API_KEY en el .env")
            return OpenAIClient(
                config.openai_api_key.get_secret_value(), config.openai_model
            )
        if config.llm_provider == "anthropic":
            if not config.anthropic_api_key:
                raise ValueError("Falta ANTHROPIC_API_KEY en el .env")
            return AnthropicClient(
                config.anthropic_api_key.get_secret_value(), config.anthropic_model
            )
        if config.llm_provider == "mock":
            return MockClient()
        raise ValueError(
            f"Proveedor desconocido: {config.llm_provider}. Usá openai, anthropic o mock"
        )

    async def generate(
        self,
        messages: list[ChatMessage],
        model_config: ModelConfig,
        intentos: int = 3,
        timeout: float = 30,
    ) -> ModelResponse:
        """Respuesta completa. Reintenta errores temporales esperando 2, 4... segundos."""
        error = None
        for intento in range(1, intentos + 1):
            try:
                async with asyncio.timeout(timeout):
                    return await self.client.generate(messages, model_config)
            except ERRORES_TEMPORALES as e:
                error = e
                print(f"[aviso] {type(e).__name__}, intento {intento} de {intentos}")
                if intento < intentos:
                    await asyncio.sleep(2**intento)
            except ERRORES_API as e:
                error = e
                break
        return ModelResponse(provider=self.provider, content="", error=describir(error))

    async def stream(
        self, messages: list[ChatMessage], model_config: ModelConfig
    ) -> AsyncIterator[str]:
        """Tokens a medida que llegan. Si algo falla, el último pedazo es el mensaje de error."""
        try:
            async for pedazo in self.client.stream(messages, model_config):
                yield pedazo
        except ERRORES_TEMPORALES + ERRORES_API as e:
            # shortcut: sin reintento, porque los tokens ya mostrados no se pueden deshacer
            yield f"\n[error] {describir(e)}"
