"""AsyncLLMManager: elige el cliente según LLM_PROVIDER y maneja los errores.

Nunca deja escapar un error de red, rate limit o de la API: los devuelve como
mensaje controlado para que el programa siga.

Observabilidad: cada llamada deja logs en el logger "llm".
  INFO:  proveedor/modelo, ok o error, milisegundos, primer token (stream) y tokens consumidos.
  DEBUG: los mensajes enviados y el texto que respondió el modelo.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator

import anthropic
import openai

from llm.clientes.base import BaseLLMClient
from llm.clientes.cliente_anthropic import AnthropicClient
from llm.clientes.cliente_mock import MockClient
from llm.clientes.cliente_openai import OpenAIClient
from llm.config import Settings, settings
from llm.schemas import ChatMessage, ModelConfig, ModelResponse, Uso

log = logging.getLogger("llm")

RATE_LIMIT = (openai.RateLimitError, anthropic.RateLimitError)
RED = (openai.APIConnectionError, anthropic.APIConnectionError, TimeoutError)
ERRORES_TEMPORALES = RATE_LIMIT + RED  # vale la pena reintentar
ERRORES_API = (openai.APIError, anthropic.APIError)  # ej. key inválida: reintentar no sirve


def ms_desde(inicio: float) -> int:
    return round((time.perf_counter() - inicio) * 1000)


def describir(error: Exception) -> str:
    if isinstance(error, RATE_LIMIT):
        return "Límite de tasa alcanzado (429). Probá de nuevo en unos segundos."
    if isinstance(error, RED):
        return "Error de red o timeout: no se pudo hablar con el proveedor."
    return f"Error del proveedor: {type(error).__name__}"


class AsyncLLMManager:
    """Usar con `async with`: un solo cliente del SDK (y su pool de conexiones) para
    todas las llamadas, que se cierra al salir."""

    def __init__(self, config: Settings = settings):
        self.provider = config.llm_provider
        self.client = self.crear_cliente(config)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.client.close()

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
        self.log_pedido("generate", messages)
        inicio = time.perf_counter()
        resp = await self.generate_con_reintentos(messages, model_config, intentos, timeout)
        self.log_resultado("generate", inicio, resp.content, resp.uso, resp.error)
        return resp

    async def generate_con_reintentos(self, messages, model_config, intentos, timeout):
        error = None
        for intento in range(1, intentos + 1):
            try:
                async with asyncio.timeout(timeout):
                    return await self.client.generate(messages, model_config)
            except ERRORES_TEMPORALES as e:
                error = e
                log.warning("%s, intento %d de %d", type(e).__name__, intento, intentos)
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
        self.log_pedido("stream", messages)
        inicio = time.perf_counter()
        texto, uso, error, primer_token = [], None, None, None
        try:
            async for pedazo in self.client.stream(messages, model_config):
                if isinstance(pedazo, Uso):  # tokens consumidos: van al log, no afuera
                    uso = pedazo
                    continue
                if primer_token is None:
                    primer_token = ms_desde(inicio)
                texto.append(pedazo)
                yield pedazo
        except ERRORES_TEMPORALES + ERRORES_API as e:
            # shortcut: sin reintento, porque los tokens ya mostrados no se pueden deshacer
            error = describir(e)
            yield f"\n[error] {error}"
        finally:
            self.log_resultado("stream", inicio, "".join(texto), uso, error, primer_token)

    def log_pedido(self, metodo, messages):
        enviado = json.dumps([m.model_dump() for m in messages], ensure_ascii=False)
        log.debug("%s %s/%s pedido=%s", metodo, self.provider, self.client.model, enviado)

    def log_resultado(self, metodo, inicio, texto, uso, error, primer_token=None):
        quien = f"{metodo} {self.provider}/{self.client.model}"
        if error:
            log.error("%s error %d ms | %s", quien, ms_desde(inicio), error)
            return
        ttft = f" | primer_token={primer_token} ms" if primer_token is not None else ""
        tokens = (
            f"tokens_in={uso.input_tokens} tokens_out={uso.output_tokens}"
            if uso
            else "tokens=sin_dato"
        )
        log.info("%s ok %d ms%s | %s", quien, ms_desde(inicio), ttft, tokens)
        log.debug("%s respuesta=%s", quien, json.dumps(texto, ensure_ascii=False))
