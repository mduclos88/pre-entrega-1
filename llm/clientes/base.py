"""El contrato que cumplen todos los clientes."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from llm.schemas import ChatMessage, ModelConfig, ModelResponse, Uso


class BaseLLMClient(ABC):
    model: str = "desconocido"

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], model_config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], model_config: ModelConfig
    ) -> AsyncIterator[str | Uso]:
        """Devuelve los tokens a medida que llegan (generador asíncrono).

        Al final puede entregar un `Uso` con los tokens consumidos; el manager lo
        usa para los logs y no lo pasa afuera.
        """

    async def close(self) -> None:
        """Cierra las conexiones abiertas. Por defecto no hay nada que cerrar."""
