"""El contrato que cumplen todos los clientes."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], model_config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa de una vez."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], model_config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve los tokens a medida que llegan (generador asíncrono)."""
