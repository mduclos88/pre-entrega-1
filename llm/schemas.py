"""Modelos de datos con Pydantic: validan la entrada antes de llamar a la API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Configuración del pedido al modelo."""

    # None = no se manda: los modelos nuevos de OpenAI solo aceptan 1 y Anthropic ya no la acepta
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=300, gt=0)


class Uso(BaseModel):
    """Tokens consumidos en una llamada."""

    input_tokens: int = 0
    output_tokens: int = 0


class ModelResponse(BaseModel):
    """Respuesta con el mismo formato venga de OpenAI, Anthropic o el mock."""

    provider: str
    content: str
    error: str | None = None  # si algo falló, el motivo; content queda vacío
    uso: Uso | None = None
