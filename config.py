"""Lee la configuración del archivo .env (como dotenv en Node)."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Le decimos de qué archivo leer las variables
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Cada atributo se llena con la variable del mismo nombre (LLM_PROVIDER, OPENAI_API_KEY, ...)
    llm_provider: str = "mock"  # openai | anthropic | mock

    openai_api_key: SecretStr | None = (
        None  # SecretStr: si lo imprimís muestra **********
    )
    openai_model: str = "gpt-6-luna"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"


# Creamos la configuración una sola vez; los demás archivos la importan
settings = Settings()
