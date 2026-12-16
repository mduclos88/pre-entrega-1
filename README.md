# Pre-entrega 1: Unified Async LLM Client

Cliente asíncrono que habla con OpenAI o Anthropic a través de una misma interfaz. El proveedor se elige con una variable del `.env`, sin tocar el código.

## Qué incluye

| Archivo | Qué hace |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage` (role, content), `ModelConfig` (temperature de 0 a 2, `max_tokens` > 0) y `ModelResponse` |
| `base.py` | Clase abstracta `BaseLLMClient` con `async def generate()` y `async def stream()` |
| `cliente_openai.py` | `OpenAIClient`, usa `AsyncOpenAI` |
| `cliente_anthropic.py` | `AnthropicClient`, usa `AsyncAnthropic` |
| `cliente_mock.py` | `MockClient`, respuesta fija para probar sin API key |
| `config.py` | Lee el `.env` con `pydantic-settings` |
| `manager.py` | `AsyncLLMManager`: elige el cliente según `LLM_PROVIDER` y maneja los errores |
| `main.py` | Pregunta "¿Qué es la entropía?" en modo normal y en streaming |
| `tests/` | Tests sin internet ni keys |

## Cómo correrlo

Requiere Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # Mac/Linux: cp .env.example .env
python main.py
```

Corré `python main.py` desde esta carpeta: el `.env` se busca en la carpeta actual.

## Variables de entorno

| Variable | Valores | Obligatoria |
|---|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic` o `mock` | No (default `mock`) |
| `OPENAI_API_KEY` | key de OpenAI | Si `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | nombre del modelo | No (default `gpt-6-luna`) |
| `ANTHROPIC_API_KEY` | key de Anthropic | Si `LLM_PROVIDER=anthropic` |
| `ANTHROPIC_MODEL` | nombre del modelo | No (default `claude-haiku-5-5`) |

Para cambiar de proveedor, editá `LLM_PROVIDER` y volvé a correr `main.py`.

## Manejo de errores

`AsyncLLMManager` nunca deja que un error de la API corte el programa:

- `generate()`: ante rate limit (429), error de red o timeout (30 s), reintenta hasta 3 veces esperando 2 y 4 segundos. Ante un error que no se arregla reintentando (por ejemplo, una API key inválida), corta enseguida. En ambos casos devuelve un `ModelResponse` con `content` vacío y el motivo en `error`.
- `stream()`: si falla a mitad de camino, el último fragmento es un mensaje `[error] ...`. No reintenta, porque los tokens ya mostrados no se pueden deshacer.

## Tests

```powershell
python -m unittest -v
```

Cubren la validación de los schemas, la elección del cliente según `LLM_PROVIDER` y el manejo de errores (rate limit, red y key inválida) con clientes falsos.
