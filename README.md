# Pre-entrega 1: Unified Async LLM Client

Cliente asíncrono que habla con OpenAI o Anthropic a través de una misma interfaz. El proveedor se elige con una variable del `.env`, sin tocar el código.

## Estructura

```
pre-entrega-1/
├── main.py                  # pregunta "¿Qué es la entropía?" en modo normal y en streaming
├── llm/
│   ├── config.py            # lee el .env con pydantic-settings
│   ├── schemas.py           # ChatMessage, ModelConfig y ModelResponse (Pydantic)
│   ├── manager.py           # AsyncLLMManager: elige el cliente y maneja los errores
│   ├── prompts.py           # cargar_prompt(): lee un .txt de prompts/
│   └── clientes/
│       ├── base.py              # BaseLLMClient: generate() y stream() abstractos
│       ├── cliente_openai.py    # OpenAIClient, usa AsyncOpenAI
│       ├── cliente_anthropic.py # AnthropicClient, usa AsyncAnthropic
│       └── cliente_mock.py      # MockClient, respuesta fija para probar sin API key
├── logs/llm.log             # se crea al correr main.py (no se sube a git)
├── prompts/                 # los prompts que se mandan, uno por archivo
│   ├── profesor_fisica.txt  # mensaje system
│   └── pregunta_entropia.txt
└── tests/                   # tests sin internet ni keys
```

`ModelConfig` valida `temperature` entre 0 y 2 y `max_tokens` mayor que 0.

Para cambiar lo que se le pregunta al modelo, editá los `.txt` de `prompts/`: no hace falta tocar código.

## Conexiones

`AsyncLLMManager` se usa con `async with`. Cada cliente crea un único `AsyncOpenAI` o `AsyncAnthropic`, y todas las llamadas (`generate()` y `stream()`) reusan su pool de conexiones HTTP. Al salir del `async with`, la conexión se cierra.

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

## Observabilidad

Cada llamada de `AsyncLLMManager` queda registrada en el logger `llm`:

| Dónde | Qué muestra |
|---|---|
| Consola (INFO) | Proveedor y modelo, ok o error, duración en ms, primer token (stream) y tokens consumidos |
| `logs/llm.log` (DEBUG) | Lo mismo, más los mensajes enviados y el texto completo de la respuesta |

Ejemplo de consola:

```
INFO generate openai/gpt-6-luna ok 2442 ms | tokens_in=31 tokens_out=107
INFO stream openai/gpt-6-luna ok 1586 ms | primer_token=1099 ms | tokens_in=31 tokens_out=106
ERROR generate anthropic/claude-haiku-5-5 error 290 ms | Error del proveedor: AuthenticationError
```

Los tokens salen de lo que informa cada proveedor (en streaming, OpenAI con `stream_options={"include_usage": True}` y Anthropic con `get_final_message()`). El cliente `mock` cuenta palabras como si fueran tokens.

## Manejo de errores

`AsyncLLMManager` nunca deja que un error de la API corte el programa:

- `generate()`: ante rate limit (429), error de red o timeout (30 s), reintenta hasta 3 veces esperando 2 y 4 segundos. Ante un error que no se arregla reintentando (por ejemplo, una API key inválida), corta enseguida. En ambos casos devuelve un `ModelResponse` con `content` vacío y el motivo en `error`.
- `stream()`: si falla a mitad de camino, el último fragmento es un mensaje `[error] ...`. No reintenta, porque los tokens ya mostrados no se pueden deshacer.

## Tests

```powershell
python -m unittest -v
```

Cubren la validación de los schemas, la elección del cliente según `LLM_PROVIDER` y el manejo de errores (rate limit, red y key inválida) con clientes falsos.
