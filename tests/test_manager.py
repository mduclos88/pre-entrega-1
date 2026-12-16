"""Tests sin internet ni API keys. Correr:  python -m unittest"""

import unittest
from unittest.mock import AsyncMock, patch

import anthropic
import httpx2 as httpx  # los SDK usan httpx2 para sus requests
import openai
from pydantic import ValidationError

from llm.clientes.base import BaseLLMClient
from llm.clientes.cliente_anthropic import AnthropicClient
from llm.clientes.cliente_mock import MockClient
from llm.clientes.cliente_openai import OpenAIClient
from llm.config import Settings
from llm.manager import AsyncLLMManager
from llm.prompts import cargar_prompt
from llm.schemas import ChatMessage, ModelConfig

PEDIDO = httpx.Request("POST", "https://api.test")
MENSAJES = [ChatMessage(role="user", content="¿Qué es la entropía?")]


def error_rate_limit():
    return openai.RateLimitError(
        "rate limit", response=httpx.Response(429, request=PEDIDO), body=None
    )


def error_red():
    return anthropic.APIConnectionError(request=PEDIDO)


def error_key_invalida():
    return openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=PEDIDO), body=None
    )


def config(**kwargs):
    return Settings(_env_file=None, **kwargs)  # no lee el .env real


class ClienteQueFalla(BaseLLMClient):
    """Falla en generate; en stream manda un token y después falla."""

    def __init__(self, error):
        self.error = error
        self.llamadas = 0

    async def generate(self, messages, model_config):
        self.llamadas += 1
        raise self.error

    async def stream(self, messages, model_config):
        yield "hola "
        raise self.error


class TestSchemas(unittest.TestCase):
    def test_temperatura_fuera_de_rango(self):
        with self.assertRaises(ValidationError):
            ModelConfig(temperature=2.5)

    def test_max_tokens_debe_ser_mayor_que_cero(self):
        with self.assertRaises(ValidationError):
            ModelConfig(max_tokens=0)

    def test_rol_invalido(self):
        with self.assertRaises(ValidationError):
            ChatMessage(role="robot", content="hola")


class TestEleccionDeCliente(unittest.TestCase):
    def test_openai(self):
        m = AsyncLLMManager(config(llm_provider="openai", openai_api_key="sk-test"))
        self.assertIsInstance(m.client, OpenAIClient)

    def test_anthropic(self):
        m = AsyncLLMManager(
            config(llm_provider="anthropic", anthropic_api_key="sk-ant-test")
        )
        self.assertIsInstance(m.client, AnthropicClient)

    def test_mock(self):
        self.assertIsInstance(
            AsyncLLMManager(config(llm_provider="mock")).client, MockClient
        )

    def test_falta_la_key(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            AsyncLLMManager(config(llm_provider="openai"))

    def test_proveedor_desconocido(self):
        with self.assertRaisesRegex(ValueError, "desconocido"):
            AsyncLLMManager(config(llm_provider="gemini"))


@patch("llm.manager.asyncio.sleep", new_callable=AsyncMock)  # sin esperas reales
class TestErrores(unittest.IsolatedAsyncioTestCase):
    def manager_con(self, cliente):
        m = AsyncLLMManager(config(llm_provider="mock"))
        m.client = cliente
        return m

    async def test_generate_reintenta_ante_rate_limit_y_no_rompe(self, _sleep):
        cliente = ClienteQueFalla(error_rate_limit())
        resp = await self.manager_con(cliente).generate(MENSAJES, ModelConfig())
        self.assertEqual(cliente.llamadas, 3)
        self.assertEqual(resp.content, "")
        self.assertIn("tasa", resp.error)

    async def test_generate_no_reintenta_key_invalida(self, _sleep):
        cliente = ClienteQueFalla(error_key_invalida())
        resp = await self.manager_con(cliente).generate(MENSAJES, ModelConfig())
        self.assertEqual(cliente.llamadas, 1)
        self.assertIn("AuthenticationError", resp.error)

    async def test_stream_error_de_red_devuelve_mensaje_controlado(self, _sleep):
        m = self.manager_con(ClienteQueFalla(error_red()))
        pedazos = [p async for p in m.stream(MENSAJES, ModelConfig())]
        self.assertEqual(pedazos[0], "hola ")
        self.assertIn("red", pedazos[-1])

    async def test_generate_ok_con_mock(self, _sleep):
        resp = await AsyncLLMManager(config(llm_provider="mock")).generate(
            MENSAJES, ModelConfig()
        )
        self.assertIsNone(resp.error)
        self.assertIn("entropía", resp.content)


class TestObservabilidad(unittest.IsolatedAsyncioTestCase):
    async def test_generate_loguea_tiempo_tokens_y_contenido(self):
        m = AsyncLLMManager(config(llm_provider="mock"))
        with self.assertLogs("llm", level="DEBUG") as logs:
            resp = await m.generate(MENSAJES, ModelConfig())
        salida = "\n".join(logs.output)
        self.assertIsNotNone(resp.uso)
        self.assertRegex(salida, r"generate mock/mock ok \d+ ms")
        self.assertIn(f"tokens_in={resp.uso.input_tokens}", salida)
        self.assertIn(f"tokens_out={resp.uso.output_tokens}", salida)
        self.assertIn("¿Qué es la entropía?", salida)  # lo que se mandó
        self.assertIn(resp.content, salida)  # lo que respondió

    async def test_stream_solo_devuelve_texto_y_loguea_primer_token(self):
        m = AsyncLLMManager(config(llm_provider="mock"))
        with self.assertLogs("llm", level="INFO") as logs:
            pedazos = [p async for p in m.stream(MENSAJES, ModelConfig())]
        self.assertTrue(all(isinstance(p, str) for p in pedazos))
        self.assertRegex(
            "\n".join(logs.output),
            r"stream mock/mock ok \d+ ms \| primer_token=\d+ ms \| tokens_in=\d+ tokens_out=\d+",
        )

    @patch("llm.manager.asyncio.sleep", new_callable=AsyncMock)
    async def test_error_queda_logueado(self, _sleep):
        m = AsyncLLMManager(config(llm_provider="mock"))
        m.client = ClienteQueFalla(error_key_invalida())
        with self.assertLogs("llm", level="ERROR") as logs:
            await m.generate(MENSAJES, ModelConfig())
        self.assertIn("AuthenticationError", "\n".join(logs.output))


class TestPrompts(unittest.TestCase):
    def test_carga_prompt_de_la_carpeta(self):
        texto = cargar_prompt("pregunta_entropia")
        self.assertIn("entropía", texto)
        self.assertFalse(texto.endswith("\n"))

    def test_prompt_inexistente(self):
        with self.assertRaises(FileNotFoundError):
            cargar_prompt("no_existe")


class TestConexion(unittest.IsolatedAsyncioTestCase):
    async def test_async_with_cierra_el_cliente_del_sdk(self):
        for cfg in (
            config(llm_provider="openai", openai_api_key="sk-test"),
            config(llm_provider="anthropic", anthropic_api_key="sk-ant-test"),
        ):
            async with AsyncLLMManager(cfg) as m:
                sdk = m.client.client  # un solo cliente del SDK por manager
                self.assertFalse(sdk.is_closed())
            self.assertTrue(sdk.is_closed())

    async def test_mock_tambien_se_puede_cerrar(self):
        async with AsyncLLMManager(config(llm_provider="mock")):
            pass


if __name__ == "__main__":
    unittest.main()
