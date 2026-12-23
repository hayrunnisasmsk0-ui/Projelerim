"""Ollama istemcisi için ağ çağrısı yapmayan sahte yanıt testleri."""

import json
import unittest

import requests

from src.llm import (
    OllamaAPIError,
    OllamaClient,
    OllamaConfig,
    OllamaConnectionError,
    OllamaJSONValidationError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    diagnostic_error_record,
)


class FakeResponse:
    """requests.Response için testlerde gereken küçük taklit."""

    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    """Ollama HTTP trafiğini yerel sahte yanıtlarla karşılar."""

    def __init__(self, response=None, exception=None):
        self.response = response
        self.exception = exception
        self.calls = []

    def request(self, method, url, timeout=None, **kwargs):
        self.calls.append({"method": method, "url": url, "timeout": timeout, **kwargs})
        if self.exception:
            raise self.exception
        return self.response


def make_client(response=None, exception=None):
    config = OllamaConfig(request_timeout=3.0)
    return OllamaClient(config=config, session=FakeSession(response, exception))


class OllamaClientTests(unittest.TestCase):
    def test_config_defaults(self):
        config = OllamaConfig()
        self.assertEqual(config.base_url, "http://localhost:11434")
        self.assertEqual(config.model, "gemma4:12b")
        self.assertEqual(config.temperature, 0.0)
        self.assertFalse(config.streaming)

    def test_check_connection_and_list_models(self):
        client = make_client(FakeResponse({"version": "0.40.21"}))
        self.assertEqual(client.check_connection(), {"version": "0.40.21"})

        client = make_client(FakeResponse({"models": [{"name": "gemma4:12b"}]}))
        self.assertTrue(client.is_model_installed())

    def test_chat_sends_non_streaming_json_and_converts_metadata(self):
        payload = {
            "model": "gemma4:12b",
            "message": {"role": "assistant", "content": "Merhaba"},
            "prompt_eval_count": 12,
            "eval_count": 3,
            "total_duration": 2_000_000_000,
            "load_duration": 500_000_000,
            "prompt_eval_duration": 250_000_000,
            "eval_duration": 750_000_000,
        }
        client = make_client(FakeResponse(payload))
        result = client.chat("Sistem", "Kullanıcı", context_length=2048)
        request = client._session.calls[0]

        self.assertEqual(result.content, "Merhaba")
        self.assertEqual(result.content_status, "successful_content")
        self.assertIsNone(result.thinking)
        self.assertIsNone(result.thinking_present)
        self.assertIsNone(result.done)
        self.assertIsNone(result.done_reason)
        self.assertEqual(result.metadata.prompt_eval_count, 12)
        self.assertEqual(result.metadata.eval_count, 3)
        self.assertEqual(result.metadata.total_duration_seconds, 2.0)
        self.assertEqual(result.metadata.load_duration_seconds, 0.5)
        self.assertEqual(result.metadata.prompt_eval_duration_seconds, 0.25)
        self.assertEqual(result.metadata.eval_duration_seconds, 0.75)
        self.assertGreaterEqual(result.metadata.request_duration_seconds, 0.0)
        self.assertEqual(request["url"], "http://localhost:11434/api/chat")
        self.assertFalse(request["json"]["stream"])
        self.assertEqual(request["json"]["options"]["num_ctx"], 2048)

    def test_missing_metadata_remains_none(self):
        client = make_client(FakeResponse({"message": {}}))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertIsNone(result.content)
        self.assertEqual(result.content_status, "empty_content")
        self.assertIsNone(result.thinking)
        self.assertIsNone(result.thinking_present)
        self.assertIsNone(result.done)
        self.assertIsNone(result.done_reason)
        self.assertIsNone(result.metadata.eval_count)
        self.assertIsNone(result.metadata.eval_duration_seconds)

    def test_think_false_is_sent_to_api(self):
        client = make_client(FakeResponse({"message": {"content": "Kısa yanıt"}}))
        client.chat("Sistem", "Kullanıcı", think=False)
        self.assertIn("think", client._session.calls[0]["json"])
        self.assertIs(client._session.calls[0]["json"]["think"], False)

    def test_think_true_is_sent_to_api(self):
        client = make_client(FakeResponse({"message": {"content": "Yanıt"}}))
        client.chat("Sistem", "Kullanıcı", think=True)
        self.assertIs(client._session.calls[0]["json"]["think"], True)

    def test_default_think_none_is_omitted_from_api_request(self):
        client = make_client(FakeResponse({"message": {"content": "Yanıt"}}))
        client.chat("Sistem", "Kullanıcı")
        self.assertNotIn("think", client._session.calls[0]["json"])

    def test_chat_json_passes_explicit_think_option(self):
        client = make_client(FakeResponse({"message": {"content": '{"ok": true}'}}))
        client.chat_json("Sistem", "Kullanıcı", think=False)
        self.assertIs(client._session.calls[0]["json"]["think"], False)

    def test_invalid_think_value_is_rejected_before_request(self):
        client = make_client(FakeResponse({"message": {"content": "unused"}}))
        with self.assertRaises(ValueError):
            client.chat("Sistem", "Kullanıcı", think="false")
        self.assertEqual(client._session.calls, [])

    def test_whitespace_only_visible_content_is_empty(self):
        client = make_client(FakeResponse({"message": {"content": " \n\t "}}))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertEqual(result.content, " \n\t ")
        self.assertEqual(result.content_status, "empty_content")

    def test_thinking_only_is_separate_from_empty_visible_content(self):
        client = make_client(FakeResponse({
            "message": {"content": "", "thinking": "Dahili düşünce"},
            "done": True,
            "done_reason": "stop",
        }))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertEqual(result.content, "")
        self.assertEqual(result.content_status, "empty_content")
        self.assertEqual(result.thinking, "Dahili düşünce")
        self.assertTrue(result.thinking_present)
        self.assertEqual(result.thinking_character_count, len("Dahili düşünce"))

    def test_thinking_and_visible_content_remain_separate(self):
        client = make_client(FakeResponse({
            "message": {"content": "Görünür yanıt", "thinking": "Ayrı düşünce"},
        }))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertEqual(result.content, "Görünür yanıt")
        self.assertEqual(result.thinking, "Ayrı düşünce")
        self.assertEqual(result.content_status, "successful_content")
        self.assertNotIn(result.thinking, result.content)

    def test_done_and_done_reason_are_captured_when_present(self):
        client = make_client(FakeResponse({
            "message": {"content": "Tamam."}, "done": True, "done_reason": "stop"
        }))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertTrue(result.done)
        self.assertEqual(result.done_reason, "stop")

    def test_missing_done_reason_remains_none(self):
        client = make_client(FakeResponse({"message": {"content": "Tamam.", "thinking": ""}, "done": True}))
        result = client.chat("Sistem", "Kullanıcı")
        self.assertTrue(result.done)
        self.assertIsNone(result.done_reason)
        self.assertTrue(result.thinking_present)
        self.assertEqual(result.thinking_character_count, 0)

    def test_diagnostic_record_omits_thinking_text(self):
        client = make_client(FakeResponse({
            "model": "gemma4:12b",
            "message": {"content": "Yanıt", "thinking": "gizli metin"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 4,
            "eval_count": 2,
            "total_duration": 1_000_000_000,
        }))
        result = client.chat("Sistem", "Kullanıcı")
        record = result.to_diagnostic_record()
        self.assertEqual(record["visible_content"], "Yanıt")
        self.assertTrue(record["api_request_completed"])
        self.assertEqual(record["content_status"], "successful_content")
        self.assertTrue(record["thinking_present"])
        self.assertEqual(record["thinking_character_count"], len("gizli metin"))
        self.assertNotIn("thinking", record)
        self.assertNotIn("gizli metin", repr(record))
        self.assertEqual(record["done_reason"], "stop")
        self.assertEqual(record["prompt_eval_count"], 4)
        self.assertEqual(record["total_duration"], 1.0)
        self.assertIn("error_type", record)

    def test_diagnostic_error_record_contains_type_without_raw_error_text(self):
        error = ValueError("sensitive details")
        record = diagnostic_error_record("gemma4:12b", error)
        self.assertEqual(record["error_type"], "ValueError")
        self.assertFalse(record["api_request_completed"])
        self.assertIsNone(record["content_status"])
        self.assertIsNone(record["done_reason"])
        self.assertNotIn("sensitive details", repr(record))

    def test_chat_json_parses_and_validates_schema(self):
        client = make_client(FakeResponse({"message": {"content": '{"risk": "low"}'}}))
        schema = {
            "type": "object",
            "properties": {"risk": {"type": "string"}},
            "required": ["risk"],
            "additionalProperties": False,
        }
        result = client.chat_json("Sistem", "Kullanıcı", schema=schema)
        self.assertEqual(result.data, {"risk": "low"})
        self.assertEqual(client._session.calls[0]["json"]["format"], schema)

    def test_invalid_json_fails(self):
        client = make_client(FakeResponse({"message": {"content": "bu JSON değil"}}))
        with self.assertRaises(OllamaJSONValidationError):
            client.chat_json("Sistem", "Kullanıcı")

    def test_schema_mismatch_fails(self):
        client = make_client(FakeResponse({"message": {"content": '{"risk": 4}'}}))
        with self.assertRaises(OllamaJSONValidationError):
            client.chat_json(
                "Sistem", "Kullanıcı",
                schema={"type": "object", "properties": {"risk": {"type": "string"}}, "required": ["risk"]},
            )

    def test_connection_and_timeout_errors_are_distinct(self):
        client = make_client(exception=requests.exceptions.ConnectionError())
        with self.assertRaises(OllamaConnectionError):
            client.check_connection()

        client = make_client(exception=requests.exceptions.Timeout())
        with self.assertRaises(OllamaTimeoutError):
            client.check_connection()

    def test_missing_model_has_specific_error(self):
        client = make_client(FakeResponse({"error": "model 'gemma4:12b' not found"}, status_code=404))
        with self.assertRaises(OllamaModelNotFoundError):
            client.chat("Sistem", "Kullanıcı")

    def test_invalid_api_payload_is_reported(self):
        client = make_client(FakeResponse("not-json"))
        with self.assertRaises(OllamaAPIError):
            client.check_connection()


if __name__ == "__main__":
    unittest.main()
