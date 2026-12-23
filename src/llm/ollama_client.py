"""Ollama'nın yerel HTTP API'si için yeniden kullanılabilir istemci."""

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Union

import requests
from jsonschema import ValidationError as JSONSchemaValidationError
from jsonschema import validate as validate_json_schema

from .llm_config import OllamaConfig

JSONSchema = Mapping[str, Any]


class OllamaError(RuntimeError):
    """Ollama istemcisinin temel hata türü."""


class OllamaConnectionError(OllamaError):
    """Yerel Ollama servisine bağlanılamadığında oluşur."""


class OllamaTimeoutError(OllamaError):
    """Ollama isteği yapılandırılmış zaman aşımını geçtiğinde oluşur."""


class OllamaModelNotFoundError(OllamaError):
    """İstenen model Ollama'da bulunmadığında oluşur."""


class OllamaAPIError(OllamaError):
    """Ollama geçersiz veya başarısız bir API yanıtı verdiğinde oluşur."""


class OllamaJSONValidationError(OllamaError):
    """Model yanıtı JSON değilse veya verilen JSON Schema'yı karşılamazsa oluşur."""


@dataclass(frozen=True)
class RequestMetadata:
    """Yanıttan alınan token/süre bilgileri ve Python'ın ölçtüğü toplam süre.

    Ollama süreleri nanosecond'dan saniyeye çevrilir. Servisin sağlamadığı
    değerler None kalır.
    """

    prompt_eval_count: Optional[int]
    eval_count: Optional[int]
    total_duration_seconds: Optional[float]
    load_duration_seconds: Optional[float]
    prompt_eval_duration_seconds: Optional[float]
    eval_duration_seconds: Optional[float]
    request_duration_seconds: float


@dataclass(frozen=True)
class ChatResult:
    """Ayrıştırılmış chat yanıtı ve tanılama metaverisi.

    `thinking` modelin ayrı düşünme alanıdır; `content` görünür yanıt alanıdır.
    Thinking hiçbir zaman görünür yanıtın içine eklenmez.
    """

    content: Optional[str]
    model: str
    metadata: RequestMetadata
    thinking: Optional[str] = None
    done: Optional[bool] = None
    done_reason: Optional[str] = None

    @property
    def content_status(self) -> str:
        """Görünür yanıt metni olup olmadığını sınıflandır."""
        if isinstance(self.content, str) and self.content.strip():
            return "successful_content"
        return "empty_content"

    @property
    def thinking_present(self) -> Optional[bool]:
        """Thinking alanı varsa True, yanıt alanı eksikse None döndür."""
        return True if self.thinking is not None else None

    @property
    def thinking_character_count(self) -> Optional[int]:
        """Varsa thinking metninin karakter sayısını içerik metnini açığa çıkarmadan ver."""
        return len(self.thinking) if self.thinking is not None else None

    def to_diagnostic_record(self, error_type: Optional[str] = None) -> Dict[str, Any]:
        """Gizlilik odaklı kayıt döndür; thinking metnini hiçbir zaman içermez.

        Ollama'nın süre değerleri bu kayıtta saniye cinsindendir. Ham API yanıtı
        veya prompt içeriği kaydedilmez.
        """
        return {
            "model": self.model,
            "api_request_completed": True,
            "visible_content": self.content,
            "content_status": self.content_status,
            "thinking_present": self.thinking_present,
            "thinking_character_count": self.thinking_character_count,
            "done": self.done,
            "done_reason": self.done_reason,
            "prompt_eval_count": self.metadata.prompt_eval_count,
            "eval_count": self.metadata.eval_count,
            "total_duration": self.metadata.total_duration_seconds,
            "load_duration": self.metadata.load_duration_seconds,
            "prompt_eval_duration": self.metadata.prompt_eval_duration_seconds,
            "eval_duration": self.metadata.eval_duration_seconds,
            "python_request_duration": self.metadata.request_duration_seconds,
            "error_type": error_type,
        }


def diagnostic_error_record(
    model: str,
    error: BaseException,
    python_request_duration: Optional[float] = None,
) -> Dict[str, Any]:
    """Başarısız isteği, yanıt içeriği uydurmadan tanılama şemasına dönüştür."""
    return {
        "model": model,
        "api_request_completed": False,
        "visible_content": None,
        "content_status": None,
        "thinking_present": None,
        "thinking_character_count": None,
        "done": None,
        "done_reason": None,
        "prompt_eval_count": None,
        "eval_count": None,
        "total_duration": None,
        "load_duration": None,
        "prompt_eval_duration": None,
        "eval_duration": None,
        "python_request_duration": python_request_duration,
        "error_type": type(error).__name__,
    }


@dataclass(frozen=True)
class StructuredChatResult:
    """Şema doğrulamasından geçmiş JSON içeriği ve ham model yanıtı."""

    data: Any
    raw_response: str
    model: str
    metadata: RequestMetadata


JSONFormat = Union[str, JSONSchema]


class OllamaClient:
    """Ollama `/api/chat`, `/api/version` ve `/api/tags` endpoint'lerine bağlanır."""

    def __init__(
        self,
        config: Optional[OllamaConfig] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config or OllamaConfig()
        self._session = session or requests.Session()

    def check_connection(self) -> Dict[str, Any]:
        """Servis bağlantısını kontrol edip `/api/version` yanıtını döndür."""
        payload = self._request_json("GET", "/api/version")
        if not isinstance(payload, dict) or not isinstance(payload.get("version"), str):
            raise OllamaAPIError("Ollama sürüm endpoint'i beklenen biçimde yanıt vermedi.")
        return payload

    def list_models(self) -> List[Dict[str, Any]]:
        """Kurulu modellerin Ollama tarafından döndürülen ayrıntılarını listele."""
        payload = self._request_json("GET", "/api/tags")
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list) or not all(isinstance(item, dict) for item in models):
            raise OllamaAPIError("Ollama model listesi beklenen biçimde yanıt vermedi.")
        return models

    def is_model_installed(self, model: Optional[str] = None) -> bool:
        """Model etiketinin kurulu modeller arasında olup olmadığını denetle."""
        requested = model or self.config.model
        return any(
            item.get("name") == requested or item.get("model") == requested
            for item in self.list_models()
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: Optional[str] = None,
        json_format: Optional[JSONFormat] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        context_length: Optional[int] = None,
        think: Optional[bool] = None,
    ) -> ChatResult:
        """System/user mesajlarını gönder ve yanıt ile metaveriyi döndür.

        `json_format="json"` JSON modu; JSON Schema sözlüğü ise kısıtlı şema
        formatını ister. Streaming yapılandırması kapalı olmalıdır; bu istemci
        parça parça yanıt okumaz.
        """
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            raise TypeError("System ve user prompt değerleri metin olmalıdır.")
        if self.config.streaming:
            raise ValueError("Bu istemci streaming yanıtları desteklemiyor; OLLAMA_STREAMING=false olmalıdır.")

        selected_model = model or self.config.model
        selected_temperature = self.config.temperature if temperature is None else temperature
        selected_max_tokens = self.config.max_output_tokens if max_output_tokens is None else max_output_tokens
        if selected_max_tokens <= 0:
            raise ValueError("MAX_OUTPUT_TOKENS sıfırdan büyük olmalıdır.")
        if context_length is not None and context_length <= 0:
            raise ValueError("context_length sıfırdan büyük olmalıdır.")
        if think is not None and not isinstance(think, bool):
            raise ValueError("think yalnızca True, False veya None olabilir.")

        body: Dict[str, Any] = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": selected_temperature,
                "num_predict": selected_max_tokens,
            },
        }
        if context_length is not None:
            body["options"]["num_ctx"] = context_length
        if think is not None:
            body["think"] = think
        if json_format is not None:
            if json_format != "json" and not isinstance(json_format, Mapping):
                raise ValueError("json_format 'json' metni veya JSON Schema sözlüğü olmalıdır.")
            body["format"] = dict(json_format) if isinstance(json_format, Mapping) else json_format

        started = time.perf_counter()
        payload = self._request_json("POST", "/api/chat", json=body)
        request_duration = time.perf_counter() - started
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, dict):
            raise OllamaAPIError("Ollama chat yanıtında message nesnesi bulunamadı.")
        content = message.get("content")
        thinking = message.get("thinking")
        done = payload.get("done")
        done_reason = payload.get("done_reason")
        if content is not None and not isinstance(content, str):
            raise OllamaAPIError("Ollama chat yanıtındaki message.content alanı metin değil.")
        if thinking is not None and not isinstance(thinking, str):
            raise OllamaAPIError("Ollama chat yanıtındaki message.thinking alanı metin değil.")
        if done is not None and not isinstance(done, bool):
            raise OllamaAPIError("Ollama chat yanıtındaki done alanı boolean değil.")
        if done_reason is not None and not isinstance(done_reason, str):
            raise OllamaAPIError("Ollama chat yanıtındaki done_reason alanı metin değil.")
        response_model = payload.get("model", selected_model)
        if not isinstance(response_model, str):
            raise OllamaAPIError("Ollama chat yanıtındaki model alanı geçersiz.")

        return ChatResult(
            content=content,
            model=response_model,
            metadata=self._metadata(payload, request_duration),
            thinking=thinking,
            done=done,
            done_reason=done_reason,
        )

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        schema: Optional[JSONSchema] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        context_length: Optional[int] = None,
        think: Optional[bool] = None,
    ) -> StructuredChatResult:
        """JSON yanıtı iste, parse et ve opsiyonel JSON Schema ile doğrula."""
        result = self.chat(
            system_prompt,
            user_prompt,
            model=model,
            json_format=schema if schema is not None else "json",
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            context_length=context_length,
            think=think,
        )
        try:
            parsed = json.loads(result.content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise OllamaJSONValidationError("Ollama yanıtı geçerli JSON olarak çözümlenemedi.") from exc

        if schema is not None:
            try:
                validate_json_schema(instance=parsed, schema=dict(schema))
            except JSONSchemaValidationError as exc:
                raise OllamaJSONValidationError(
                    "Ollama JSON yanıtı verilen şemaya uymuyor: {}".format(exc.message)
                ) from exc

        return StructuredChatResult(
            data=parsed,
            raw_response=result.content,
            model=result.model,
            metadata=result.metadata,
        )

    def _request_json(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        """İstek gönder, bağlantı/timeout/API hatalarını Türkçe sınıflandır."""
        url = self.config.base_url + path
        try:
            response = self._session.request(
                method,
                url,
                timeout=self.config.request_timeout,
                **kwargs
            )
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError(
                "Ollama isteği zaman aşımına uğradı ({} saniye).".format(self.config.request_timeout)
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(
                "Ollama servisine bağlanılamadı. Servisin localhost:11434 üzerinde çalıştığını kontrol edin."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaAPIError("Ollama isteği gönderilemedi: {}".format(exc)) from exc

        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise OllamaAPIError("Ollama API geçerli JSON yanıtı döndürmedi.") from exc
        if not isinstance(payload, dict):
            raise OllamaAPIError("Ollama API yanıtının üst düzeyi JSON nesnesi değil.")

        if response.status_code == 404 and self._is_model_error(payload):
            raise OllamaModelNotFoundError(
                "İstenen Ollama modeli bulunamadı: {}. Kurulu modelleri kontrol edin.".format(
                    payload.get("error", self.config.model)
                )
            )
        if response.status_code >= 400:
            detail = payload.get("error", "ayrıntı verilmedi")
            raise OllamaAPIError(
                "Ollama API HTTP {} hatası döndürdü: {}".format(response.status_code, detail)
            )
        if "error" in payload:
            if self._is_model_error(payload):
                raise OllamaModelNotFoundError(
                    "İstenen Ollama modeli bulunamadı: {}".format(payload["error"])
                )
            raise OllamaAPIError("Ollama API hata bildirdi: {}".format(payload["error"]))
        return payload

    @staticmethod
    def _is_model_error(payload: Mapping[str, Any]) -> bool:
        """Ollama hata metninin model bulunamadığını belirttiğini denetle."""
        message = str(payload.get("error", "")).lower()
        return "model" in message and ("not found" in message or "pull" in message)

    @staticmethod
    def _metadata(payload: Mapping[str, Any], request_duration: float) -> RequestMetadata:
        """Ollama'nın varsa token sayaçlarını ve nanosecond sürelerini dönüştür."""
        def seconds(key: str) -> Optional[float]:
            value = payload.get(key)
            if value is None:
                return None
            try:
                return float(value) / 1_000_000_000.0
            except (TypeError, ValueError):
                return None

        def count(key: str) -> Optional[int]:
            value = payload.get(key)
            if value is None:
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        return RequestMetadata(
            prompt_eval_count=count("prompt_eval_count"),
            eval_count=count("eval_count"),
            total_duration_seconds=seconds("total_duration"),
            load_duration_seconds=seconds("load_duration"),
            prompt_eval_duration_seconds=seconds("prompt_eval_duration"),
            eval_duration_seconds=seconds("eval_duration"),
            request_duration_seconds=request_duration,
        )

