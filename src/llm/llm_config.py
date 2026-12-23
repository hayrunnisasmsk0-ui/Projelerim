"""Ollama istemcisi için merkezi ve ortam değişkeniyle ayarlanabilir yapılandırma."""

import os
from dataclasses import dataclass


def _env_float(name: str, default: float) -> float:
    """Ortam değişkenini float olarak oku ve hatalı ayarı anlaşılır bildir."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError("{} sayısal bir değer olmalıdır.".format(name)) from exc


def _env_int(name: str, default: int) -> int:
    """Ortam değişkenini tam sayı olarak oku."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError("{} tam sayı olmalıdır.".format(name)) from exc


def _env_bool(name: str, default: bool) -> bool:
    """Yaygın true/false yazımlarını bool değerine dönüştür."""
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("{} true/false biçiminde olmalıdır.".format(name))


# İstenen varsayılanlar; değerler süreç başlarken ortamdan okunur.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:12b")
TEMPERATURE = _env_float("OLLAMA_TEMPERATURE", 0.0)
REQUEST_TIMEOUT = _env_float("OLLAMA_REQUEST_TIMEOUT", 120.0)
MAX_OUTPUT_TOKENS = _env_int("OLLAMA_MAX_OUTPUT_TOKENS", 512)
STREAMING = _env_bool("OLLAMA_STREAMING", False)


@dataclass(frozen=True)
class OllamaConfig:
    """Ollama endpoint'i ve istek varsayılanları.

    Ortam değişkenleri: OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TEMPERATURE,
    OLLAMA_REQUEST_TIMEOUT, OLLAMA_MAX_OUTPUT_TOKENS ve OLLAMA_STREAMING.
    """

    base_url: str = OLLAMA_BASE_URL
    model: str = OLLAMA_MODEL
    temperature: float = TEMPERATURE
    request_timeout: float = REQUEST_TIMEOUT
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    streaming: bool = STREAMING

    def __post_init__(self) -> None:
        """Hatalı endpoint veya istek ayarlarının erken fark edilmesini sağla."""
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_BASE_URL http:// veya https:// ile başlamalıdır.")
        if not self.model.strip():
            raise ValueError("OLLAMA_MODEL boş bırakılamaz.")
        if self.request_timeout <= 0:
            raise ValueError("REQUEST_TIMEOUT sıfırdan büyük olmalıdır.")
        if self.max_output_tokens <= 0:
            raise ValueError("MAX_OUTPUT_TOKENS sıfırdan büyük olmalıdır.")

