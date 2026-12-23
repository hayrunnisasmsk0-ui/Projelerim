"""Model D tahminini Gemma açıklamasıyla bir araya getiren Hybrid akış."""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping

import joblib

from src.llm import OllamaClient, OllamaConfig
from src.ml_only import MODEL_PATH, predict_failure, prompt_features


EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "maintenance_recommendation": {"type": "string"},
    },
    "required": ["explanation", "maintenance_recommendation"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Sen makine bakımında yardımcı olan bir açıklama sistemisin. Modelin verdiği "
    "tahmini değiştirme ve yeni bir arıza sınıfı tahmini üretme. Sensör değerlerini "
    "ve Model D sonucunu kullanarak kısa, anlaşılır bir açıklama ile uygulanabilir "
    "bir bakım önerisi sun. Sonuç yalnızca öneridir, doğrulanmış teşhis değildir. "
    "Yalnızca istenen JSON şemasına uygun yanıt ver."
)


def hybrid_assessment(
    pipeline: Any,
    client: Any,
    features: Mapping[str, Any],
) -> dict[str, Any]:
    """Model D sonucunu koru ve LLM'den yalnızca açıklama/öneri iste."""
    ml_result = predict_failure(pipeline, features)
    prompt_data = {
        "sensor_values": ml_result["features"],
        "model_d_prediction": ml_result["prediction_label"],
        "failure_probability": ml_result["failure_probability"],
        "decision_threshold": ml_result["threshold"],
    }
    user_prompt = (
        "Aşağıdaki sensör değerleri ve sabit Model D tahmini için kısa açıklama "
        "ve bakım önerisi ver. Tahmin alanını değiştirme; yalnızca açıklama ve "
        "öneri üret.\n"
        + json.dumps(prompt_data, ensure_ascii=False)
    )

    try:
        llm_response = client.chat_json(
            SYSTEM_PROMPT,
            user_prompt,
            schema=EXPLANATION_SCHEMA,
            think=False,
            temperature=0.0,
        )
        llm_result = llm_response.data
        if not isinstance(llm_result, dict):
            raise ValueError("LLM yanıtı JSON nesnesi değil.")
        if not all(isinstance(llm_result.get(key), str) for key in EXPLANATION_SCHEMA["required"]):
            raise ValueError("LLM yanıtındaki açıklama veya öneri metin değil.")
        llm_error = None
    except Exception as exc:
        # LLM erişilemese veya JSON doğrulanamasa bile Model D sonucu korunur.
        llm_result = None
        llm_error = "{}: {}".format(type(exc).__name__, exc)

    return {
        "ml_result": ml_result,
        "llm_explanation": llm_result,
        "llm_error": llm_error,
    }


def main() -> int:
    """Sensör girdilerini al, Model D ve ardından yerel Gemma'yı çalıştır."""
    parser = argparse.ArgumentParser(description="Model D ve yerel Gemma ile Hybrid değerlendirme")
    args = parser.parse_args()
    del args

    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Model D pipeline dosyası bulunamadı: {}".format(MODEL_PATH))
        pipeline = joblib.load(MODEL_PATH)
        features = prompt_features()
        # İstemci ve yapılandırma mevcut yerel Ollama altyapısından kullanılır.
        client = OllamaClient(config=OllamaConfig())
        result = hybrid_assessment(pipeline, client, features)
    except (FileNotFoundError, ValueError) as exc:
        print("Hata: {}".format(exc))
        return 2

    ml_result = result["ml_result"]
    print("\n--- ML Only sonucu: Model D ---")
    print("Tahmin: {}".format(ml_result["prediction_label"]))
    print("Arıza olasılığı: {:.2f}%".format(ml_result["failure_probability"] * 100))
    print("Karar eşiği: {:.2f}".format(ml_result["threshold"]))

    print("\n--- LLM açıklaması ve önerisi ---")
    if result["llm_explanation"] is None:
        print("LLM açıklaması alınamadı; ML tahmini yukarıda korunmuştur.")
        print("LLM hatası: {}".format(result["llm_error"]))
    else:
        print("Açıklama: {}".format(result["llm_explanation"]["explanation"]))
        print("Bakım önerisi: {}".format(result["llm_explanation"]["maintenance_recommendation"]))
    print("LLM metni öneri niteliğindedir; doğrulanmış teşhis değildir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
