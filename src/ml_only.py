"""Sabit Model D ve 0.35 eşiğiyle tek kayıt ML Only tahmini."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model_d_tuned_rf_pipeline.joblib"
THRESHOLD = 0.35
FEATURE_COLUMNS = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
NUMERIC_FEATURES = FEATURE_COLUMNS[1:]


class InputValidationError(ValueError):
    """Eksik veya geçersiz sensör girdisi için kullanılan hata."""


def validate_features(features: Mapping[str, Any]) -> dict[str, Any]:
    """Altı girdi alanını doğrula ve modelin beklediği sırayla döndür."""
    if not isinstance(features, Mapping):
        raise InputValidationError("Girdiler alan-değer eşlemesi biçiminde verilmelidir.")

    missing = [name for name in FEATURE_COLUMNS if name not in features]
    if missing:
        raise InputValidationError("Eksik girdi(ler): " + ", ".join(missing))

    machine_type = features["Type"]
    if not isinstance(machine_type, str) or machine_type.strip().upper() not in {"L", "M", "H"}:
        raise InputValidationError("Type değeri L, M veya H olmalıdır.")

    validated: dict[str, Any] = {"Type": machine_type.strip().upper()}
    for name in NUMERIC_FEATURES:
        value = features[name]
        if isinstance(value, bool):
            raise InputValidationError("{} sayısal bir değer olmalıdır.".format(name))
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise InputValidationError("{} sayısal bir değer olmalıdır.".format(name)) from exc
        if not math.isfinite(number):
            raise InputValidationError("{} sonlu bir sayı olmalıdır.".format(name))
        if number < 0:
            raise InputValidationError("{} negatif olamaz.".format(name))
        validated[name] = number

    return validated


def predict_failure(pipeline: Any, features: Mapping[str, Any]) -> dict[str, Any]:
    """Yüklenmiş pipeline ile arıza olasılığı ve sabit eşikte tahmin üret."""
    validated = validate_features(features)
    row = pd.DataFrame([validated], columns=FEATURE_COLUMNS)

    classes = list(getattr(pipeline, "classes_", []))
    if 1 not in classes:
        raise ValueError("Model pipeline'ında arıza sınıfı 1 bulunamadı.")
    probabilities = pipeline.predict_proba(row)
    positive_index = classes.index(1)
    probability = float(probabilities[0][positive_index])
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("Model geçerli bir arıza olasılığı döndürmedi.")

    failure = probability >= THRESHOLD
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "Model D — Tuned Random Forest",
        "model_path": str(MODEL_PATH),
        "features": validated,
        "failure_probability": probability,
        "threshold": THRESHOLD,
        "prediction": 1 if failure else 0,
        "prediction_label": "Arıza tahmini" if failure else "Normal tahmini",
        "threshold_rule": "failure_probability >= 0.35 => arıza (1)",
    }


def save_result(result: Mapping[str, Any], output_path: Path) -> None:
    """Tahmin sonucunu UTF-8 JSON dosyasına kaydet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(dict(result), output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def prompt_features() -> dict[str, str]:
    """Altı sensör değerini terminalden al."""
    print("Makine sensör değerlerini girin:")
    return {
        "Type": input("Type (L/M/H): "),
        "Air temperature [K]": input("Air temperature [K]: "),
        "Process temperature [K]": input("Process temperature [K]: "),
        "Rotational speed [rpm]": input("Rotational speed [rpm]: "),
        "Torque [Nm]": input("Torque [Nm]: "),
        "Tool wear [min]": input("Tool wear [min]: "),
    }


def main() -> int:
    """Model D'yi yükle, tek tahmin yap ve isteğe bağlı JSON kaydet."""
    parser = argparse.ArgumentParser(description="Model D ile tek kayıt ML Only tahmini")
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Tahmin sonucunun kaydedileceği JSON yolu (isteğe bağlı)",
    )
    args = parser.parse_args()

    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Model D pipeline dosyası bulunamadı: {}".format(MODEL_PATH))
        pipeline = joblib.load(MODEL_PATH)
        result = predict_failure(pipeline, prompt_features())
        probability_percent = result["failure_probability"] * 100
        print("\nSonuç: {}".format(result["prediction_label"]))
        print("Arıza olasılığı: {:.2f}%".format(probability_percent))
        print("Karar eşiği: {:.2f}".format(result["threshold"]))
        print("Kural: {}".format(result["threshold_rule"]))
        if args.json_out:
            save_result(result, args.json_out)
            print("JSON sonucu kaydedildi: {}".format(args.json_out))
        return 0
    except (InputValidationError, FileNotFoundError, ValueError) as exc:
        print("Hata: {}".format(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
