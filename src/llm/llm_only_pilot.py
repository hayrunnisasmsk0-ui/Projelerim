"""Validation kümesinden seçilen 30 kayıt için sıralı LLM Only pilotu.

Her prompt yalnızca izin verilen altı sensör özelliğini içerir. Hedef değer
karşılaştırma için yerel olarak tutulur ve Ollama isteğine eklenmez. Script
başarılı veya başarısız tamamlanan kayıtları anında kaydeder ve kaldığı yerden
devam ederken daha önce denenmiş kayıtları yeniden göndermez.
"""

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import (
    OllamaClient,
    OllamaConfig,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    OllamaJSONValidationError,
    OllamaError,
)


VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "llm" / "llm_only_pilot.json"
MODEL_NAME = "gemma4:12b"
TARGET_COLUMN = "Machine failure"
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
SAMPLE_SIZE = 30
RANDOM_STATE = 42
TEMPERATURE = 0.0
CONTEXT_LENGTH = 2048
MAX_OUTPUT_TOKENS = 128
CRITICAL_FREE_MEMORY_PERCENT = 10

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "predicted_failure": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["predicted_failure", "reason"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Sen dikkatli bir makine bakımı tahmin yardımcısısın. Verilen sensör "
    "ölçümlerine göre makine arızası tahmini yap. Yalnızca verilen sensör "
    "değerlerini kullan, ölçüm uydurma ve yalnızca istenen JSON şemasına uyan "
    "bir nesne döndür. Bu bir öneri niteliğinde tahmindir, doğrulanmış teşhis değildir."
)


def run_command(args: List[str]) -> Dict[str, Any]:
    """Yerel, salt okunur tanılama komutunu çalıştırıp çıktısını döndür."""
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return {"exit_code": result.returncode, "output": result.stdout.strip()}


def memory_snapshot() -> Dict[str, Any]:
    """Sistem bellek göstergesi ve swap bilgisini gözlem amacıyla kaydet."""
    return {
        "memory_pressure": run_command(["memory_pressure"]),
        "swap_usage": run_command(["sysctl", "vm.swapusage"]),
    }


def parse_free_memory_percent(snapshot: Dict[str, Any]) -> Optional[int]:
    """macOS bellek çıktısındaki sistem genelindeki boş bellek yüzdesini bul."""
    output = snapshot.get("memory_pressure", {}).get("output", "")
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    return int(match.group(1)) if match else None


def prepare_sample() -> tuple:
    """Yalnızca validation CSV'sinden tekrar üretilebilir stratified örnek seç."""
    if not VALIDATION_PATH.is_file():
        raise FileNotFoundError("Validation dosyası bulunamadı: {}".format(VALIDATION_PATH))
    frame = pd.read_csv(VALIDATION_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Validation CSV'sinde gerekli sütunlar eksik: {}".format(missing))
    if len(frame) < SAMPLE_SIZE:
        raise ValueError("Validation kümesinde 30'dan az kayıt var.")

    # İzinli özellikler ve hedef dışında hiçbir sütun örneklemeye taşınmaz.
    safe_frame = frame.loc[:, required].copy().reset_index(names="validation_row_index")
    _, sample = train_test_split(
        safe_frame,
        test_size=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        stratify=safe_frame[TARGET_COLUMN],
    )
    sample = sample.reset_index(drop=True)
    class_counts = sample[TARGET_COLUMN].astype(int).value_counts().reindex([0, 1], fill_value=0)
    return sample, {"0": int(class_counts.loc[0]), "1": int(class_counts.loc[1])}


def save_record(record: Dict[str, Any]) -> None:
    """İlerleme dosyasını atomik biçimde yazıp kısmi sonucu koru."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(OUTPUT_PATH)


def make_result_row(sample_row: pd.Series, sample_index: int) -> Dict[str, Any]:
    """Bir örnek için hedefi prompt dışında tutan sonuç kaydı hazırla."""
    sensor_values = {column: sample_row[column] for column in FEATURE_COLUMNS}
    return {
        "sample_index": sample_index,
        "validation_row_index": int(sample_row["validation_row_index"]),
        "true_label": int(sample_row[TARGET_COLUMN]),
        "sensor_input": sensor_values,
        "attempt_status": "not_attempted",
        "predicted_failure": None,
        "reason": None,
        "validation_error": None,
        "request_duration_seconds": None,
        "prompt_eval_count": None,
        "eval_count": None,
    }


def calculate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Yalnızca JSON doğrulaması geçmiş tahminlerden metrikleri hesapla."""
    successful = [row for row in rows if row["attempt_status"] == "success"]
    if not successful:
        return {"n_scored": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "confusion_matrix": None}
    y_true = [row["true_label"] for row in successful]
    y_pred = [int(row["predicted_failure"]) for row in successful]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n_scored": len(successful),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "confusion_matrix_order": [["TN", "FP"], ["FN", "TP"]],
    }


def load_or_create_record() -> Dict[str, Any]:
    """Var olan pilotu sürdür veya validation'dan yeni sabit örnek hazırla."""
    if OUTPUT_PATH.is_file():
        record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        if record.get("model") != MODEL_NAME or len(record.get("records", [])) != SAMPLE_SIZE:
            raise ValueError("Mevcut pilot dosyası beklenen model/30 kayıt yapısıyla uyuşmuyor.")
        return record

    sample, sample_distribution = prepare_sample()
    rows = [make_result_row(row, i) for i, (_, row) in enumerate(sample.iterrows(), start=1)]
    return {
        "created_at": datetime.now().astimezone().isoformat(),
        "experiment": "Validation kümesinde LLM Only pilotu",
        "model": MODEL_NAME,
        "validation_path": str(VALIDATION_PATH.relative_to(PROJECT_ROOT)),
        "sample_size_requested": SAMPLE_SIZE,
        "sample_size_completed": 0,
        "sample_size_attempted": 0,
        "sample_random_state": RANDOM_STATE,
        "sample_class_distribution": sample_distribution,
        "inference_order": "sequential",
        "request_settings": {
            "temperature": TEMPERATURE,
            "context_length": CONTEXT_LENGTH,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "think": False,
            "streaming": False,
        },
        "feature_columns_sent_to_llm": FEATURE_COLUMNS,
        "target_column_not_sent_to_llm": TARGET_COLUMN,
        "model_installed": None,
        "ollama_list": None,
        "pre_test_memory": None,
        "system_free_memory_percent": None,
        "records": rows,
        "metrics": calculate_metrics(rows),
        "successful_inferences": 0,
        "failed_inferences": 0,
        "unattempted_records": SAMPLE_SIZE,
        "total_elapsed_seconds": 0.0,
        "mean_request_seconds": None,
        "total_prompt_tokens": 0,
        "total_output_tokens": 0,
        "status": "prepared",
        "error": None,
        "note": "LLM tahminleri doğrulanmış arıza teşhisi değildir; test verisi kullanılmaz.",
    }


def refresh_summary(record: Dict[str, Any], elapsed_seconds: float) -> None:
    """Kayıt sayıları, metrikler ve birikimli token/süre özetini güncelle."""
    rows = record["records"]
    attempted = [row for row in rows if row["attempt_status"] != "not_attempted"]
    successful = [row for row in rows if row["attempt_status"] == "success"]
    failed = [row for row in attempted if row["attempt_status"] != "success"]
    durations = [row["request_duration_seconds"] for row in successful if row["request_duration_seconds"] is not None]
    record["sample_size_attempted"] = len(attempted)
    record["sample_size_completed"] = len(attempted)
    record["successful_inferences"] = len(successful)
    record["failed_inferences"] = len(failed)
    record["unattempted_records"] = SAMPLE_SIZE - len(attempted)
    record["metrics"] = calculate_metrics(rows)
    record["mean_request_seconds"] = sum(durations) / len(durations) if durations else None
    record["total_prompt_tokens"] = sum(row["prompt_eval_count"] or 0 for row in successful)
    record["total_output_tokens"] = sum(row["eval_count"] or 0 for row in successful)
    record["total_elapsed_seconds"] = elapsed_seconds


def main() -> None:
    """Pilotu kaldığı yerden sürdür; her seçilen kayıt için en fazla bir istek yap."""
    record = load_or_create_record()
    model_list = run_command(["ollama", "list"])
    model_installed = model_list["exit_code"] == 0 and any(
        line.split() and line.split()[0] == MODEL_NAME for line in model_list["output"].splitlines()[1:]
    )
    before = memory_snapshot()
    free_percent = parse_free_memory_percent(before)
    record["model_installed"] = model_installed
    record["ollama_list"] = model_list
    record["pre_test_memory"] = before
    record["system_free_memory_percent"] = free_percent

    if not model_installed:
        record["status"] = "skipped_model_not_installed"
        record["error"] = "gemma4:12b kurulu modeller arasında bulunamadı; hiçbir inference gönderilmedi."
        save_record(record)
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return

    config = OllamaConfig(model=MODEL_NAME, temperature=TEMPERATURE, max_output_tokens=MAX_OUTPUT_TOKENS, streaming=False)
    client = OllamaClient(config=config)
    started_all = time.perf_counter()
    fatal_error: Optional[str] = None
    for row in record["records"]:
        # Daha önce başarıyla veya hatayla denenmiş kayıt yeniden gönderilmez.
        if row["attempt_status"] != "not_attempted":
            continue

        current_memory = memory_snapshot()
        current_free = parse_free_memory_percent(current_memory)
        record["latest_memory_observation"] = current_memory
        if current_free is not None and current_free < CRITICAL_FREE_MEMORY_PERCENT:
            fatal_error = "Ciddi bellek baskısı görüldü (%{} boş); kalan kayıtlar gönderilmedi.".format(current_free)
            record["status"] = "aborted_critical_memory_pressure"
            record["error"] = fatal_error
            refresh_summary(record, time.perf_counter() - started_all)
            save_record(record)
            break

        user_prompt = (
            "Yalnızca şu sensör ölçümlerini kullanarak makine arızasını tahmin et. "
            "predicted_failure (boolean) ve reason (string) alanlarını içeren JSON döndür:\n"
            + json.dumps(row["sensor_input"], ensure_ascii=False)
        )
        started_request = time.perf_counter()
        try:
            result = client.chat_json(
                SYSTEM_PROMPT,
                user_prompt,
                schema=OUTPUT_SCHEMA,
                model=MODEL_NAME,
                think=False,
                temperature=TEMPERATURE,
                context_length=CONTEXT_LENGTH,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            row["attempt_status"] = "success"
            row["predicted_failure"] = result.data["predicted_failure"]
            row["reason"] = result.data["reason"]
            row["request_duration_seconds"] = result.metadata.request_duration_seconds
            row["prompt_eval_count"] = result.metadata.prompt_eval_count
            row["eval_count"] = result.metadata.eval_count
        except OllamaJSONValidationError as exc:
            row["attempt_status"] = "failed_validation"
            row["validation_error"] = "JSON yanıtı ayrıştırılamadı veya şemayı karşılamadı: {}".format(exc)
        except (OllamaConnectionError, OllamaTimeoutError, OllamaModelNotFoundError) as exc:
            row["attempt_status"] = "failed_request"
            row["validation_error"] = "Ollama isteği başarısız oldu: {}".format(exc)
            fatal_error = "{}: {}".format(type(exc).__name__, exc)
        except OllamaError as exc:
            row["attempt_status"] = "failed_request"
            row["validation_error"] = "Ollama hatası: {}".format(exc)
        except Exception as exc:
            row["attempt_status"] = "failed_unexpected"
            row["validation_error"] = "Beklenmeyen hata ({}): {}".format(type(exc).__name__, exc)
        finally:
            row["python_request_seconds"] = time.perf_counter() - started_request
            record["latest_memory_observation"] = memory_snapshot()
            refresh_summary(record, time.perf_counter() - started_all)
            record["status"] = "in_progress"
            record["error"] = fatal_error
            save_record(record)

        if fatal_error:
            record["status"] = "aborted_after_request_error"
            save_record(record)
            break

    if not fatal_error:
        record["status"] = "completed_30_records" if record["successful_inferences"] == SAMPLE_SIZE else "incomplete_with_saved_partial_results"
    record["total_elapsed_seconds"] = time.perf_counter() - started_all
    record["post_test_memory"] = memory_snapshot()
    refresh_summary(record, record["total_elapsed_seconds"])
    save_record(record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print("Sonuç kaydedildi:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
