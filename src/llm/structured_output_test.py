"""Sentetik sensör girdisiyle tek JSON biçimli LLM bakım değerlendirmesi.

Script önce macOS bellek göstergesini kontrol eder. Sistem genelindeki boş
bellek yüzde 40'ın altındaysa inference'ı başlatmadan durur. Gerçek kullanımda
AI4I veri setinden hiçbir kayıt okunmaz.
"""

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Betik doğrudan `python src/llm/structured_output_test.py` ile de çalışabilsin.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import OllamaClient, OllamaConfig, OllamaError, OllamaJSONValidationError


OUTPUT_PATH = PROJECT_ROOT / "results" / "llm" / "structured_output_test.json"
MODEL_NAME = "gemma4:12b"
TEMPERATURE = 0.0
CONTEXT_LENGTH = 2048
MAX_OUTPUT_TOKENS = 256
THINK = False
MIN_FREE_MEMORY_PERCENT = 40

# Bu örnek tamamen sentetiktir; veri seti okunmaz.
SYNTHETIC_SENSOR_SAMPLE = {
    "Type": "H",
    "Air temperature [K]": 302.4,
    "Process temperature [K]": 311.9,
    "Rotational speed [rpm]": 1450,
    "Torque [Nm]": 41.0,
    "Tool wear [min]": 175,
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
        "maintenance_recommendation": {"type": "string"},
        "requires_human_review": {"type": "boolean"},
    },
    "required": [
        "risk_level",
        "reason",
        "maintenance_recommendation",
        "requires_human_review",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a cautious predictive-maintenance assistant. The supplied sensor "
    "values are synthetic. They do not prove an actual fault. Return only a JSON "
    "object matching the provided schema. Do not invent measurements. State that "
    "the assessment is advisory and requires human review where appropriate."
)
USER_PROMPT = (
    "Assess this synthetic machine sensor example and provide a cautious "
    "maintenance assessment as JSON:\n"
    + json.dumps(SYNTHETIC_SENSOR_SAMPLE, ensure_ascii=False)
)


def run_command(command: list) -> Dict[str, Any]:
    """Yerel sistem ölçüm komutunu çalıştır ve çıktısını olduğu gibi döndür."""
    result = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return {"exit_code": result.returncode, "output": result.stdout.strip()}


def memory_snapshot() -> Dict[str, Any]:
    """Bellek baskısı ve swap kullanımını tanılama kaydına al."""
    return {
        "memory_pressure": run_command(["memory_pressure"]),
        "swap_usage": run_command(["sysctl", "vm.swapusage"]),
    }


def free_memory_percent(snapshot: Dict[str, Any]) -> Optional[int]:
    """macOS memory_pressure çıktısındaki boş bellek yüzdesini ayrıştır."""
    output = snapshot.get("memory_pressure", {}).get("output", "")
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    return int(match.group(1)) if match else None


def write_result(record: Dict[str, Any]) -> None:
    """Deney kaydını mevcut sonuç dosyasının üzerine yazmadan kaydet."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "Sonuç dosyası zaten var; önceki kayıt korunması için üzerine yazılmadı: {}".format(
                OUTPUT_PATH
            )
        )
    OUTPUT_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    """Güvenli bellek kontrolünden sonra en fazla bir gerçek inference çalıştır."""
    timestamp = datetime.now().astimezone().isoformat()
    before = memory_snapshot()
    free_percent = free_memory_percent(before)
    record: Dict[str, Any] = {
        "test_timestamp": timestamp,
        "model": MODEL_NAME,
        "synthetic_input": SYNTHETIC_SENSOR_SAMPLE,
        "request_settings": {
            "temperature": TEMPERATURE,
            "context_length": CONTEXT_LENGTH,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "think": THINK,
            "streaming": False,
        },
        "output_schema": OUTPUT_SCHEMA,
        "pre_test_memory": before,
        "system_free_memory_percent": free_percent,
        "inference_started": False,
        "inference_success": False,
        "validation_success": False,
        "validated_output": None,
        "latency_and_token_metadata": None,
        "generation_tokens_per_second": None,
        "post_test_memory": None,
        "error": None,
        "diagnostic_note": "LLM çıktısı doğrulanmış makine arızası teşhisi değildir.",
    }

    # Ölçüm alınamadıysa veya bellek boşluğu düşükse inference güvenli biçimde atlanır.
    if free_percent is None or free_percent < MIN_FREE_MEMORY_PERCENT:
        record["experiment_status"] = "skipped_memory_safety"
        record["error"] = {
            "error_type": "InsufficientMemoryHeadroom",
            "message": (
                "System-wide free memory is {}%; at least {}% is required. "
                "No Ollama inference was started."
            ).format(free_percent, MIN_FREE_MEMORY_PERCENT),
        }
        write_result(record)
        print(json.dumps(record, ensure_ascii=False, indent=2))
        print("Saved:", OUTPUT_PATH)
        return

    config = OllamaConfig(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        streaming=False,
    )
    client = OllamaClient(config=config)
    record["inference_started"] = True
    started = time.perf_counter()
    try:
        # Tek istek; chat_json mevcut JSON ayrıştırma ve JSON Schema doğrulamasını kullanır.
        result = client.chat_json(
            SYSTEM_PROMPT,
            USER_PROMPT,
            schema=OUTPUT_SCHEMA,
            model=MODEL_NAME,
            think=THINK,
            temperature=TEMPERATURE,
            context_length=CONTEXT_LENGTH,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        metadata = result.metadata
        record["inference_success"] = True
        record["validation_success"] = True
        record["validated_output"] = result.data
        record["latency_and_token_metadata"] = {
            "prompt_eval_count": metadata.prompt_eval_count,
            "eval_count": metadata.eval_count,
            "total_duration_seconds": metadata.total_duration_seconds,
            "load_duration_seconds": metadata.load_duration_seconds,
            "prompt_eval_duration_seconds": metadata.prompt_eval_duration_seconds,
            "eval_duration_seconds": metadata.eval_duration_seconds,
            "python_request_duration_seconds": metadata.request_duration_seconds,
        }
        if metadata.eval_count is not None and metadata.eval_duration_seconds:
            record["generation_tokens_per_second"] = (
                metadata.eval_count / metadata.eval_duration_seconds
            )
        record["experiment_status"] = "completed_and_schema_valid"
    except OllamaJSONValidationError as exc:
        # chat_json doğrulama hatasını açıkça yükseltir; çıktıyı geçerli saymayız.
        record["error"] = {"error_type": type(exc).__name__, "message": str(exc)}
        record["experiment_status"] = "completed_but_schema_invalid"
    except OllamaError as exc:
        record["error"] = {"error_type": type(exc).__name__, "message": str(exc)}
        record["experiment_status"] = "inference_failed"
    finally:
        record["python_wall_time_seconds"] = time.perf_counter() - started
        record["post_test_memory"] = memory_snapshot()
        record["completed_timestamp"] = datetime.now().astimezone().isoformat()
        write_result(record)

    print(json.dumps(record, ensure_ascii=False, indent=2))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
