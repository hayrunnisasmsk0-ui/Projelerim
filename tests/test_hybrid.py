"""Hybrid akışının ML/LLM ayrımını ağ çağrısı olmadan sınar."""

import unittest

import numpy as np

from src.hybrid import EXPLANATION_SCHEMA, hybrid_assessment
from src.ml_only import THRESHOLD


class SahtePipeline:
    """Model D'nin tek satırlı predict_proba arayüzünü taklit eder."""

    classes_ = np.asarray([0, 1])

    def predict_proba(self, frame):
        return np.asarray([[0.4, 0.6]])


class SahteLLMYaniti:
    def __init__(self, data):
        self.data = data


class SahteLLMIstemcisi:
    def __init__(self, data=None, error=None):
        self.data = data
        self.error = error
        self.calls = []

    def chat_json(self, system_prompt, user_prompt, **kwargs):
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, **kwargs})
        if self.error:
            raise self.error
        return SahteLLMYaniti(self.data)


def gecerli_girdiler():
    return {
        "Type": "L",
        "Air temperature [K]": 300,
        "Process temperature [K]": 310,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40,
        "Tool wear [min]": 100,
    }


class HybridTests(unittest.TestCase):
    def test_ml_tahmini_ile_llm_aciklamasi_ayri_doner(self):
        llm_data = {
            "explanation": "Model D arıza olasılığını eşik üstünde buldu.",
            "maintenance_recommendation": "Makineyi kontrol edin.",
        }
        client = SahteLLMIstemcisi(data=llm_data)
        result = hybrid_assessment(SahtePipeline(), client, gecerli_girdiler())

        self.assertEqual(result["ml_result"]["prediction"], 1)
        self.assertEqual(result["ml_result"]["threshold"], THRESHOLD)
        self.assertEqual(result["llm_explanation"], llm_data)
        self.assertIsNone(result["llm_error"])
        self.assertEqual(client.calls[0]["schema"], EXPLANATION_SCHEMA)
        self.assertIs(client.calls[0]["think"], False)
        self.assertIn("failure_probability", client.calls[0]["user_prompt"])

    def test_llm_hatasi_ml_tahminini_korur(self):
        client = SahteLLMIstemcisi(error=RuntimeError("Ollama erişilemiyor"))
        result = hybrid_assessment(SahtePipeline(), client, gecerli_girdiler())

        self.assertEqual(result["ml_result"]["prediction"], 1)
        self.assertIsNone(result["llm_explanation"])
        self.assertIn("Ollama erişilemiyor", result["llm_error"])

    def test_llm_json_sema_alanlari_zorunlu(self):
        self.assertEqual(
            EXPLANATION_SCHEMA["required"],
            ["explanation", "maintenance_recommendation"],
        )
        self.assertFalse(EXPLANATION_SCHEMA["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
