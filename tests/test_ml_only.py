"""ML Only tahmin akışı için dosya ve model bağımlılığı olmayan testler."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ml_only import (
    FEATURE_COLUMNS,
    THRESHOLD,
    InputValidationError,
    predict_failure,
    save_result,
    validate_features,
)


class SahtePipeline:
    """predict_proba çağrısını hatırlayan basit model taklidi."""

    def __init__(self, probabilities, classes=(0, 1)):
        self.probabilities = probabilities
        self.classes_ = np.asarray(classes)
        self.received = None

    def predict_proba(self, frame):
        self.received = frame.copy()
        return np.asarray([self.probabilities], dtype=float)


def gecerli_girdiler():
    return {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }


class MlOnlyTests(unittest.TestCase):
    def test_girdiler_model_sirasinda_dogrulanir(self):
        result = validate_features(gecerli_girdiler())
        self.assertEqual(tuple(result), FEATURE_COLUMNS)
        self.assertEqual(result["Type"], "M")

    def test_eksik_girdi_reddedilir(self):
        inputs = gecerli_girdiler()
        del inputs["Torque [Nm]"]
        with self.assertRaisesRegex(InputValidationError, "Torque"):
            validate_features(inputs)

    def test_gecersiz_type_ve_sayisal_girdiler_reddedilir(self):
        inputs = gecerli_girdiler()
        inputs["Type"] = "X"
        with self.assertRaisesRegex(InputValidationError, "Type"):
            validate_features(inputs)

        inputs = gecerli_girdiler()
        inputs["Tool wear [min]"] = "abc"
        with self.assertRaisesRegex(InputValidationError, "Tool wear"):
            validate_features(inputs)

    def test_sonlu_olmayan_ve_negatif_girdi_reddedilir(self):
        inputs = gecerli_girdiler()
        inputs["Torque [Nm]"] = float("nan")
        with self.assertRaisesRegex(InputValidationError, "sonlu"):
            validate_features(inputs)

        inputs["Torque [Nm]"] = -1
        with self.assertRaisesRegex(InputValidationError, "negatif"):
            validate_features(inputs)

    def test_esik_altindaki_olasilik_normal_doner(self):
        pipeline = SahtePipeline([0.70, 0.34])
        result = predict_failure(pipeline, gecerli_girdiler())
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["prediction_label"], "Normal tahmini")
        self.assertEqual(result["failure_probability"], 0.34)
        self.assertEqual(result["threshold"], THRESHOLD)

    def test_esik_degerinde_ariza_sinifi_doner(self):
        pipeline = SahtePipeline([0.65, THRESHOLD])
        result = predict_failure(pipeline, gecerli_girdiler())
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["prediction_label"], "Arıza tahmini")

    def test_sinif_sirasi_degisse_de_ariza_olasiligini_dogru_alir(self):
        pipeline = SahtePipeline([0.80, 0.20], classes=(1, 0))
        result = predict_failure(pipeline, gecerli_girdiler())
        self.assertEqual(result["failure_probability"], 0.80)
        self.assertEqual(result["prediction"], 1)

    def test_json_kaydi_olusturulabilir(self):
        result = predict_failure(SahtePipeline([0.2, 0.8]), gecerli_girdiler())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "prediction.json"
            save_result(result, path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["threshold"], THRESHOLD)
        self.assertEqual(saved["prediction"], 1)
        self.assertEqual(saved["features"]["Type"], "M")


if __name__ == "__main__":
    unittest.main()
