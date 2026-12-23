"""Aşama 16: Sabit Model D'yi bağımsız test kümesinde nihai değerlendirme.

Bu betik modeli yeniden eğitmez ve test sonuçlarını model/eşik seçimi için kullanmaz.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model_d_tuned_rf_pipeline.joblib"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
VALIDATION_RESULTS_PATH = PROJECT_ROOT / "results" / "all_model_comparison" / "threshold_comparison_all_models.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "final_test_evaluation"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
MODEL_NAME = "Model D"
THRESHOLD = 0.35  # 15. aşamada sabitlenen karar; bu betikte değiştirilmez.


def class_distribution(frame: pd.DataFrame, split_name: str) -> dict:
    """Bir bölmenin hedef sınıf sayıları ve oranlarını raporla."""
    counts = frame[TARGET_COLUMN].astype(int).value_counts().reindex([0, 1], fill_value=0)
    total = len(frame)
    return {
        "split": split_name,
        "records": total,
        "normal_0": int(counts.loc[0]),
        "failure_1": int(counts.loc[1]),
        "normal_percent": float(counts.loc[0] / total * 100) if total else 0.0,
        "failure_percent": float(counts.loc[1] / total * 100) if total else 0.0,
    }


def compute_metrics(y_true: pd.Series, probabilities: np.ndarray) -> tuple[dict, np.ndarray]:
    """Sabit 0.35 eşiğinde sınıflandırma metriklerini hesapla."""
    predictions = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics = {
        "model": MODEL_NAME,
        "threshold": THRESHOLD,
        "threshold_rule": "probability >= 0.35 => failure (1)",
        "n_records": int(len(y_true)),
        "n_failures": int((y_true == 1).sum()),
        "n_normal": int((y_true == 0).sum()),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "f2": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "average_precision": average_precision_score(y_true, probabilities),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    return metrics, predictions


def save_confusion_matrix(metrics: dict, path: Path) -> None:
    matrix = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Kayıt sayısı")
    ax.set(
        title="Model D — bağımsız test confusion matrix (eşik=0.35)",
        xlabel="Tahmin", ylabel="Gerçek",
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Normal (0)", "Arıza (1)"],
        yticklabels=["Normal (0)", "Arıza (1)"],
    )
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{matrix[row, col]:,}", ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_pr_curve(y_true: pd.Series, probabilities: np.ndarray, average_precision: float, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    prevalence = float((y_true == 1).mean())
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(recall, precision, lw=2, label=f"Model D (AP={average_precision:.3f})")
    ax.axhline(prevalence, color="gray", linestyle="--", label=f"Arıza prevalansı={prevalence:.3f}")
    ax.set(
        title="Model D — bağımsız test Precision–Recall eğrisi",
        xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1),
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(c) for c in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    top = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    separator = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows]
    return "\n".join([top, separator, *body])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (MODEL_PATH, TRAIN_PATH, VALIDATION_PATH, TEST_PATH, VALIDATION_RESULTS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {path}")

    # Sınıf oranı raporu için üç bölmenin hedef sütunu okunur; yalnız test y'si değerlendirilir.
    train_df = pd.read_csv(TRAIN_PATH, usecols=[TARGET_COLUMN])
    validation_df = pd.read_csv(VALIDATION_PATH, usecols=[TARGET_COLUMN])
    # Test verisi bu aşamada ilk kez, nihai bağımsız değerlendirme amacıyla açılır.
    test_df = pd.read_csv(TEST_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in test_df.columns]
    if missing:
        raise ValueError(f"Test CSV'sinde beklenen sütun(lar) eksik: {missing}")
    if test_df[required].isnull().any().any():
        raise ValueError("Test özellikleri/hedefi eksik değer içeriyor; değerlendirme durduruldu.")

    distribution = pd.DataFrame([
        class_distribution(train_df, "Train"),
        class_distribution(validation_df, "Validation"),
        class_distribution(test_df, "Test"),
    ])
    distribution.to_csv(OUTPUT_DIR / "split_class_distribution.csv", index=False)

    # Sabitlenen pipeline yalnızca yüklenir; fit, fit_transform veya yeniden eğitim yoktur.
    pipeline = joblib.load(MODEL_PATH)
    X_test = test_df.loc[:, FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"Pipeline sınıflarında arıza sınıfı 1 yok: {classes}")
    positive_index = classes.index(1)
    test_probabilities = pipeline.predict_proba(X_test)[:, positive_index]
    test_metrics, test_predictions = compute_metrics(y_test, test_probabilities)

    # Validation eşiği sonuçları mevcut CSV'den aynen okunur; model yeniden çalıştırılmaz.
    validation_all = pd.read_csv(VALIDATION_RESULTS_PATH)
    row = validation_all[
        (validation_all["model"] == MODEL_NAME)
        & np.isclose(validation_all["threshold"].astype(float), THRESHOLD)
    ]
    if len(row) != 1:
        raise ValueError("Kayıtlı validation tablosunda Model D @ 0.35 için tek bir sonuç bulunamadı.")
    validation_metrics = row.iloc[0].to_dict()
    compare_columns = ["accuracy", "precision", "recall", "f1", "f2", "average_precision", "TN", "FP", "FN", "TP"]
    comparison_rows = []
    for metric in compare_columns:
        validation_value = float(validation_metrics[metric])
        test_value = float(test_metrics[metric])
        comparison_rows.append({
            "model": MODEL_NAME,
            "threshold": THRESHOLD,
            "metric": metric,
            "validation_value": validation_value,
            "test_value": test_value,
            "test_minus_validation": test_value - validation_value,
        })
    validation_vs_test = pd.DataFrame(comparison_rows)

    pd.DataFrame([test_metrics]).to_csv(OUTPUT_DIR / "final_test_metrics.csv", index=False)
    validation_vs_test.to_csv(OUTPUT_DIR / "validation_vs_test_comparison.csv", index=False)
    save_confusion_matrix(test_metrics, OUTPUT_DIR / "confusion_matrix.png")
    save_pr_curve(y_test, test_probabilities, test_metrics["average_precision"], OUTPUT_DIR / "precision_recall_curve.png")

    display_cols = ["split", "records", "normal_0", "failure_1", "failure_percent"]
    distribution_display = distribution[display_cols].copy()
    distribution_display["failure_percent"] = distribution_display["failure_percent"].map(lambda x: f"{x:.3f}%")
    cm_table = pd.DataFrame([
        {"Gerçek / Tahmin": "Gerçek normal (0)", "Tahmin normal (0)": test_metrics["TN"], "Tahmin arıza (1)": test_metrics["FP"]},
        {"Gerçek / Tahmin": "Gerçek arıza (1)", "Tahmin normal (0)": test_metrics["FN"], "Tahmin arıza (1)": test_metrics["TP"]},
    ])
    metric_names = ["accuracy", "precision", "recall", "f1", "f2", "average_precision"]
    metric_lines = "\n".join(f"- **{name.replace('_', ' ').title()}:** {test_metrics[name]:.4f}" for name in metric_names)
    comparison = validation_vs_test.copy()
    comparison["validation_value"] = comparison["validation_value"].map(lambda x: f"{x:.4f}")
    comparison["test_value"] = comparison["test_value"].map(lambda x: f"{x:.4f}")
    comparison["test_minus_validation"] = comparison["test_minus_validation"].map(lambda x: f"{x:+.4f}")
    report = f'''# Aşama 16 — Final Test Evaluation

## Sabit değerlendirme protokolü

Bağımsız nihai test değerlendirmesinde yalnızca `models/model_d_tuned_rf_pipeline.joblib` kullanıldı. Pipeline yeniden eğitilmedi, fit edilmedi ve değiştirilmedi. 15. aşamada sabitlenen **threshold=0.35** aynen korundu. Arıza olasılığı `predict_proba()` çıktısında sınıf sıralaması `{classes}` içinden sınıf `1` sütunuyla alındı. Tahmin kuralı: `probability >= 0.35 → arıza (1)`.

Test kümesi bu proje içinde ilk kez nihai değerlendirme amacıyla yüklendi. Aşağıdaki test sonuçları bağımsız nihai performans raporudur; model veya threshold seçimini değiştirmek için kullanılmayacaktır.

## Train, validation ve test sınıf dağılımları

{markdown_table(distribution_display)}

Test kümesinde **{test_metrics['n_failures']} arıza** ve {test_metrics['n_normal']} normal kayıt vardır. Azınlık sınıfındaki 51 örnek, özellikle Recall ve Precision tahminlerinin belirsizliğini artırır: tek bir ek/doğru/kaçırılmış arıza gözlemi oranları yaklaşık {100/test_metrics['n_failures']:.2f} yüzde puan etkiler. Bu nedenle sonuçlar bu sabit test örneklemi için yorumlanmalıdır.

## Test metrikleri — Model D @ 0.35

{metric_lines}

{markdown_table(cm_table)}

- **TP:** {test_metrics['TP']} arıza doğru yakalandı.
- **FP:** {test_metrics['FP']} normal kayıt yanlış alarm oldu.
- **TN:** {test_metrics['TN']} normal kayıt doğru sınıflandı.
- **FN:** {test_metrics['FN']} arıza kaçırıldı.
- **Average Precision / PR-AUC:** eşik bağımsız sıralama ölçüsüdür; arıza sınıfının az olduğu durumda PR davranışını özetler.

## Validation ile karşılaştırma

Validation değerleri `results/all_model_comparison/threshold_comparison_all_models.csv` dosyasından Model D ve 0.35 için alındı; validation üzerinde model tahmini yeniden hesaplanmadı.

{markdown_table(comparison)}

## Değerlendirme ve sınırlılıklar

Modelin güçlü yönü, testte yakalanan arızaların oranı (Recall) ve yanlış alarm oranı (Precision) arasındaki dengeyi sabitlenen eşikte sunmasıdır. Zayıf yönü, kaçırılan arızaların (`FN={test_metrics['FN']}`) operasyonel etkisinin bulunabilmesi ve testteki az sayıda arıza nedeniyle metriklerin örnekleme duyarlı olmasıdır. Accuracy, normal kayıtların çokluğu nedeniyle tek başına başarı ölçüsü olarak yorumlanmamalıdır.

Bu ölçüm bağımsız nihai değerlendirmedir; threshold 0.35 ve Model D kararı korunmuştur. Test sonuçlarına bakarak yeni seçim, eşik ayarı veya eğitim yapılmamıştır.
'''
    (OUTPUT_DIR / "final_test_report.md").write_text(report, encoding="utf-8")

    print("Sınıf dağılımları:")
    print(distribution.to_string(index=False))
    print("\nFinal test metrics (Model D, threshold=0.35):")
    print(pd.DataFrame([test_metrics]).to_string(index=False))
    print("\nValidation vs test:")
    print(validation_vs_test.to_string(index=False))
    print(f"\nSaved files in: {OUTPUT_DIR}")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
