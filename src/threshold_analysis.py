"""Eğitilmiş Random Forest pipeline'ları için validation threshold analizi."""

from pathlib import Path

import joblib
import matplotlib

# Görselleri etkileşimsiz biçimde PNG'ye yaz.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)


# Bu analiz sadece validation CSV'sine ve önceden eğitilmiş modellere erişir.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
MODEL_PATHS = {
    "Model A": PROJECT_ROOT / "models" / "model_a_pipeline.joblib",
    "Model B": PROJECT_ROOT / "models" / "model_b_pipeline.joblib",
}
OUTPUT_DIR = PROJECT_ROOT / "results" / "threshold_analysis"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def metrics_at_threshold(y_true, positive_probabilities, threshold: float) -> dict:
    """Belirtilen olasılık eşiğinde tahmin ve binary sınıflandırma metriklerini hesapla."""
    # Eşik üstündeki arıza olasılıklarını 1, altındakileri 0 olarak sınıflandır.
    y_pred = (positive_probabilities >= threshold).astype(int)

    # labels=[0, 1] sırası TN, FP, FN, TP eşleşmesini sabit tutar.
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # beta=2, F-beta harmonik ortalamasında recall'a daha fazla ağırlık verir.
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_metric_curves(model_name: str, results: pd.DataFrame) -> None:
    """Precision/Recall ve F1/F2 eşik eğrilerini ayrı PNG'lere kaydet."""
    safe_name = model_name.lower().replace(" ", "_")

    # Precision ve Recall eğrileri yanlış alarm/kaçırma dengesinin eşiğe göre değişimini gösterir.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results["threshold"], results["precision"], marker="o", label="Precision")
    ax.plot(results["threshold"], results["recall"], marker="o", label="Recall")
    ax.set(
        title=f"{model_name}: eşik değerine göre Precision ve Recall",
        xlabel="Karar eşiği",
        ylabel="Skor",
        ylim=(0, 1.05),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{safe_name}_precision_recall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # F1 ve F2 eğrileri precision-recall dengesini ve recall ağırlıklı seçeneği karşılaştırır.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results["threshold"], results["f1"], marker="o", label="F1-score")
    ax.plot(results["threshold"], results["f2"], marker="o", label="F2-score")
    ax.set(
        title=f"{model_name}: eşik değerine göre F1 ve F2",
        xlabel="Karar eşiği",
        ylabel="Skor",
        ylim=(0, 1.05),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{safe_name}_f1_f2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report_best_thresholds(model_name: str, results: pd.DataFrame) -> None:
    """En yüksek F1 ve F2'yi veren eşik(ler)i ve hata sayılarını raporla."""
    for metric in ("f1", "f2"):
        best_value = results[metric].max()
        best_rows = results[results[metric] == best_value]
        threshold_list = ", ".join(f"{value:.2f}" for value in best_rows["threshold"])
        print(f"  En iyi {metric.upper()}: {best_value:.4f} | eşik(ler): {threshold_list}")
        for _, row in best_rows.iterrows():
            print(
                f"    eşiği {row['threshold']:.2f}: FP={int(row['FP'])} yanlış alarm, "
                f"FN={int(row['FN'])} kaçırılan arıza, TP={int(row['TP'])} bulunan arıza"
            )


def main() -> None:
    # Gerekli validation ve model dosyalarının varlığını denetle.
    # Test dosya yolu bu betikte tanımlı değildir ve hiçbir şekilde açılmaz.
    if not VALIDATION_PATH.is_file():
        raise FileNotFoundError(f"Validation dosyası bulunamadı: {VALIDATION_PATH}")
    for name, path in MODEL_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} pipeline dosyası bulunamadı: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Validation verisini oku ve önceki aşamadaki özellikleri aynen seç.
    validation_df = pd.read_csv(VALIDATION_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in validation_df.columns]
    if missing_columns:
        raise ValueError(f"Validation CSV içinde beklenen sütun(lar) yok: {missing_columns}")
    if validation_df[required_columns].isnull().any().any():
        raise ValueError("Validation verisinde özellik/hedef eksik değer içeriyor.")

    X_validation = validation_df.loc[:, FEATURE_COLUMNS]
    y_validation = validation_df[TARGET_COLUMN].astype(int)
    print(f"Validation: X={X_validation.shape}, y={y_validation.shape}")
    print("Modeller yeniden eğitilmiyor; pipeline'lar yalnızca predict_proba için yükleniyor.")

    # Önceden fit edilmiş her pipeline'ı yükle, pozitif sınıf olasılıklarını tek kez üret.
    all_results = []
    for model_name, model_path in MODEL_PATHS.items():
        pipeline = joblib.load(model_path)
        if 1 not in list(pipeline.classes_):
            raise ValueError(f"{model_name} modelinde arıza sınıfı (1) bulunamadı.")
        positive_class_index = list(pipeline.classes_).index(1)
        probabilities = pipeline.predict_proba(X_validation)[:, positive_class_index]

        # Farklı threshold'lar yalnızca sabit olasılıkları farklı etiketlere çevirir.
        results = pd.DataFrame(
            [metrics_at_threshold(y_validation, probabilities, threshold) for threshold in THRESHOLDS]
        )
        safe_name = model_name.lower().replace(" ", "_")
        csv_path = OUTPUT_DIR / f"{safe_name}_threshold_metrics.csv"
        results.to_csv(csv_path, index=False)

        print(f"\n{model_name} — eşik bazında sonuçlar")
        print(results.to_string(index=False, formatters={
            "threshold": "{:.2f}".format,
            "accuracy": "{:.4f}".format,
            "precision": "{:.4f}".format,
            "recall": "{:.4f}".format,
            "f1": "{:.4f}".format,
            "f2": "{:.4f}".format,
        }))
        print(f"Tablo kaydedildi: {csv_path}")

        # Her model için iki istenen eşik grafiğini kaydet.
        plot_metric_curves(model_name, results)
        print(f"Grafikler kaydedildi: {OUTPUT_DIR}")

        # F1/F2 maksimumlarını raporla; eşitlik varsa tüm eşikleri göster.
        print("En iyi eşikler:")
        report_best_thresholds(model_name, results)

        results.insert(0, "model", model_name)
        all_results.append(results)

    # İki modeli tek tabloda da toplamak, eşik bazlı karşılaştırmayı kolaylaştırır.
    combined = pd.concat(all_results, ignore_index=True)
    combined_path = OUTPUT_DIR / "all_models_threshold_metrics.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nBirleşik karşılaştırma tablosu: {combined_path}")
    print("Tamamlandı: validation dışında veri kullanılmadı; fit, eğitim ve SMOTE yapılmadı.")


if __name__ == "__main__":
    main()
