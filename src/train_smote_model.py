"""SMOTENC kullanan Model C'yi eğitir ve yalnızca validation verisinde değerlendirir."""

from collections import Counter
from pathlib import Path

import joblib
import matplotlib

# Grafikler arayüz gerektirmeden PNG olarak kaydedilsin.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder


# Bu deney yalnızca train ve validation CSV'lerini okur.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model_c_smote_pipeline.joblib"
RESULTS_DIR = PROJECT_ROOT / "results" / "smote_experiment"

TARGET_COLUMN = "Machine failure"
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
# Ham özelliklerde Type ilk sütundur: SMOTENC categorical_features indeksi 0.
CATEGORICAL_FEATURE_INDEX = [0]
# ColumnTransformer seçiminde de konumsal indeksler kullanılır; böylece
# SMOTENC'in pandas/NumPy çıktısı fark etmeksizin özellik sırası korunur.
CATEGORICAL_FEATURE_INDEX_FOR_ENCODER = [0]
NUMERIC_FEATURE_INDICES = [1, 2, 3, 4, 5]
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def load_train_and_validation():
    """Yalnızca train ve validation dosyalarını oku ve özellik/hedef olarak ayır."""
    # Test dosyası bu betikte tanımlı değildir ve açılmaz.
    for path in (TRAIN_PATH, VALIDATION_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {path}")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    for split_name, frame in (("train", train_df), ("validation", validation_df)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{split_name} CSV dosyasında eksik sütun(lar): {missing}")
        if frame[required].isnull().any().any():
            raise ValueError(f"{split_name} verisinde özellik/hedef eksik değer içeriyor.")

    # Özellik sırası özellikle korunur; Type indeks 0 olarak kalır.
    X_train = train_df.loc[:, FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].astype(int).copy()
    X_validation = validation_df.loc[:, FEATURE_COLUMNS].copy()
    y_validation = validation_df[TARGET_COLUMN].astype(int).copy()

    if X_train.columns[0] != "Type":
        raise ValueError("SMOTENC için beklenen Type sütunu özellik indeks 0'da değil.")
    return X_train, y_train, X_validation, y_validation


def build_model_pipeline() -> Pipeline:
    """Sampler → encoder/kolon dönüştürücü → Random Forest sıralı pipeline'ı kur."""
    # OneHotEncoder SMOTENC'ten sonra çalışır; sayısal sensörler değiştirilmeden geçirilir.
    preprocessor = ColumnTransformer(
        transformers=[
            ("type_one_hot", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURE_INDEX_FOR_ENCODER),
            ("numeric", "passthrough", NUMERIC_FEATURE_INDICES),
        ],
        remainder="drop",
    )

    # imblearn Pipeline sampler'ı fit sırasında çalıştırır; predict/proba sırasında atlar.
    return Pipeline(
        steps=[
            (
                "smotenc",
                SMOTENC(
                    categorical_features=CATEGORICAL_FEATURE_INDEX,
                    sampling_strategy="auto",
                    random_state=42,
                ),
            ),
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def calculate_metrics(y_true, probabilities, threshold: float) -> dict:
    """Belirli eşikte metrikleri ve confusion matrix sayılarını döndür."""
    # Olasılık 0.50 veya eşik üzerindeyse arıza sınıfı tahmin edilir.
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1-score": f1_score(y_true, predictions, zero_division=0),
        "F2-score": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "PR-AUC (Average Precision)": average_precision_score(y_true, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def save_confusion_matrix(matrix) -> Path:
    """Model C'nin 0.50 eşik confusion matrix grafiğini kaydet."""
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        title="Model C (SMOTENC) — Validation, threshold=0.50",
        xlabel="Tahmin edilen sınıf",
        ylabel="Gerçek sınıf",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0 - Arızasız", "1 - Arızalı"],
        yticklabels=["0 - Arızasız", "1 - Arızalı"],
    )
    for row in range(2):
        for column in range(2):
            ax.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", color="black")
    fig.tight_layout()
    path = RESULTS_DIR / "model_c_validation_confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_threshold_plots(results: pd.DataFrame) -> list[Path]:
    """Threshold aralığında Precision/Recall ve F1/F2 eğrilerini kaydet."""
    paths = []
    for metrics, filename, title in (
        (("Precision", "Recall"), "model_c_precision_recall_by_threshold.png", "Model C: Precision ve Recall"),
        (("F1-score", "F2-score"), "model_c_f1_f2_by_threshold.png", "Model C: F1 ve F2"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for metric in metrics:
            ax.plot(results["threshold"], results[metric], marker="o", label=metric)
        ax.set(title=title, xlabel="Threshold", ylabel="Skor", ylim=(0, 1.05))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = RESULTS_DIR / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    # Klasörleri oluştur; Model A/B dosyalarına veya sonuçlarına yazılmaz.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Train ve validation verilerini yükle; başka split kullanılmaz.
    X_train, y_train, X_validation, y_validation = load_train_and_validation()
    train_before = Counter(y_train.to_list())
    validation_counts = Counter(y_validation.to_list())
    print(f"Train özellik boyutu: {X_train.shape} | Validation: {X_validation.shape}")
    print(f"SMOTENC öncesi train sınıf dağılımı: {dict(sorted(train_before.items()))}")
    print(f"Validation sınıf dağılımı (değişmeden): {dict(sorted(validation_counts.items()))}")
    print(f"SMOTENC kategorik özellik indeksi: {CATEGORICAL_FEATURE_INDEX} (Type)")
    print("Pipeline sırası: SMOTENC → OneHotEncoder/ColumnTransformer → RandomForest")

    # SMOTENC yalnızca imblearn Pipeline.fit sırasında X_train/y_train'e uygulanır.
    model = build_model_pipeline()
    model.fit(X_train, y_train)

    # Sampler'ın bildirdiği eklenen sınıf örnekleriyle denge sonrası adetleri raporla.
    train_after = train_before.copy()
    for label, generated_count in model.named_steps["smotenc"].sampling_strategy_.items():
        train_after[int(label)] += int(generated_count)
    print(f"SMOTENC sonrası train sınıf dağılımı: {dict(sorted(train_after.items()))}")
    print(f"Eğitim için kullanılan train satırı: {sum(train_after.values()):,}")

    # Validation verisine sampler/fit uygulanmaz; yalnızca pozitif sınıf olasılığı alınır.
    positive_class_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_validation)[:, positive_class_index]

    # İstenen ana değerlendirme eşiği 0.50.
    default_metrics = calculate_metrics(y_validation, probabilities, threshold=0.50)
    default_matrix = confusion_matrix(
        y_validation,
        (probabilities >= 0.50).astype(int),
        labels=[0, 1],
    )
    print("\nModel C — Validation, threshold=0.50")
    for metric in (
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "F2-score",
        "PR-AUC (Average Precision)",
    ):
        print(f"  {metric}: {default_metrics[metric]:.4f}")
    print("  Confusion Matrix (satır=gerçek 0/1, sütun=tahmin 0/1):")
    print(default_matrix)
    print(
        f"  TN={default_metrics['TN']}, FP={default_metrics['FP']} yanlış alarm, "
        f"FN={default_metrics['FN']} kaçırılan arıza, TP={default_metrics['TP']}"
    )

    # Aynı validation olasılıkları üzerinde 0.10–0.60 arası eşikleri değerlendir.
    threshold_results = pd.DataFrame(
        [calculate_metrics(y_validation, probabilities, threshold) for threshold in THRESHOLDS]
    )
    threshold_path = RESULTS_DIR / "model_c_threshold_metrics.csv"
    threshold_results.to_csv(threshold_path, index=False)
    print("\nModel C threshold analizi (validation):")
    print(threshold_results[["threshold", "Precision", "Recall", "F1-score", "F2-score", "FP", "FN", "TP"]]
          .to_string(index=False, formatters={
              "threshold": "{:.2f}".format,
              "Precision": "{:.4f}".format,
              "Recall": "{:.4f}".format,
              "F1-score": "{:.4f}".format,
              "F2-score": "{:.4f}".format,
          }))
    for metric in ("F1-score", "F2-score"):
        best_score = threshold_results[metric].max()
        best_rows = threshold_results[threshold_results[metric] == best_score]
        thresholds = ", ".join(f"{value:.2f}" for value in best_rows["threshold"])
        print(f"En iyi {metric}: {best_score:.4f} | threshold: {thresholds}")

    confusion_path = save_confusion_matrix(default_matrix)
    plot_paths = save_threshold_plots(threshold_results)

    # Ana metrikleri ayrı dosyaya yaz; varsa önceki validation A/B özetleriyle birleştir.
    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "PR-AUC (Average Precision)",
    ]
    model_c_row = pd.DataFrame(
        [{"Model": "Model C (SMOTENC)", **{key: default_metrics[key] for key in metric_columns}}]
    )
    baseline_path = PROJECT_ROOT / "results" / "validation_model_comparison.csv"
    comparison_path = RESULTS_DIR / "validation_metric_comparison.csv"
    if baseline_path.is_file():
        # Bu dosya önceki validation özetidir; test verisi içermeyen sonuç tablosudur.
        baseline = pd.read_csv(baseline_path)
        comparison = pd.concat([baseline, model_c_row], ignore_index=True, sort=False)
    else:
        comparison = model_c_row
    comparison.to_csv(comparison_path, index=False)

    # Model C pipeline'ının tamamını kaydet; Model A/B üzerine yazılmaz.
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel C pipeline kaydedildi: {MODEL_PATH}")
    print(f"Confusion matrix grafiği: {confusion_path}")
    print(f"Threshold tablosu: {threshold_path}")
    print(f"Metrik karşılaştırma tablosu: {comparison_path}")
    for path in plot_paths:
        print(f"Threshold grafiği: {path}")
    print("Tamamlandı: test verisi açılmadı; validation üzerinde fit veya resampling yapılmadı.")


if __name__ == "__main__":
    main()
