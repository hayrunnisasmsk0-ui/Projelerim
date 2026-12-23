"""Random Forest baseline modellerini eğitir ve validation kümesinde değerlendirir."""

from pathlib import Path

import joblib
import matplotlib

# Grafikler ekrana pencere açmadan PNG olarak kaydedilsin.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Proje yollarını bu dosyanın bulunduğu dizine göre belirle.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_COLUMN = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_training_and_validation():
    """Yalnızca train ve validation dosyalarını okuyup özellik/hedef olarak ayır."""
    # Dosya yollarını kontrol et; burada test dosyası açılmaz veya sorgulanmaz.
    for path in (TRAIN_PATH, VALIDATION_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli veri dosyası bulunamadı: {path}")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    # Her iki tabloda hedef ve beklenen altı özellik bulunmalı.
    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for name, frame in (("train", train_df), ("validation", validation_df)):
        missing = [column for column in expected_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} CSV dosyasında eksik sütun(lar): {missing}")
        if frame[expected_columns].isnull().any().any():
            raise ValueError(f"{name} verisinde model özelliklerinde/hedefte eksik değer var.")

    # Yalnızca belirlenmiş özellikler kullanılır; arıza modu ve ID alanları girdi değildir.
    X_train = train_df.loc[:, FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_validation = validation_df.loc[:, FEATURE_COLUMNS]
    y_validation = validation_df[TARGET_COLUMN]
    return X_train, y_train, X_validation, y_validation


def build_pipeline(class_weight=None) -> Pipeline:
    """Encoder ve sınıflandırıcıyı tek Pipeline içinde birleştir."""
    # OneHotEncoder Type kategorilerini ikili gösterime çevirir. Bilinmeyen kategori
    # gelirse hata vermemesi için ignore seçilir; encoder sadece pipeline.fit sırasında öğrenir.
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    # Sensörler sayısal olarak aynen geçirilir; bu adımda scaling uygulanmaz.
    preprocessor = ColumnTransformer(
        transformers=[
            ("type", categorical_transformer, CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    # Pipeline fit edildiğinde preprocessing de sadece X_train üzerinde fit olur.
    classifier = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )


def evaluate_model(name, model, X_validation, y_validation):
    """Validation tahmini ve istenen sınıflandırma metriklerini hesapla."""
    # Varsayılan karar eşiği 0.5: predict() sınıf etiketlerini üretir.
    predictions = model.predict(X_validation)
    # Average precision(PR-AUC) için pozitif sınıf olasılık skoru kullanılır.
    positive_class_index = list(model.classes_).index(1)
    positive_scores = model.predict_proba(X_validation)[:, positive_class_index]

    matrix = confusion_matrix(y_validation, predictions, labels=[0, 1])
    metrics = {
        "Accuracy": accuracy_score(y_validation, predictions),
        "Precision": precision_score(y_validation, predictions, zero_division=0),
        "Recall": recall_score(y_validation, predictions, zero_division=0),
        "F1-score": f1_score(y_validation, predictions, zero_division=0),
        "PR-AUC (Average Precision)": average_precision_score(y_validation, positive_scores),
    }

    # Terminalde sayısal metrikleri ve confusion matrix'i açıkça göster.
    print(f"\n{name} — Validation")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.4f}")
    print("  Confusion Matrix (satır=gerçek 0/1, sütun=tahmin 0/1):")
    print(matrix)
    return metrics, matrix


def save_confusion_matrix(name, matrix) -> Path:
    """Confusion matrix'i etiketli ve anotasyonlu PNG olarak kaydet."""
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        title=f"{name} — Validation Confusion Matrix",
        xlabel="Tahmin edilen sınıf",
        ylabel="Gerçek sınıf",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0 - Arıza yok", "1 - Arıza"],
        yticklabels=["0 - Arıza yok", "1 - Arıza"],
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=12,
            )
    fig.tight_layout()
    output_path = CONFUSION_DIR / f"{name.lower().replace(' ', '_')}_validation_confusion_matrix.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    # Çıktı klasörlerini oluştur; yalnızca model/sonuç çıktıları buraya yazılır.
    CONFUSION_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Veriyi oku ve train/validation özelliklerini ayır.
    X_train, y_train, X_validation, y_validation = load_training_and_validation()
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Validation: X={X_validation.shape}, y={y_validation.shape}")
    print(f"Özellikler: {FEATURE_COLUMNS}")
    print("Validation yalnızca değerlendirme için kullanılacak; encoder burada fit edilmiyor.")

    # İstenen iki Random Forest yapılandırmasını oluştur.
    model_a = build_pipeline(class_weight=None)
    model_b = build_pipeline(class_weight="balanced")
    models = [("Model A", model_a), ("Model B", model_b)]

    # Her model yalnızca eğitim kümesinde fit edilir.
    metric_rows = []
    for name, model in models:
        print(f"\n{name} eğitiliyor...")
        model.fit(X_train, y_train)

        # Validation'da sadece predict/predict_proba ve metrik hesabı yapılır.
        metrics, matrix = evaluate_model(name, model, X_validation, y_validation)
        metric_rows.append({"Model": name, **metrics})

        # Confusion matrix görselini results altına kaydet.
        plot_path = save_confusion_matrix(name, matrix)
        print(f"  Confusion matrix grafiği: {plot_path}")

        # Pipeline'ın tamamı (encoder + Random Forest) sonraki kullanım için saklanır.
        model_path = MODELS_DIR / f"{name.lower().replace(' ', '_')}_pipeline.joblib"
        joblib.dump(model, model_path)
        print(f"  Eğitilmiş pipeline: {model_path}")

    # Modellerin validation performansını tek tabloda karşılaştır.
    comparison = pd.DataFrame(metric_rows).set_index("Model")
    print("\nValidation performans karşılaştırması:")
    print(comparison.round(4).to_string())
    comparison_path = RESULTS_DIR / "validation_model_comparison.csv"
    comparison.to_csv(comparison_path, index=True)
    print(f"Karşılaştırma tablosu kaydedildi: {comparison_path}")

    print("\nTamamlandı: test verisi okunmadı veya değerlendirilmedi; SMOTE ve eşik değişikliği yapılmadı.")


if __name__ == "__main__":
    main()
