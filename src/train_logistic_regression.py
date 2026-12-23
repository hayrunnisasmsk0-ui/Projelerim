"""İki Logistic Regression pipeline'ı eğitir ve validation verisinde değerlendirir."""

from pathlib import Path
import time
import warnings

import joblib
import matplotlib

# Matplotlib grafiklerini GUI olmadan PNG olarak kaydet.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.exceptions import ConvergenceWarning


# Proje köküne göre yalnızca train ve validation girdileri tanımlıdır.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "logistic_regression"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_COMPARISON_PATH = PROJECT_ROOT / "results" / "hyperparameter_tuning" / "validation_model_comparison.csv"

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
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
RANDOM_STATE = 42
MAX_ITER = 2000


def load_training_and_validation():
    """Yalnızca train/validation CSV'lerini oku ve izin verilen X/y alanlarını ayır."""
    # Test verisi bu betikte tanımlanmaz, açılmaz veya okunmaz.
    for path in (TRAIN_PATH, VALIDATION_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli veri dosyası bulunamadı: {path}")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for split_name, frame in (("train", train_df), ("validation", validation_df)):
        missing = [column for column in required_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{split_name} CSV dosyasında eksik sütun(lar): {missing}")
        if frame[required_columns].isnull().any().any():
            raise ValueError(f"{split_name} verisinde özellik/hedef eksik değer içeriyor.")

    # X'te sadece Type ve beş sensör var; ID/failure-mode sütunları seçilmez.
    X_train = train_df.loc[:, FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].astype(int).copy()
    X_validation = validation_df.loc[:, FEATURE_COLUMNS].copy()
    y_validation = validation_df[TARGET_COLUMN].astype(int).copy()
    return X_train, y_train, X_validation, y_validation


def build_pipeline(class_weight=None) -> Pipeline:
    """OneHotEncoder ve StandardScaler'ı Logistic Regression ile tek Pipeline'da birleştir."""
    # ColumnTransformer fit edilirken Type kategorileri OHE'ye, sensörler StandardScaler'a gider.
    # Pipeline'ın tamamı sadece X_train üzerinde fit edileceği için validation istatistikleri öğrenilmez.
    preprocessor = ColumnTransformer(
        transformers=[
            ("type", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        solver="lbfgs",
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        max_iter=MAX_ITER,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def metrics_at_threshold(y_true, probabilities, threshold: float) -> dict:
    """Eşik üzerinden tahmin edip metrikleri ve confusion matrix bileşenlerini döndür."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "f2": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def fit_and_check_convergence(model_name: str, pipeline, X_train, y_train):
    """Pipeline'ı train üzerinde fit et ve ConvergenceWarning olup olmadığını kaydet."""
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    convergence_messages = [
        str(item.message) for item in caught_warnings if issubclass(item.category, ConvergenceWarning)
    ]
    if convergence_messages:
        print(f"{model_name}: ConvergenceWarning görüldü:")
        for message in convergence_messages:
            print(f"  {message}")
    else:
        print(f"{model_name}: ConvergenceWarning yok (fit {fit_seconds:.2f} sn).")
    return fit_seconds, convergence_messages


def save_confusion_plot(model_name: str, matrix) -> Path:
    """0.50 eşiğindeki confusion matrix'i görsel olarak kaydet."""
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        title=f"{model_name} — Validation Confusion Matrix (threshold=0.50)",
        xlabel="Tahmin edilen sınıf",
        ylabel="Gerçek sınıf",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0 - Arıza yok", "1 - Arıza"],
        yticklabels=["0 - Arıza yok", "1 - Arıza"],
    )
    for row in range(2):
        for column in range(2):
            ax.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    fig.tight_layout()
    path = OUTPUT_DIR / f"{model_name.lower().replace(' ', '_').replace('-', '_')}_confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_threshold_plots(threshold_results: pd.DataFrame) -> None:
    """LR-A/LR-B precision-recall ve F1-F2 eşik eğrilerini karşılaştır."""
    for metric_columns, labels, filename, title in (
        (("precision", "recall"), ("Precision", "Recall"), "precision_recall_by_threshold.png", "Logistic Regression: Precision / Recall"),
        (("f1", "f2"), ("F1-score", "F2-score"), "f1_f2_by_threshold.png", "Logistic Regression: F1 / F2"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for model_name, subset in threshold_results.groupby("model", sort=False):
            subset = subset.sort_values("threshold")
            for column, label in zip(metric_columns, labels):
                ax.plot(
                    subset["threshold"],
                    subset[column],
                    marker="o",
                    label=f"{model_name} — {label}",
                )
        ax.set(title=title, xlabel="Threshold", ylabel="Skor", ylim=(0, 1.05))
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Veri yükle; yalnızca train'de fit, validation'da predict/metric yapılacak.
    X_train, y_train, X_validation, y_validation = load_training_and_validation()
    print(f"Train: X={X_train.shape}, y={y_train.shape}; arıza sayısı={int(y_train.sum())}")
    print(f"Validation: X={X_validation.shape}, y={y_validation.shape}; arıza sayısı={int(y_validation.sum())}")
    print(f"Özellikler: {FEATURE_COLUMNS}")
    print("Ön işleme sadece train verisinde fit edilir; validation verisi fit edilmez.")

    # Model LR-A standart; Model LR-B azınlık sınıfa balanced ağırlık uygular.
    models = [
        ("Model LR-A", build_pipeline(class_weight=None), "model_lr_a_pipeline.joblib"),
        ("Model LR-B", build_pipeline(class_weight="balanced"), "model_lr_b_pipeline.joblib"),
    ]
    validation_metric_rows = []
    threshold_tables = []
    fit_records = []

    for model_name, pipeline, filename in models:
        print(f"\n{model_name} eğitiliyor (solver=lbfgs, max_iter={MAX_ITER})...")
        fit_seconds, convergence_messages = fit_and_check_convergence(
            model_name, pipeline, X_train, y_train
        )
        fit_records.append({
            "model": model_name,
            "solver": "lbfgs",
            "max_iter": MAX_ITER,
            "fit_seconds": fit_seconds,
            "convergence_warning": bool(convergence_messages),
            "warning_details": " | ".join(convergence_messages),
        })

        # Validation olasılıkları hesaplanır; pipeline'ın fit adımları burada çağrılmaz.
        positive_index = list(pipeline.classes_).index(1)
        probabilities = pipeline.predict_proba(X_validation)[:, positive_index]

        # İstenen standart değerlendirme: threshold=0.50.
        default = metrics_at_threshold(y_validation, probabilities, threshold=0.50)
        default_row = {
            "model": model_name,
            **default,
            "average_precision": average_precision_score(y_validation, probabilities),
        }
        validation_metric_rows.append(default_row)
        matrix = confusion_matrix(
            y_validation,
            (probabilities >= 0.50).astype(int),
            labels=[0, 1],
        )

        print(f"{model_name} — Validation (threshold=0.50)")
        for metric in ("accuracy", "precision", "recall", "f1", "average_precision"):
            print(f"  {metric}: {default_row[metric]:.4f}")
        print("  Confusion Matrix (satır=gerçek 0/1, sütun=tahmin 0/1):")
        print(matrix)
        print(f"  TN={default['TN']}, FP={default['FP']}, FN={default['FN']}, TP={default['TP']}")

        # İstenen aralıkta sabit olasılık tahminlerini threshold değerlerine göre değerlendir.
        threshold_rows = [
            {"model": model_name, **metrics_at_threshold(y_validation, probabilities, threshold)}
            for threshold in THRESHOLDS
        ]
        threshold_tables.extend(threshold_rows)

        # Yeni pipeline'ları ayrı dosya adlarıyla kaydet; Random Forest dosyalarına dokunma.
        model_path = MODELS_DIR / filename
        joblib.dump(pipeline, model_path)
        print(f"Pipeline kaydedildi: {model_path}")
        plot_path = save_confusion_plot(model_name, matrix)
        print(f"Confusion matrix grafiği: {plot_path}")

    # Her iki modelin validation metriklerini ve threshold tablolarını kaydet.
    validation_metrics = pd.DataFrame(validation_metric_rows)
    validation_metrics_path = OUTPUT_DIR / "validation_metrics_threshold_0_50.csv"
    validation_metrics.to_csv(validation_metrics_path, index=False)

    threshold_results = pd.DataFrame(threshold_tables)
    threshold_path = OUTPUT_DIR / "threshold_metrics.csv"
    threshold_results.to_csv(threshold_path, index=False)
    save_threshold_plots(threshold_results)

    # Önceki Random Forest A-D validation özetini kopyala ve LR satırlarını ekle.
    # Kaynak CSV salt okunur; karşılaştırma ayrı yeni dosyaya yazılır.
    model_comparison_path = OUTPUT_DIR / "validation_model_comparison.csv"
    comparison_rows = []
    if BASELINE_COMPARISON_PATH.is_file():
        baseline = pd.read_csv(BASELINE_COMPARISON_PATH)
        comparison_rows.append(baseline)
    logistic_comparison = validation_metrics[[
        "model", "accuracy", "precision", "recall", "f1", "average_precision"
    ]].rename(columns={
        "model": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "average_precision": "PR-AUC (Average Precision)",
    })
    comparison_rows.append(logistic_comparison)
    comparison = pd.concat(comparison_rows, ignore_index=True, sort=False)
    comparison.to_csv(model_comparison_path, index=False)

    # Modelleri Recall, F1 ve AP sütunlarında görsel olarak karşılaştır.
    plot_columns = ["Recall", "F1-score", "PR-AUC (Average Precision)"]
    plot_data = comparison.set_index("Model")[plot_columns]
    ax = plot_data.plot(kind="bar", figsize=(11, 6), rot=18)
    ax.set(title="Validation metrikleri: Random Forest ve Logistic Regression", ylabel="Skor", ylim=(0, 1))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    comparison_plot_path = OUTPUT_DIR / "validation_model_comparison.png"
    plt.savefig(comparison_plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Eğitim süreleri ve convergence kontrollerini de kaydet.
    fit_report = pd.DataFrame(fit_records)
    fit_report_path = OUTPUT_DIR / "fit_and_convergence_report.csv"
    fit_report.to_csv(fit_report_path, index=False)

    print("\nThreshold sonuçları (Precision/Recall/F1/F2):")
    print(threshold_results[["model", "threshold", "precision", "recall", "f1", "f2"]].to_string(
        index=False,
        formatters={
            "threshold": "{:.2f}".format,
            "precision": "{:.4f}".format,
            "recall": "{:.4f}".format,
            "f1": "{:.4f}".format,
            "f2": "{:.4f}".format,
        },
    ))
    print("\nValidation model karşılaştırması (RF A-D ve Logistic Regression):")
    print(comparison.to_string(index=False, formatters={
        "Accuracy": "{:.4f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
        "F1-score": "{:.4f}".format,
        "PR-AUC (Average Precision)": "{:.4f}".format,
    }))
    print(f"\nConvergence raporu: {fit_report_path}")
    print(f"Sonuçlar: {OUTPUT_DIR}")
    print("Tamamlandı: test verisi kullanılmadı; threshold seçimi kesinleştirilmedi; RF modelleri değiştirilmedi.")


if __name__ == "__main__":
    main()
