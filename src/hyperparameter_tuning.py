"""Model A yaklaşımı için Random Forest hiperparametre araması.

Yalnızca train verisiyle CV ve refit yapılır; validation değerlendirme içindir.
Bu betik test verisini okumaz ve Model A/B/C dosyalarına yazmaz.
"""

from pathlib import Path
import json
import time

import joblib
import matplotlib

# Grafikler etkileşimsiz ortamda PNG olarak kaydedilir.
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
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Girdiler ve çıktılar proje köküne göre adreslenir.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
BASELINE_METRICS_PATH = PROJECT_ROOT / "results" / "smote_experiment" / "validation_metric_comparison.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "hyperparameter_tuning"
MODEL_PATH = PROJECT_ROOT / "models" / "model_d_tuned_rf_pipeline.joblib"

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
N_ITER = 30
N_SPLITS = 3


def load_training_and_validation():
    """Yalnızca train ve validation CSV'lerini oku; hedef sızıntısı olan alanları seçme."""
    # Test dosyası bu betikte kullanılmaz veya açılmaz.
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

    # Model girdileri Model A ile aynıdır: Type + beş sayısal sensör.
    X_train = train_df.loc[:, FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].astype(int).copy()
    X_validation = validation_df.loc[:, FEATURE_COLUMNS].copy()
    y_validation = validation_df[TARGET_COLUMN].astype(int).copy()
    return X_train, y_train, X_validation, y_validation


def build_pipeline() -> Pipeline:
    """Ön işleme ve Random Forest'ı CV içinde birlikte fit edilen pipeline olarak kur."""
    # Her CV fold'unda bu encoder yalnızca o fold'un eğitim bölümünde fit edilir.
    preprocessor = ColumnTransformer(
        transformers=[
            ("type", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        random_state=RANDOM_STATE,
        # CV paralelliğini RandomizedSearchCV yönetir; iç içe paralellikten kaçın.
        n_jobs=1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def metrics_for_threshold(y_true, positive_probabilities, threshold: float) -> dict:
    """Bir karar eşiğinde sınıflandırma ölçütlerini ve TN/FP/FN/TP'yi hesapla."""
    predictions = (positive_probabilities >= threshold).astype(int)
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


def save_confusion_plot(matrix, path: Path) -> None:
    """Validation 0.50 eşiği confusion matrix'ini görselleştir."""
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        title="Model D — Validation Confusion Matrix (threshold=0.50)",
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
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started_at = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Veri dosyalarında yalnızca train ve validation okunur.
    X_train, y_train, X_validation, y_validation = load_training_and_validation()
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Validation: X={X_validation.shape}, y={y_validation.shape}")
    print("Test verisi okunmayacak.")

    # StratifiedKFold, azınlık arıza oranını her fold'da korumaya yardımcı olur.
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"f1": "f1", "average_precision": "average_precision"}
    parameter_distributions = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    }
    total_combinations = 3 * 3 * 3 * 3 * 2
    print(
        f"RandomizedSearchCV: {N_ITER}/{total_combinations} kombinasyon örneği, "
        f"{N_SPLITS}-katlı StratifiedKFold => {N_ITER * N_SPLITS} CV fit"
    )
    print("Çoklu scoring: F1 ve Average Precision; seçim/refit ölçütü: Average Precision")

    # Arama her fold'da tüm Pipeline'ı fit eder; OneHotEncoder fold eğitim verisi dışında öğrenmez.
    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=parameter_distributions,
        n_iter=N_ITER,
        scoring=scoring,
        refit="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        pre_dispatch="n_jobs",
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )
    search_started = time.perf_counter()
    search.fit(X_train, y_train)
    search_duration = time.perf_counter() - search_started
    best_model = search.best_estimator_

    # Tüm CV denemelerinin sonuçlarını kaydet; sıralama refit ölçütü olan AP'ye göredir.
    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_average_precision")
    cv_results_path = OUTPUT_DIR / "randomized_search_cv_results.csv"
    cv_results.to_csv(cv_results_path, index=False)

    # En iyi model ve arama ayarlarını insan tarafından okunabilir JSON'a yaz.
    params_payload = {
        "best_params": search.best_params_,
        "refit_metric": "average_precision",
        "best_cv_average_precision": float(search.best_score_),
        "best_cv_f1": float(cv_results.loc[cv_results["rank_test_average_precision"] == 1, "mean_test_f1"].iloc[0]),
        "n_iter": N_ITER,
        "parameter_combinations_total": total_combinations,
        "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
        "random_state": RANDOM_STATE,
        "search_duration_seconds": search_duration,
    }
    params_path = OUTPUT_DIR / "best_parameters.json"
    params_path.write_text(json.dumps(params_payload, indent=2, ensure_ascii=False))

    print("\nEn iyi parametreler (Average Precision ile seçildi):")
    print(json.dumps(search.best_params_, indent=2, ensure_ascii=False))
    print(f"En iyi CV Average Precision: {search.best_score_:.4f}")
    print(f"En iyi AP adayının ortalama CV F1: {params_payload['best_cv_f1']:.4f}")
    print("En iyi aday için CV ortalama ± std:")
    best_cv_row = cv_results.loc[cv_results["rank_test_average_precision"] == 1].iloc[0]
    print(
        f"  F1: {best_cv_row['mean_test_f1']:.4f} ± {best_cv_row['std_test_f1']:.4f}; "
        f"Average Precision: {best_cv_row['mean_test_average_precision']:.4f} "
        f"± {best_cv_row['std_test_average_precision']:.4f}"
    )

    # RandomizedSearchCV refit'i yalnızca tüm train verisinde yaptı; validation bu noktaya dek fit edilmedi.
    # Validation üzerinde threshold=0.50 ile standart değerlendirme yap.
    positive_class_index = list(best_model.classes_).index(1)
    validation_probabilities = best_model.predict_proba(X_validation)[:, positive_class_index]
    default_result = metrics_for_threshold(y_validation, validation_probabilities, 0.50)
    default_predictions = (validation_probabilities >= 0.50).astype(int)
    default_matrix = confusion_matrix(y_validation, default_predictions, labels=[0, 1])
    average_precision = average_precision_score(y_validation, validation_probabilities)
    validation_metrics = {
        "model": "Model D (Tuned Random Forest)",
        "threshold": 0.50,
        "accuracy": default_result["accuracy"],
        "precision": default_result["precision"],
        "recall": default_result["recall"],
        "f1": default_result["f1"],
        "f2": default_result["f2"],
        "average_precision": average_precision,
        "TN": default_result["TN"],
        "FP": default_result["FP"],
        "FN": default_result["FN"],
        "TP": default_result["TP"],
    }
    validation_metrics_path = OUTPUT_DIR / "validation_metrics_threshold_0_50.csv"
    pd.DataFrame([validation_metrics]).to_csv(validation_metrics_path, index=False)

    print("\nModel D — Validation (threshold=0.50)")
    for metric in ("accuracy", "precision", "recall", "f1", "f2", "average_precision"):
        print(f"  {metric}: {validation_metrics[metric]:.4f}")
    print("  Confusion Matrix (TN/FP/FN/TP):")
    print(default_matrix)
    print(
        f"  TN={default_result['TN']}, FP={default_result['FP']}, "
        f"FN={default_result['FN']}, TP={default_result['TP']}"
    )

    # Eşik analizi aynı validation olasılıklarında yapılır; validation üzerinde fit yoktur.
    threshold_results = pd.DataFrame([
        metrics_for_threshold(y_validation, validation_probabilities, threshold)
        for threshold in THRESHOLDS
    ])
    threshold_path = OUTPUT_DIR / "validation_threshold_metrics.csv"
    threshold_results.to_csv(threshold_path, index=False)
    print("\nValidation threshold analizi:")
    print(threshold_results[["threshold", "precision", "recall", "f1", "f2", "FP", "FN", "TP"]]
          .to_string(index=False, formatters={
              "threshold": "{:.2f}".format,
              "precision": "{:.4f}".format,
              "recall": "{:.4f}".format,
              "f1": "{:.4f}".format,
              "f2": "{:.4f}".format,
          }))
    # Eşik aralığı içindeki en iyi F1/F2 değerlerini ve hata sayılarını da özetle.
    for metric in ("f1", "f2"):
        best_value = threshold_results[metric].max()
        best_rows = threshold_results[threshold_results[metric] == best_value]
        for _, best_row in best_rows.iterrows():
            print(
                f"En iyi {metric.upper()}: {best_value:.4f} @ threshold={best_row['threshold']:.2f}; "
                f"FP={int(best_row['FP'])}, FN={int(best_row['FN'])}, TP={int(best_row['TP'])}"
            )

    # Threshold eğrileri: Precision/Recall ile F1/F2 ayrı görsellerde.
    for columns, filename, title in (
        (("precision", "recall"), "validation_precision_recall_by_threshold.png", "Model D: Precision ve Recall"),
        (("f1", "f2"), "validation_f1_f2_by_threshold.png", "Model D: F1 ve F2"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for column in columns:
            ax.plot(threshold_results["threshold"], threshold_results[column], marker="o", label=column.upper())
        ax.set(title=title, xlabel="Threshold", ylabel="Skor", ylim=(0, 1.05))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
    save_confusion_plot(default_matrix, OUTPUT_DIR / "validation_confusion_matrix_threshold_0_50.png")

    # Önceki validation özetindeki A/B/C sonuçlarına Model D'yi ekleyerek karşılaştır.
    # Bu, sonuç CSV'si okumasıdır; modelleri veya test verisini kullanmaz.
    comparison_path = OUTPUT_DIR / "validation_model_comparison.csv"
    metric_map = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "average_precision": "PR-AUC (Average Precision)",
    }
    if BASELINE_METRICS_PATH.is_file():
        baseline = pd.read_csv(BASELINE_METRICS_PATH)
        comparison = baseline.copy()
        d_row = {
            "Model": "Model D (Tuned Random Forest)",
            **{metric_map[key]: validation_metrics[key] for key in metric_map},
        }
        comparison = pd.concat([comparison, pd.DataFrame([d_row])], ignore_index=True, sort=False)
    else:
        comparison = pd.DataFrame([{
            "Model": "Model D (Tuned Random Forest)",
            **{metric_map[key]: validation_metrics[key] for key in metric_map},
        }])
    comparison.to_csv(comparison_path, index=False)

    # Aynı validation metriği üzerinde A/B/C/D'yi görsel olarak da karşılaştır.
    plot_metrics = ["Recall", "F1-score", "PR-AUC (Average Precision)"]
    plot_data = comparison.set_index("Model")[plot_metrics]
    ax = plot_data.plot(kind="bar", figsize=(10, 6), rot=15)
    ax.set_title("Validation karşılaştırması: Model A/B/C/D")
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    comparison_plot_path = OUTPUT_DIR / "validation_model_comparison.png"
    plt.savefig(comparison_plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Sadece yeni Model D dosyasını kaydet; baseline ve SMOTENC modelleri aynen korunur.
    joblib.dump(best_model, MODEL_PATH)
    total_duration = time.perf_counter() - started_at
    params_payload["total_duration_seconds"] = total_duration
    params_path.write_text(json.dumps(params_payload, indent=2, ensure_ascii=False))

    print("\nValidation karşılaştırması (A/B/C mevcut sonuçları ve yeni D):")
    print(comparison.to_string(index=False, formatters={
        "Accuracy": "{:.4f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
        "F1-score": "{:.4f}".format,
        "PR-AUC (Average Precision)": "{:.4f}".format,
    }))
    print(f"\nArama süresi: {search_duration:.1f} saniye")
    print(f"Toplam süre: {total_duration:.1f} saniye")
    print(f"En iyi pipeline kaydedildi: {MODEL_PATH}")
    print(f"Sonuçlar: {OUTPUT_DIR}")
    print("Tamamlandı: test verisi kullanılmadı; Model A/B/C pipeline'ları değiştirilmedi.")


if __name__ == "__main__":
    main()
