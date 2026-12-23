"""Altı kayıtlı model pipeline'ını aynı validation kümesinde karşılaştırır.

Model eğitimi yapmaz; test verisini okumaz. Mevcut modeller ve sonuçlar salt okunur.
"""

from pathlib import Path

import joblib
import matplotlib

# Grafikler ekrana pencere açmadan PNG olarak kaydedilsin.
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
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "all_model_comparison"

# Model sırası ve dosyaları; modeller yüklenir fakat fit edilmez veya değiştirilmez.
MODEL_PATHS = {
    "Model A": PROJECT_ROOT / "models" / "model_a_pipeline.joblib",
    "Model B": PROJECT_ROOT / "models" / "model_b_pipeline.joblib",
    "Model C": PROJECT_ROOT / "models" / "model_c_smote_pipeline.joblib",
    "Model D": PROJECT_ROOT / "models" / "model_d_tuned_rf_pipeline.joblib",
    "Model LR-A": PROJECT_ROOT / "models" / "model_lr_a_pipeline.joblib",
    "Model LR-B": PROJECT_ROOT / "models" / "model_lr_b_pipeline.joblib",
}

# Önceki deneylerdeki mevcut karşılaştırma CSV'si; sadece tutarlılık kontrolü için okunur.
EXISTING_SUMMARY_PATH = PROJECT_ROOT / "results" / "logistic_regression" / "validation_model_comparison.csv"
EXISTING_THRESHOLD_COMPARISON_PATH = PROJECT_ROOT / "results" / "threshold_comparison" / "threshold_comparison_long.csv"
EXISTING_THRESHOLD_PATHS = {
    "Model A": PROJECT_ROOT / "results" / "threshold_analysis" / "model_a_threshold_metrics.csv",
    "Model B": PROJECT_ROOT / "results" / "threshold_analysis" / "model_b_threshold_metrics.csv",
    "Model C": PROJECT_ROOT / "results" / "smote_experiment" / "model_c_threshold_metrics.csv",
    "Model D": PROJECT_ROOT / "results" / "hyperparameter_tuning" / "validation_threshold_metrics.csv",
    "Model LR-A": PROJECT_ROOT / "results" / "logistic_regression" / "threshold_metrics.csv",
    "Model LR-B": PROJECT_ROOT / "results" / "logistic_regression" / "threshold_metrics.csv",
}

TARGET_COLUMN = "Machine failure"
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
METRIC_TOLERANCE = 5e-5  # Eski özet tabloları yuvarlanmış olabileceğinden küçük tolerans.


def calculate_at_threshold(y_true, probabilities, threshold: float) -> dict:
    """Eşik için metrikleri ve TN/FP/FN/TP sayılarını hesapla."""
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


def canonicalize_threshold_frame(path: Path, model_name: str) -> pd.DataFrame:
    """Eski eşik CSV'sini ortak alan adlarına dönüştür."""
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} için eski threshold tablosu yok: {path}")
    frame = pd.read_csv(path)
    frame = frame.rename(columns={
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1",
        "F2-score": "f2",
        "TN": "TN",
        "FP": "FP",
        "FN": "FN",
        "TP": "TP",
    })
    if "model" in frame.columns:
        frame = frame[frame["model"] == model_name].copy()
    needed = ["threshold", "accuracy", "precision", "recall", "f1", "f2", "TN", "FP", "FN", "TP"]
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise ValueError(f"{model_name} threshold tablosunda eksik alan(lar): {missing}")
    return frame[needed].copy()


def add_check(rows: list, source: str, model: str, metric: str, threshold, current, recorded) -> None:
    """Mevcut ve yeniden hesaplanan değerleri karşılaştırma raporuna ekle."""
    if pd.isna(recorded):
        difference = np.nan
        consistent = False
    else:
        difference = abs(float(current) - float(recorded))
        consistent = difference <= METRIC_TOLERANCE
    explanation = ""
    if source == "existing_validation_summary" and model == "Model B" and not consistent:
        explanation = (
            "Eski train_model.py özeti model.predict() argmax kullandı; class 1 olasılığı tam 0.50 olan "
            "tek gerçek arıza argmax ile class 0, >=0.50 threshold kuralıyla class 1 sayıldı."
        )
    rows.append({
        "source": source,
        "model": model,
        "threshold": threshold,
        "metric": metric,
        "recomputed": current,
        "recorded": recorded,
        "absolute_difference": difference,
        "consistent_within_tolerance": consistent,
        "explanation": explanation,
    })


def check_existing_results(validation_metrics: pd.DataFrame, thresholds: pd.DataFrame,
                           comparison_probabilities: dict) -> pd.DataFrame:
    """Önceki summary ve threshold CSV'leriyle yeni sonuçların tutarlılığını ölç."""
    checks = []

    # Önceki altı model karşılaştırma CSV'sindeki threshold=0.50 metriklerini kontrol et.
    if EXISTING_SUMMARY_PATH.is_file():
        summary = pd.read_csv(EXISTING_SUMMARY_PATH)
        model_name_map = {
            "Model A": "Model A",
            "Model B": "Model B",
            "Model C": "Model C (SMOTENC)",
            "Model D": "Model D (Tuned Random Forest)",
            "Model LR-A": "Model LR-A",
            "Model LR-B": "Model LR-B",
        }
        summary_metric_map = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "average_precision": "PR-AUC (Average Precision)",
        }
        for model_name in MODEL_PATHS:
            row = summary[summary["Model"] == model_name_map[model_name]]
            if row.empty:
                for metric in summary_metric_map:
                    add_check(checks, "existing_validation_summary", model_name, metric, 0.50,
                              validation_metrics.loc[validation_metrics["model"] == model_name, metric].iloc[0], np.nan)
                continue
            row = row.iloc[0]
            current = validation_metrics[validation_metrics["model"] == model_name].iloc[0]
            for metric, column in summary_metric_map.items():
                add_check(checks, "existing_validation_summary", model_name, metric, 0.50,
                          current[metric], row[column])

    # Her modele ait önceki threshold CSV'sinin 11 eşik sonucunu karşılaştır.
    for model_name, path in EXISTING_THRESHOLD_PATHS.items():
        old = canonicalize_threshold_frame(path, model_name)
        new = thresholds[thresholds["model"] == model_name]
        old_thresholds = set(old["threshold"].round(2))
        new_thresholds = set(new["threshold"].round(2))
        if old_thresholds != new_thresholds:
            add_check(checks, "existing_threshold_csv", model_name, "threshold_grid", np.nan,
                      len(new_thresholds), len(old_thresholds))
            continue
        metrics_to_check = ["accuracy", "precision", "recall", "f1", "f2", "TN", "FP", "FN", "TP"]
        for threshold in THRESHOLDS:
            old_row = old[np.isclose(old["threshold"], threshold)].iloc[0]
            new_row = new[(new["threshold"] - threshold).abs() < 1e-9].iloc[0]
            for metric in metrics_to_check:
                add_check(checks, "existing_threshold_csv", model_name, metric, threshold,
                          new_row[metric], old_row[metric])

    # Önceki A/B/C threshold_comparison tablosuyla ayrıca aynı 11 eşiği doğrula.
    if EXISTING_THRESHOLD_COMPARISON_PATH.is_file():
        prior = pd.read_csv(EXISTING_THRESHOLD_COMPARISON_PATH)
        metric_names = {"precision": "precision", "recall": "recall", "f1": "f1", "f2": "f2",
                        "FP": "FP", "FN": "FN", "TP": "TP"}
        for model_name in ("Model A", "Model B", "Model C"):
            prior_rows = prior[prior["model"] == model_name]
            new_rows = thresholds[thresholds["model"] == model_name]
            for threshold in THRESHOLDS:
                old_row = prior_rows[np.isclose(prior_rows["threshold"], threshold)]
                new_row = new_rows[np.isclose(new_rows["threshold"], threshold)]
                if old_row.empty or new_row.empty:
                    continue
                old_row, new_row = old_row.iloc[0], new_row.iloc[0]
                for metric, column in metric_names.items():
                    add_check(checks, "existing_all_model_threshold_comparison", model_name, metric, threshold,
                              new_row[column], old_row[column])

    return pd.DataFrame(checks)


def save_confusion_plots(validation_metrics: pd.DataFrame) -> None:
    """Her model için threshold 0.50 confusion matrix PNG'si oluştur."""
    for _, row in validation_metrics.iterrows():
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        image = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=ax)
        ax.set(
            title=f"{row['model']} — Validation (threshold=0.50)",
            xlabel="Tahmin edilen sınıf",
            ylabel="Gerçek sınıf",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["0 - Arıza yok", "1 - Arıza"],
            yticklabels=["0 - Arıza yok", "1 - Arıza"],
        )
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center")
        fig.tight_layout()
        safe_name = row["model"].lower().replace(" ", "_").replace("-", "_")
        fig.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_metric_panels(thresholds: pd.DataFrame, columns, labels, filename: str, title: str,
                       panel_ylabel: str) -> None:
    """İki metrik için altı modelin ortak threshold eğrilerini çiz."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True)
    palette = dict(zip(MODEL_PATHS, plt.cm.tab10.colors[:len(MODEL_PATHS)]))
    for ax, column, label in zip(axes, columns, labels):
        for model_name in MODEL_PATHS:
            subset = thresholds[thresholds["model"] == model_name].sort_values("threshold")
            ax.plot(subset["threshold"], subset[column], marker="o", linewidth=1.8,
                    label=model_name, color=palette[model_name])
        ax.set(title=label, xlabel="Threshold", ylabel=panel_ylabel)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(THRESHOLDS)
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (VALIDATION_PATH, *MODEL_PATHS.values()):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli girdi bulunamadı: {path}")

    # Tek validation CSV'sini oku; train/test verisi bu karşılaştırmada kullanılmaz.
    validation = pd.read_csv(VALIDATION_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in validation.columns]
    if missing:
        raise ValueError(f"Validation CSV'sinde eksik sütun(lar): {missing}")
    if validation[required].isnull().any().any():
        raise ValueError("Validation özelliklerinde/hedefinde eksik değer bulundu.")
    X_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[TARGET_COLUMN].astype(int)
    print(f"Aynı validation kümesi: {len(validation):,} kayıt; arıza sayısı={int(y_validation.sum())}")

    # Her pipeline'ı yükle ve arıza sınıfı 1'in sütununu classes_ üzerinden bul.
    models = {}
    probabilities_by_model = {}
    threshold_rows = []
    validation_rows = []
    for model_name, path in MODEL_PATHS.items():
        pipeline = joblib.load(path)
        classes = list(pipeline.classes_)
        if 1 not in classes:
            raise ValueError(f"{model_name}: classes_ içinde arıza sınıfı 1 bulunamadı: {classes}")
        positive_column = classes.index(1)
        probabilities = pipeline.predict_proba(X_validation)[:, positive_column]
        if probabilities.shape[0] != len(y_validation):
            raise ValueError(f"{model_name}: predict_proba satır sayısı validation ile eşleşmiyor.")
        models[model_name] = pipeline
        probabilities_by_model[model_name] = probabilities

        # 0.50 eşiği için tüm istenen metrikleri tek validation olasılığı üzerinden hesapla.
        row_050 = calculate_at_threshold(y_validation, probabilities, 0.50)
        average_precision = average_precision_score(y_validation, probabilities)
        validation_rows.append({
            "model": model_name,
            **row_050,
            "average_precision": average_precision,
            "probability_classes_order": str(classes),
            "positive_class_probability_column": positive_column,
            "probabilities_exactly_0_50": int(np.count_nonzero(probabilities == 0.50)),
        })
        tie_count = int(np.count_nonzero(probabilities == 0.50))
        print(
            f"{model_name}: classes_={classes}, class 1 probability sütunu={positive_column}, "
            f"tam 0.50 olasılık sayısı={tie_count}"
        )

        # Aynı olasılıklarda tüm ortak threshold'ları uygula; pipeline fit edilmez.
        for threshold in THRESHOLDS:
            threshold_rows.append({
                "model": model_name,
                **calculate_at_threshold(y_validation, probabilities, threshold),
                "average_precision": average_precision,
            })

    validation_metrics = pd.DataFrame(validation_rows)
    threshold_comparison = pd.DataFrame(threshold_rows)

    # En iyi F1/F2 eşiğini grid içinde bul; eşit en iyi sonuçlar varsa hepsini raporla.
    best_rows = []
    for model_name in MODEL_PATHS:
        subset = threshold_comparison[threshold_comparison["model"] == model_name]
        for metric in ("f1", "f2"):
            best_value = subset[metric].max()
            for _, row in subset[subset[metric] == best_value].iterrows():
                best_rows.append({
                    "model": model_name,
                    "metric": metric.upper(),
                    "best_threshold": row["threshold"],
                    "score": best_value,
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "FP": row["FP"],
                    "FN": row["FN"],
                    "TP": row["TP"],
                    "TN": row["TN"],
                })
    best_thresholds = pd.DataFrame(best_rows)

    # Önceki mevcut özet/threshold dosyalarıyla farklılıkları raporla; hiçbirini değiştirme.
    consistency = check_existing_results(validation_metrics, threshold_comparison, probabilities_by_model)

    # İstenen ana CSV çıktıları.
    validation_metrics.to_csv(OUTPUT_DIR / "validation_metrics_all_models.csv", index=False)
    threshold_comparison.to_csv(OUTPUT_DIR / "threshold_comparison_all_models.csv", index=False)
    best_thresholds.to_csv(OUTPUT_DIR / "best_thresholds_all_models.csv", index=False)
    consistency.to_csv(OUTPUT_DIR / "consistency_check_report.csv", index=False)

    # Eşik 0.50 confusion matrix grafikleri ve eşik eğrileri.
    save_confusion_plots(validation_metrics)
    plot_metric_panels(
        threshold_comparison,
        ("precision", "recall"),
        ("Precision", "Recall"),
        "precision_recall_comparison.png",
        "Altı model: Precision / Recall — ortak validation eşikleri",
        "Skor",
    )
    plot_metric_panels(
        threshold_comparison,
        ("f1", "f2"),
        ("F1-score", "F2-score"),
        "f1_f2_comparison.png",
        "Altı model: F1 / F2 — ortak validation eşikleri",
        "Skor",
    )
    plot_metric_panels(
        threshold_comparison,
        ("FP", "FN"),
        ("Yanlış alarm (FP)", "Kaçırılan arıza (FN)"),
        "fp_fn_comparison.png",
        "Altı model: yanlış alarm / kaçırılan arıza — ortak validation eşikleri",
        "Kayıt sayısı",
    )

    # Validation=0.50 metrik karşılaştırması, tek metrik sıralaması yerine dengeyi görünür kılar.
    comparison_plot, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ordered_models = list(MODEL_PATHS)
    plot_data = validation_metrics.set_index("model").loc[ordered_models]
    plot_data[["precision", "recall", "f1", "average_precision"]].plot(
        kind="bar", ax=axes[0], rot=25, color=["#4C78A8", "#E45756", "#72B7B2", "#F2CF5B"]
    )
    axes[0].set(title="Threshold=0.50 metrikleri", ylabel="Skor", ylim=(0, 1))
    axes[0].legend(["Precision", "Recall", "F1", "Average Precision"], fontsize=8)
    plot_data[["FP", "FN"]].plot(kind="bar", ax=axes[1], rot=25, color=["#E45756", "#4C78A8"])
    axes[1].set(title="Threshold=0.50 hata adetleri", ylabel="Kayıt sayısı")
    axes[1].legend(["FP — yanlış alarm", "FN — kaçırılan arıza"], fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    comparison_plot.tight_layout()
    comparison_plot.savefig(OUTPUT_DIR / "validation_metrics_and_errors_at_0_50.png", dpi=150, bbox_inches="tight")
    plt.close(comparison_plot)

    # Okunabilir terminal raporu: point estimate, en iyi grid eşikleri ve tutarlılık kontrolü.
    print("\nValidation metrikleri — threshold=0.50:")
    print(validation_metrics[["model", "accuracy", "precision", "recall", "f1", "average_precision", "FP", "FN", "TP", "TN"]]
          .to_string(index=False, formatters={
              "accuracy": "{:.4f}".format,
              "precision": "{:.4f}".format,
              "recall": "{:.4f}".format,
              "f1": "{:.4f}".format,
              "average_precision": "{:.4f}".format,
          }))
    print("\nGrid içinde en iyi F1/F2 eşikleri:")
    print(best_thresholds.to_string(index=False, formatters={
        "best_threshold": "{:.2f}".format,
        "score": "{:.4f}".format,
        "precision": "{:.4f}".format,
        "recall": "{:.4f}".format,
    }))
    inconsistent = consistency[~consistency["consistent_within_tolerance"]]
    print(f"\nMevcut sonuçlarla consistency kontrolleri: {len(consistency) - len(inconsistent)}/{len(consistency)} tutarlı")
    if not inconsistent.empty:
        print("Fark bulunan kontroller:")
        print(inconsistent.to_string(index=False))
    else:
        print(f"Tolerans {METRIC_TOLERANCE:g} içinde fark yok.")
    print(f"\nTüm yeni çıktılar: {OUTPUT_DIR}")
    print("Test verisi kullanılmadı; modeller yeniden eğitilmedi/değiştirilmedi; nihai seçim yapılmadı.")


if __name__ == "__main__":
    main()
