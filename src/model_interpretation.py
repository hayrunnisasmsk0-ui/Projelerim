"""Model A ve D için feature importance ve olasılık kalibrasyon analizi.

Sadece train/validation verileri ve mevcut pipeline'lar kullanılır. Model fit edilmez,
calibration uygulanmaz ve test verisine erişilmez.
"""

from pathlib import Path

import joblib
import matplotlib

# PNG grafiklerini arayüz gerektirmeyen backend ile üret.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss


# Proje yolları.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
MODEL_PATHS = {
    "Model A": PROJECT_ROOT / "models" / "model_a_pipeline.joblib",
    "Model D": PROJECT_ROOT / "models" / "model_d_tuned_rf_pipeline.joblib",
}
OUTPUT_DIR = PROJECT_ROOT / "results" / "model_interpretation"

TARGET_COLUMN = "Machine failure"
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
N_REPEATS = 10
RANDOM_STATE = 42
CALIBRATION_BINS = 10


def load_data_and_models():
    """Train/validation özetlerini ve mevcut, önceden eğitilmiş iki pipeline'ı yükle."""
    # Test CSV'si bu betikte tanımlı değildir ve kesinlikle açılmaz.
    for path in (TRAIN_PATH, VALIDATION_PATH, *MODEL_PATHS.values()):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli girdi bulunamadı: {path}")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    for name, frame in (("train", train_df), ("validation", validation_df)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} verisinde eksik sütun(lar): {missing}")
        if frame[required].isnull().any().any():
            raise ValueError(f"{name} verisinde özellik/hedef eksik değer içeriyor.")

    # Train sınıf oranı yalnızca bağlam/rapor içindir; yeniden fit veya yeniden örnekleme yok.
    X_validation = validation_df.loc[:, FEATURE_COLUMNS]
    y_validation = validation_df[TARGET_COLUMN].astype(int)
    models = {name: joblib.load(path) for name, path in MODEL_PATHS.items()}
    return train_df, X_validation, y_validation, models


def get_mdi_importance(model_name: str, pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encoder sonrası MDI importance al ve Type one-hot seviyelerini orijinal sütunda topla."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # get_feature_names_out, OHE'nin ürettiği Type_H/Type_L/Type_M alanlarını doğru eşleştirir.
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    if len(transformed_names) != len(importances):
        raise ValueError(f"{model_name}: encoder sütun sayısı ve feature importance boyutu uyuşmuyor.")

    encoded_rows = []
    for name, importance in zip(transformed_names, importances):
        # ColumnTransformer ad öneki kaldırılır; Type kategorileri Type olarak gruplanır.
        source_name = name.split("__", 1)[1] if "__" in name else name
        original_feature = "Type" if source_name.startswith("Type_") else source_name
        encoded_rows.append({
            "model": model_name,
            "encoded_feature": name,
            "original_feature": original_feature,
            "mdi_importance": float(importance),
        })
    encoded = pd.DataFrame(encoded_rows)
    aggregated = (
        encoded.groupby(["model", "original_feature"], as_index=False)["mdi_importance"]
        .sum()
        .rename(columns={"original_feature": "feature"})
    )
    return encoded, aggregated


def save_mdi_plots(mdi_encoded: pd.DataFrame, mdi_original: pd.DataFrame) -> None:
    """Kodlanmış MDI ayrıntısını ve orijinal özellik bazında toplamı çiz."""
    # Orijinal Type değişkeni, üç one-hot öneminin toplamı olarak gösterilir.
    pivot = mdi_original.pivot(index="feature", columns="model", values="mdi_importance")
    pivot = pivot.reindex(FEATURE_COLUMNS)
    ax = pivot.plot(kind="barh", figsize=(9, 6), color=["#4C78A8", "#F58518"])
    ax.set(title="Random Forest MDI importance — orijinal özellikler", xlabel="Önem (Gini azalımı)", ylabel="Özellik")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(title="Model")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mdi_importance_by_original_feature.png", dpi=150, bbox_inches="tight")
    plt.close()

    # İkinci grafik, Type için her one-hot kategoriyi ayrı göstererek encoding etkisini görünür kılar.
    encoded_order = mdi_encoded[mdi_encoded["model"] == "Model D"]["encoded_feature"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, model_name in zip(axes, MODEL_PATHS):
        subset = mdi_encoded[mdi_encoded["model"] == model_name].set_index("encoded_feature")
        subset = subset.reindex(encoded_order)
        ax.barh(subset.index, subset["mdi_importance"], color="#4C78A8" if model_name == "Model A" else "#F58518")
        ax.set_title(model_name)
        ax.set_xlabel("MDI importance")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_ylabel("OneHotEncoder / sensör sütunu")
    fig.suptitle("Kodlanmış sütun düzeyinde MDI importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mdi_importance_encoded_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def calculate_permutation_importance(X_validation, y_validation, models) -> pd.DataFrame:
    """Validation üzerinde orijinal sütunları permüte ederek Average Precision düşüşünü ölç."""
    rows = []
    for model_name, pipeline in models.items():
        print(f"{model_name}: validation permutation importance hesaplanıyor...")
        result = permutation_importance(
            estimator=pipeline,
            X=X_validation,
            y=y_validation,
            scoring="average_precision",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        # Veri, orijinal altı sütun olarak verildiği için Type tek özellik olarak ölçülür.
        for feature, mean, std in zip(FEATURE_COLUMNS, result.importances_mean, result.importances_std):
            rows.append({
                "model": model_name,
                "feature": feature,
                "importance_mean_average_precision_drop": float(mean),
                "importance_std": float(std),
            })
    return pd.DataFrame(rows)


def save_permutation_plot(permutation: pd.DataFrame) -> None:
    """Validation average-precision düşüşünü Model A ve D için hata çubuklarıyla çiz."""
    summary = permutation.pivot(index="feature", columns="model", values="importance_mean_average_precision_drop")
    deviations = permutation.pivot(index="feature", columns="model", values="importance_std")
    summary = summary.reindex(FEATURE_COLUMNS)
    deviations = deviations.reindex(FEATURE_COLUMNS)
    ax = summary.plot(
        kind="barh",
        xerr=deviations,
        figsize=(10, 6),
        color=["#4C78A8", "#F58518"],
        capsize=3,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        title="Validation permutation importance (scoring=average_precision)",
        xlabel="Özellik permüte edilince AP düşüşü (ortalama ± std)",
        ylabel="Orijinal özellik",
    )
    ax.grid(axis="x", alpha=0.3)
    ax.legend(title="Model")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "permutation_importance_validation.png", dpi=150, bbox_inches="tight")
    plt.close()


def calculate_calibration(X_validation, y_validation, models) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Validation Brier/log-loss ölç ve model başına reliability bin değerlerini döndür."""
    metric_rows = []
    bin_rows = []
    probabilities_by_model = {}
    for model_name, pipeline in models.items():
        # Yalnızca tahmin; model veya encoder burada fit edilmez.
        positive_index = list(pipeline.classes_).index(1)
        probabilities = pipeline.predict_proba(X_validation)[:, positive_index]
        probabilities_by_model[model_name] = probabilities
        metric_rows.append({
            "model": model_name,
            "brier_score": brier_score_loss(y_validation, probabilities),
            "log_loss": log_loss(
                y_validation,
                np.column_stack([1 - probabilities, probabilities]),
                labels=[0, 1],
            ),
            "validation_prevalence": float(y_validation.mean()),
            "mean_predicted_failure_probability": float(probabilities.mean()),
        })

        # Quantile bins örnek sayısını yaklaşık eşit tutar; gözlem yoğunluklarını ve pozitifleri yaz.
        fraction_positive, mean_predicted = calibration_curve(
            y_validation,
            probabilities,
            n_bins=CALIBRATION_BINS,
            strategy="quantile",
        )
        bin_ids = pd.qcut(pd.Series(probabilities), q=CALIBRATION_BINS, labels=False, duplicates="drop")
        for bin_id in sorted(bin_ids.dropna().unique()):
            mask = bin_ids.to_numpy() == bin_id
            bin_rows.append({
                "model": model_name,
                "bin": int(bin_id),
                "count": int(mask.sum()),
                "mean_predicted_probability": float(probabilities[mask].mean()),
                "observed_failure_rate": float(y_validation.to_numpy()[mask].mean()),
            })
        # calibration_curve değerleri CSV bins ile tutarlı mı kontrol et; uyuşmazlık hata değildir,
        # qcut sınırlarıyla sklearn bin tanımı arasındaki olası farkı yalnızca bilgi olarak sakla.
        if len(fraction_positive) != len(mean_predicted):
            raise RuntimeError("Calibration curve bin çıktıları tutarsız.")

    return pd.DataFrame(metric_rows), pd.DataFrame(bin_rows), probabilities_by_model


def save_calibration_plot(y_validation, probabilities_by_model) -> None:
    """Reliability diagram ve olasılık tahminlerinin dağılımını birlikte çiz."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    # Köşegen, mükemmel kalibrasyonu; eğrilerin sapması aşırı/eksik güveni gösterir.
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="black", label="Mükemmel kalibrasyon")
    colors = {"Model A": "#4C78A8", "Model D": "#F58518"}
    for model_name, probabilities in probabilities_by_model.items():
        fraction_positive, mean_predicted = calibration_curve(
            y_validation,
            probabilities,
            n_bins=CALIBRATION_BINS,
            strategy="quantile",
        )
        axes[0].plot(mean_predicted, fraction_positive, marker="o", label=model_name, color=colors[model_name])
        axes[1].hist(probabilities, bins=20, alpha=0.45, label=model_name, color=colors[model_name])

    axes[0].set(title="Reliability diagram (up to 10 quantile bins)", xlabel="Ortalama tahmin olasılığı", ylabel="Gözlenen arıza oranı", xlim=(0, 1), ylim=(0, 1))
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set(title="Validation olasılık dağılımı", xlabel="Arıza olasılığı", ylabel="Kayıt sayısı")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration_reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, X_validation, y_validation, models = load_data_and_models()
    print(f"Train boyutu: {train_df.shape}; arıza oranı: {train_df[TARGET_COLUMN].mean():.4%}")
    print(f"Validation boyutu: {X_validation.shape}; arıza oranı: {y_validation.mean():.4%}")
    print("Modeller değiştirilmiyor; validation'da fit, calibration veya resampling yok.")

    # Aşama A1: MDI importance Model A/D için çıkarılır; Type alt kategorileri ayrıca gruplanır.
    encoded_tables = []
    original_tables = []
    for model_name, pipeline in models.items():
        encoded, original = get_mdi_importance(model_name, pipeline)
        encoded_tables.append(encoded)
        original_tables.append(original)
    mdi_encoded = pd.concat(encoded_tables, ignore_index=True)
    mdi_original = pd.concat(original_tables, ignore_index=True)
    mdi_encoded_path = OUTPUT_DIR / "mdi_importance_encoded.csv"
    mdi_original_path = OUTPUT_DIR / "mdi_importance_by_original_feature.csv"
    mdi_encoded.to_csv(mdi_encoded_path, index=False)
    mdi_original.to_csv(mdi_original_path, index=False)
    save_mdi_plots(mdi_encoded, mdi_original)

    # Aşama A2: validation permutation importance; altı orijinal özelliği ayrı ayrı permüte et.
    permutation = calculate_permutation_importance(X_validation, y_validation, models)
    permutation_path = OUTPUT_DIR / "permutation_importance_validation.csv"
    permutation.to_csv(permutation_path, index=False)
    save_permutation_plot(permutation)

    # Aşama B: mevcut modellerin validation olasılıklarını ölç; yeniden eğitim/kalibrasyon yok.
    calibration_metrics, calibration_bins, probabilities_by_model = calculate_calibration(
        X_validation, y_validation, models
    )
    calibration_metrics_path = OUTPUT_DIR / "calibration_metrics.csv"
    calibration_bins_path = OUTPUT_DIR / "calibration_bins.csv"
    calibration_metrics.to_csv(calibration_metrics_path, index=False)
    calibration_bins.to_csv(calibration_bins_path, index=False)
    save_calibration_plot(y_validation, probabilities_by_model)

    # Terminale en önemli feature sıralamaları ve kalibrasyon ölçülerini yazdır.
    print("\nMDI importance — orijinal sütunlara göre (Type kategorileri toplandı):")
    for model_name in models:
        ranked = mdi_original[mdi_original["model"] == model_name].sort_values("mdi_importance", ascending=False)
        print(f"\n{model_name}:")
        print(ranked[["feature", "mdi_importance"]].to_string(index=False, formatters={"mdi_importance": "{:.4f}".format}))

    print("\nPermutation importance — validation Average Precision düşüşü:")
    for model_name in models:
        ranked = permutation[permutation["model"] == model_name].sort_values(
            "importance_mean_average_precision_drop", ascending=False
        )
        print(f"\n{model_name}:")
        print(ranked[["feature", "importance_mean_average_precision_drop", "importance_std"]].to_string(
            index=False,
            formatters={
                "importance_mean_average_precision_drop": "{:.4f}".format,
                "importance_std": "{:.4f}".format,
            },
        ))

    print("\nCalibration ölçüleri (validation):")
    print("Etkin reliability bin sayıları (tekrarlı olasılıklar binleri birleştirebilir):")
    print(calibration_bins.groupby("model")["bin"].nunique().to_string())
    print(calibration_metrics.to_string(index=False, formatters={
        "brier_score": "{:.5f}".format,
        "log_loss": "{:.5f}".format,
        "validation_prevalence": "{:.4%}".format,
        "mean_predicted_failure_probability": "{:.4%}".format,
    }))
    print(f"\nSonuçlar kaydedildi: {OUTPUT_DIR}")
    print("Test verisi kullanılmadı; model veya olasılık kalibrasyonu değiştirilmedi.")


if __name__ == "__main__":
    main()
