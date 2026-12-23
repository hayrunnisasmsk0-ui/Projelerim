"""Model A/B/C mevcut validation threshold CSV'lerini karşılaştırır.

Bu betik model eğitmez, pipeline yüklemez ve test verisine erişmez.
"""

from pathlib import Path

import matplotlib

# Grafikler ekrana pencere açmadan PNG olarak kaydedilsin.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "Model A": PROJECT_ROOT / "results" / "threshold_analysis" / "model_a_threshold_metrics.csv",
    "Model B": PROJECT_ROOT / "results" / "threshold_analysis" / "model_b_threshold_metrics.csv",
    "Model C": PROJECT_ROOT / "results" / "smote_experiment" / "model_c_threshold_metrics.csv",
}
OUTPUT_DIR = PROJECT_ROOT / "results" / "threshold_comparison"
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "f2", "TN", "FP", "FN", "TP"]


def load_result(model_name: str, path: Path) -> pd.DataFrame:
    """Model tablosunu ortak sütun adlarına dönüştürüp gerekli alanları doğrula."""
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} threshold CSV bulunamadı: {path}")

    frame = pd.read_csv(path)
    # A/B tablolarındaki küçük harfli metrikleri C tablosundaki başlıklı alanlarla eşleştir.
    rename = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1",
        "F2-score": "f2",
        "PR-AUC (Average Precision)": "pr_auc_average_precision",
    }
    frame = frame.rename(columns=rename)
    required = ["threshold"] + METRIC_COLUMNS
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{model_name} tablosunda beklenen sütun(lar) yok: {missing}")

    # Karşılaştırma için gerekli sütunları tut; PR-AUC eşikten bağımsız olduğu için eşiğe göre grafiğe sokma.
    frame = frame[required].copy()
    frame.insert(0, "model", model_name)
    return frame


def save_line_plot(data: pd.DataFrame, columns: list[str], labels: list[str], filename: str, title: str,
                   ylabel: str) -> None:
    """İstenen metrik(ler)i model başına threshold eğrisi olarak çiz."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model_name in INPUTS:
        model_data = data[data["model"] == model_name].sort_values("threshold")
        for column, label in zip(columns, labels):
            ax.plot(
                model_data["threshold"],
                model_data[column],
                marker="o",
                label=f"{model_name} — {label}" if len(columns) > 1 else model_name,
            )
    ax.set(title=title, xlabel="Threshold", ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2 if len(columns) > 1 else 1)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Üç modelin daha önce kaydedilmiş validation metrik CSV'lerini oku.
    model_tables = [load_result(name, path) for name, path in INPUTS.items()]
    comparison = pd.concat(model_tables, ignore_index=True)

    # Her modelin eşik kümesi aynı olmalı; aksi durumda karşılaştırmayı yanlış hizalama.
    threshold_sets = {
        name: set(table["threshold"].round(2))
        for name, table in zip(INPUTS, model_tables)
    }
    if len({frozenset(values) for values in threshold_sets.values()}) != 1:
        raise ValueError(f"Modellerin threshold listeleri aynı değil: {threshold_sets}")

    # Confusion sayıları validation kayıt sayısına eşit olmalı; bu da aynı validation setini doğrular.
    row_totals = comparison["TN"] + comparison["FP"] + comparison["FN"] + comparison["TP"]
    if row_totals.nunique() != 1:
        raise ValueError("Modellerin confusion matrix toplamları tutarlı değil.")
    validation_size = int(row_totals.iloc[0])
    print(f"Karşılaştırma için validation kayıt sayısı: {validation_size}")
    print(f"Ortak threshold değerleri: {sorted(next(iter(threshold_sets.values())))}")

    # Uzun biçimli tablo her model-threshold çiftini tek satırda, hata sayılarıyla saklar.
    long_path = OUTPUT_DIR / "threshold_comparison_long.csv"
    comparison.to_csv(long_path, index=False)

    # Geniş biçimli tablo aynı threshold satırında A/B/C değerlerini yan yana koyar.
    value_columns = ["precision", "recall", "f1", "f2", "FP", "FN", "TP"]
    wide = comparison.pivot(index="threshold", columns="model", values=value_columns)
    wide.columns = [f"{model.lower().replace(' ', '_')}_{metric}" for metric, model in wide.columns]
    wide = wide.reset_index().sort_values("threshold")
    wide_path = OUTPUT_DIR / "threshold_comparison_wide.csv"
    wide.to_csv(wide_path, index=False)

    # Her threshold'ta Recall liderini ve eşitlik varsa tüm liderleri göster.
    recall_leaders = []
    for threshold, rows in comparison.groupby("threshold", sort=True):
        best_recall = rows["recall"].max()
        leaders = rows[rows["recall"] == best_recall]
        recall_leaders.append({
            "threshold": threshold,
            "highest_recall": best_recall,
            "model(s)": ", ".join(leaders["model"].tolist()),
            "FP": int(leaders["FP"].iloc[0]),
            "FN": int(leaders["FN"].iloc[0]),
            "TP": int(leaders["TP"].iloc[0]),
        })
    leaders_df = pd.DataFrame(recall_leaders)
    leaders_path = OUTPUT_DIR / "recall_leader_by_threshold.csv"
    leaders_df.to_csv(leaders_path, index=False)

    # Her model için en yüksek F1/F2 eşiğini doğrula; eşit skor varsa tüm eşikleri kaydet.
    best_rows = []
    for model_name in INPUTS:
        model_data = comparison[comparison["model"] == model_name]
        for metric in ("f1", "f2"):
            best_score = model_data[metric].max()
            for _, row in model_data[model_data[metric] == best_score].iterrows():
                best_rows.append({
                    "model": model_name,
                    "metric": metric.upper(),
                    "best_threshold": row["threshold"],
                    "score": best_score,
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "FP": int(row["FP"]),
                    "FN": int(row["FN"]),
                    "TP": int(row["TP"]),
                })
    best_df = pd.DataFrame(best_rows)
    best_path = OUTPUT_DIR / "best_f1_f2_thresholds.csv"
    best_df.to_csv(best_path, index=False)

    # Kıyas grafikleri: eşik boyunca precision/recall, F1/F2 ve hata adetleri.
    save_line_plot(comparison, ["precision", "recall"], ["Precision", "Recall"],
                   "precision_recall_by_threshold.png", "Model A/B/C: Precision ve Recall", "Skor")
    save_line_plot(comparison, ["f1", "f2"], ["F1", "F2"],
                   "f1_f2_by_threshold.png", "Model A/B/C: F1 ve F2", "Skor")
    save_line_plot(comparison, ["FP"], ["Yanlış alarm (FP)"],
                   "false_alarms_by_threshold.png", "Eşiğe göre yanlış alarm sayısı", "Yanlış alarm sayısı")
    save_line_plot(comparison, ["FN"], ["Kaçırılan arıza (FN)"],
                   "missed_failures_by_threshold.png", "Eşiğe göre kaçırılan arıza sayısı", "Kaçırılan arıza sayısı")

    # Terminal raporunda her eşikte metrik ve operasyonel hata sayıları kolay okunur.
    print("\nHer threshold için karşılaştırma (Recall, Precision, F1/F2, FP/FN):")
    display_columns = ["model", "threshold", "precision", "recall", "f1", "f2", "FP", "FN", "TP"]
    print(comparison[display_columns].to_string(index=False, formatters={
        "threshold": "{:.2f}".format,
        "precision": "{:.4f}".format,
        "recall": "{:.4f}".format,
        "f1": "{:.4f}".format,
        "f2": "{:.4f}".format,
    }))
    print("\nEn iyi F1/F2 eşikleri:")
    print(best_df.to_string(index=False, formatters={
        "best_threshold": "{:.2f}".format,
        "score": "{:.4f}".format,
        "precision": "{:.4f}".format,
        "recall": "{:.4f}".format,
    }))
    print("\nRecall liderleri:")
    print(leaders_df.to_string(index=False, formatters={
        "threshold": "{:.2f}".format,
        "highest_recall": "{:.4f}".format,
    }))
    print(f"\nCSV sonuçları ve grafikler kaydedildi: {OUTPUT_DIR}")
    print("Test verisi kullanılmadı; yeni model eğitilmedi ve nihai threshold seçilmedi.")


if __name__ == "__main__":
    main()
