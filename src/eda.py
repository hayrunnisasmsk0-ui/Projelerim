"""AI4I 2020 veri seti için salt okunur keşifsel veri analizi (EDA)."""

from pathlib import Path

import matplotlib

# Betik ekranı olmayan ortamlarda da PNG üretebilsin.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Betiğin konumundan proje kökünü bul; veri ve sonuç yolları sabit kalsın.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "eda"

# Sadece istenen beş sensör ölçümünü EDA girdisi olarak belirle.
SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FAILURE_LABELS = {0: "0 - Arıza yok", 1: "1 - Arıza"}


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Grafiği proje sonuç klasörüne kaydedip bellekten kapat."""
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi: {OUTPUT_DIR / filename}")


def main() -> None:
    # Girdi ve çıktı yollarını doğrula; CSV yalnızca okunur.
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {CSV_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV dosyası Pandas DataFrame olarak açılır; kaynakta değişiklik yapılmaz.
    df = pd.read_csv(CSV_PATH)
    required_columns = SENSOR_COLUMNS + ["Machine failure", "Type"]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV içinde beklenen sütun(lar) yok: {missing_columns}")

    # Grafiklerin biçimini ortaklaştır; hedef etiketi 0 ve 1 olarak açıkça ayırt et.
    sns.set_theme(style="whitegrid", context="notebook")
    plot_df = df.copy()
    plot_df["Failure status"] = plot_df["Machine failure"].map(FAILURE_LABELS)
    target_order = [FAILURE_LABELS[0], FAILURE_LABELS[1]]

    print(f"Veri boyutu: {df.shape[0]:,} satır × {df.shape[1]} sütun")
    print(f"Analizdeki sensörler: {', '.join(SENSOR_COLUMNS)}")
    print("Kimlik ve arıza modu sütunları sensör girdisi olarak kullanılmıyor.")
    print("\nSensör değişkenlerinin özet istatistikleri:")
    print(df[SENSOR_COLUMNS].describe().round(3).to_string())

    # 1. Hedef sınıflarının sayısını sayım grafiğiyle göster.
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=plot_df, x="Failure status", order=target_order,
                  hue="Failure status", palette={target_order[0]: "#4C78A8", target_order[1]: "#E45756"},
                  legend=False, ax=ax)
    ax.set(title="Machine failure sınıf dağılımı", xlabel="Machine failure", ylabel="Kayıt sayısı")
    for bar in ax.patches:
        ax.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 4), textcoords="offset points")
    save_figure(fig, "01_machine_failure_count.png")
    target_counts = df["Machine failure"].value_counts().reindex([0, 1], fill_value=0)
    print("\n[01] Arıza sınıfı sayıları:")
    print(target_counts.rename(index=FAILURE_LABELS).to_string())
    print("Yorum: Sütunlar arızasız ve arızalı kayıt sayılarını karşılaştırır. Büyük fark, sınıf dengesizliğine işaret eder.")

    # 2. L, M ve H ürün tipi kayıt sayılarını göster.
    fig, ax = plt.subplots(figsize=(7, 5))
    type_order = ["L", "M", "H"]
    sns.countplot(data=df, x="Type", order=type_order, hue="Type",
                  palette={"L": "#72B7B2", "M": "#F2CF5B", "H": "#B279A2"},
                  legend=False, ax=ax)
    ax.set(title="Ürün tipi dağılımı", xlabel="Type", ylabel="Kayıt sayısı")
    for bar in ax.patches:
        ax.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 4), textcoords="offset points")
    save_figure(fig, "02_type_distribution.png")
    print("\n[02] Type sayıları:")
    print(df["Type"].value_counts().reindex(type_order, fill_value=0).to_string())
    print("Yorum: L, M ve H ürün varyantlarının veri içindeki temsil sayılarını gösterir.")

    # 3. Her sensörün dağılımını histogramla göster; eğri yoğunluk biçimini özetler.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for column, ax in zip(SENSOR_COLUMNS, axes.flat):
        sns.histplot(data=df, x=column, bins=30, kde=True, color="#4C78A8", ax=ax)
        ax.set(title=column, xlabel=column, ylabel="Kayıt sayısı")
    axes.flat[-1].set_visible(False)
    fig.suptitle("Sensör değişkenlerinin histogramları", y=1.02, fontsize=15)
    save_figure(fig, "03_sensor_histograms.png")
    print("\n[03] Histogramlar: Her sensörün değer aralığını, yoğunlaştığı bölgeleri ve olası çarpıklığı gösterir.")

    # 4. Boxplot'ları ayrı panellerde göster; farklı ölçü birimleri ortak ekseni bozmasın.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for column, ax in zip(SENSOR_COLUMNS, axes.flat):
        sns.boxplot(data=df, y=column, color="#72B7B2", ax=ax, showfliers=True)
        ax.set(title=column, ylabel=column)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Sensör değişkenleri için aykırı değer görünümü", y=1.02, fontsize=15)
    save_figure(fig, "04_sensor_boxplots.png")

    # IQR sınırlarıyla aykırı kabul edilen noktaları yalnızca say; kayıtları değiştirme.
    print("\n[04] IQR sınırları dışındaki aykırı değer sayıları (Q1 - 1.5×IQR ile Q3 + 1.5×IQR dışı):")
    for column in SENSOR_COLUMNS:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_count = int(((df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)).sum())
        print(f"{column}: {outlier_count:,}")
    print("Yorum: Kutu dışındaki noktalar IQR kuralına göre uç gözlemlerdir; bunlar otomatik olarak hata veya silinmesi gereken veri anlamına gelmez.")

    # 5. Beş sensör arasındaki Pearson korelasyonlarını ısı haritasında göster.
    correlation = df[SENSOR_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax)
    ax.set(title="Sensör değişkenleri korelasyon matrisi (Pearson)")
    save_figure(fig, "05_sensor_correlation_heatmap.png")
    print("\n[05] Korelasyon matrisi (Pearson):")
    print(correlation.round(3).to_string())
    print("Yorum: Değerler doğrusal ilişkinin yönünü ve gücünü özetler; korelasyon nedensellik göstermez.")

    # 6. Sensör değerlerini Machine failure 0/1 grupları için yan yana karşılaştır.
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    failure_palette = {target_order[0]: "#4C78A8", target_order[1]: "#E45756"}
    for column, ax in zip(SENSOR_COLUMNS, axes.flat):
        sns.boxplot(data=plot_df, x="Failure status", y=column, order=target_order,
                    hue="Failure status", hue_order=target_order,
                    palette=failure_palette, legend=False, showfliers=False, ax=ax)
        ax.set(title=column, xlabel="Machine failure", ylabel=column)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Sensör dağılımları: arızasız (0) ve arızalı (1)", y=1.02, fontsize=15)
    save_figure(fig, "06_sensors_by_failure.png")
    print("\n[06] Arıza durumuna göre sensör medyanları:")
    print(df.groupby("Machine failure")[SENSOR_COLUMNS].median().round(3).rename(index=FAILURE_LABELS).to_string())
    print("Yorum: Kutular iki hedef sınıfındaki sensör medyanı ve yayılımını karşılaştırır; farklılıklar ayırt edici olabilecek sinyalleri gösterir.")

    # 7. Her ürün tipi içindeki arıza oranını hesaplayıp yüzde grafiğiyle karşılaştır.
    failure_rates = df.groupby("Type", observed=False)["Machine failure"].mean().reindex(type_order) * 100
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(failure_rates.index, failure_rates.values,
                  color=["#72B7B2", "#F2CF5B", "#B279A2"])
    ax.set(title="Ürün tipine göre makine arıza oranı", xlabel="Type", ylabel="Arıza oranı (%)")
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    save_figure(fig, "07_failure_rate_by_type.png")
    print("\n[07] Type başına arıza sayısı, kayıt sayısı ve oranı:")
    type_summary = df.groupby("Type", observed=False)["Machine failure"].agg(
        failures="sum", records="count", failure_rate="mean"
    ).reindex(type_order)
    type_summary["failure_rate"] *= 100
    type_summary["failure_rate"] = type_summary["failure_rate"].round(3)
    print(type_summary.rename(columns={"failures": "arıza", "records": "kayıt", "failure_rate": "arıza_oranı_%"}).to_string())
    print("Yorum: Her tip içindeki arızalı kayıt yüzdesini verir; sınıflar arası farklar ürün tipinin değerlendirmede dikkate alınmasını destekler.")

    print(f"\nEDA tamamlandı. PNG sayısı: 7 | Klasör: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
