"""AI4I verisini stratified biçimde train, validation ve test kümelerine ayırır."""

from pathlib import Path

import matplotlib

# Grafik, GUI gerektirmeden dosyaya kaydedilsin.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


# Proje yolları bu betiğin konumuna göre belirlenir.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PLOT_DIR = PROJECT_ROOT / "results" / "eda"

# Önceki aşamada kararlaştırılan 6 özellik ve hedef aynı şekilde kullanılır.
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
ID_COLUMN = "UDI"  # Yalnızca kümeler arasında çakışma denetimi için.
RANDOM_STATE = 42


def report_split(name: str, X_part: pd.DataFrame, y_part: pd.Series) -> None:
    """Kümenin boyutlarını ve hedef sınıflarının sayı/yüzdelerini yazdır."""
    counts = y_part.value_counts().reindex([0, 1], fill_value=0)
    total = len(y_part)
    failed_percent = (counts.loc[1] / total * 100) if total else 0.0
    print(f"\n{name}")
    print(f"  X boyutu: {X_part.shape} | y boyutu: {y_part.shape}")
    print(f"  Arızasız (0): {counts.loc[0]:,}")
    print(f"  Arızalı (1): {counts.loc[1]:,}")
    print(f"  Arızalı kayıt yüzdesi: {failed_percent:.3f}%")


def save_split_csv(name: str, X_part: pd.DataFrame, y_part: pd.Series) -> Path:
    """Özellikleri ve hedefi kaydet; takip amacıyla kullanılan UDI'yi dışarıda tut."""
    output_path = PROCESSED_DIR / f"{name}.csv"
    output = pd.concat(
        [X_part.reset_index(drop=True), y_part.reset_index(drop=True).rename(TARGET_COLUMN)],
        axis=1,
    )
    output.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    # Ham veri varlığını kontrol edip Pandas ile belleğe oku; ham dosyaya yazma yapılmaz.
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    # Gerekli sütunlar eksikse bölmeye başlamadan anlaşılır hata üret.
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, ID_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV içinde beklenen sütun(lar) yok: {missing_columns}")

    # X ve y önceki aşamadaki tanımla aynıdır. UDI ayrı izleme dizisidir.
    X = df.loc[:, FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    record_ids = df[ID_COLUMN].to_numpy()

    print(f"Girdi: {CSV_PATH}")
    print(f"Toplam X: {X.shape} | Toplam y: {y.shape}")
    print(f"X sütunları: {list(X.columns)}")
    print("UDI model girdilerine eklenmedi; yalnızca bölünme kontrolünde kullanılacak.")

    # Birinci bölme: verinin %70'i train, %30'u geçici küme olur.
    # stratify=y sınıf oranını iki tarafa da mümkün olduğunca korur.
    X_train, X_temp, y_train, y_temp, ids_train, ids_temp = train_test_split(
        X,
        y,
        record_ids,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # İkinci bölme: geçici %30 küme eşit bölünerek validation ve test olur.
    # Burada da stratify=y_temp geçici kümedeki arıza oranını korur.
    X_validation, X_test, y_validation, y_test, ids_validation, ids_test = train_test_split(
        X_temp,
        y_temp,
        ids_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Her kümenin büyüklük ve Machine failure dağılımını görünür kıl.
    print(f"\nBölme ayarları: ilk test_size=0.30, ikinci test_size=0.50, random_state={RANDOM_STATE}")
    report_split("TRAIN", X_train, y_train)
    report_split("VALIDATION", X_validation, y_validation)
    report_split("TEST", X_test, y_test)

    # UDI kümelerinin ikili kesişimlerini ve toplam kayıt sayısını kontrol et.
    id_sets = {
        "train": set(ids_train.tolist()),
        "validation": set(ids_validation.tolist()),
        "test": set(ids_test.tolist()),
    }
    train_validation_overlap = id_sets["train"] & id_sets["validation"]
    train_test_overlap = id_sets["train"] & id_sets["test"]
    validation_test_overlap = id_sets["validation"] & id_sets["test"]
    all_ids_unique = len(id_sets["train"] | id_sets["validation"] | id_sets["test"]) == len(df)
    no_overlap = not (train_validation_overlap or train_test_overlap or validation_test_overlap)
    print("\nUDI ile kayıt çakışması kontrolü:")
    print(f"  Train ∩ Validation: {len(train_validation_overlap)}")
    print(f"  Train ∩ Test: {len(train_test_overlap)}")
    print(f"  Validation ∩ Test: {len(validation_test_overlap)}")
    print(f"  Tüm UDI'ler tekil ve kapsandı: {all_ids_unique}")
    if not no_overlap or not all_ids_unique:
        raise RuntimeError("Veri kümelerinde çakışma veya eksik/tekrarlı UDI tespit edildi.")

    # Karşılaştırma grafiği hem sınıf sayılarını hem sınıf yüzdelerini sunar.
    split_data = {
        "Train": y_train,
        "Validation": y_validation,
        "Test": y_test,
    }
    labels = ["0 - Arızasız", "1 - Arızalı"]
    class_values = [0, 1]
    counts = pd.DataFrame(
        {name: values.value_counts().reindex(class_values, fill_value=0) for name, values in split_data.items()},
        index=labels,
    )
    percentages = counts.div(counts.sum(axis=0), axis=1) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    counts.T.plot(kind="bar", ax=axes[0], color=["#4C78A8", "#E45756"])
    axes[0].set_title("Kümelerde sınıf kayıt sayıları")
    axes[0].set_xlabel("Veri kümesi")
    axes[0].set_ylabel("Kayıt sayısı")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Machine failure")

    percentages.T.plot(kind="bar", ax=axes[1], color=["#4C78A8", "#E45756"])
    axes[1].set_title("Kümelerde sınıf yüzdeleri")
    axes[1].set_xlabel("Veri kümesi")
    axes[1].set_ylabel("Kayıt yüzdesi (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Machine failure")
    fig.suptitle("Stratified train / validation / test sınıf dağılımları")
    fig.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = PLOT_DIR / "08_split_class_distribution.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSınıf dağılımı grafiği kaydedildi: {plot_path}")

    # Her CSV'de yalnızca 6 model özelliği ve hedef bulunur; UDI eklenmez.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = [
        save_split_csv("train", X_train, y_train),
        save_split_csv("validation", X_validation, y_validation),
        save_split_csv("test", X_test, y_test),
    ]
    print("Bölünmüş CSV dosyaları:")
    for path in saved_paths:
        print(f"  {path} ({path.stat().st_size:,} bayt)")

    print("\nBölme tamamlandı. Encoding, scaling, SMOTE, class_weight veya model eğitimi uygulanmadı.")


if __name__ == "__main__":
    main()
