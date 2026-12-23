"""Veri doğrulama ve X/y hazırlığı; temizleme veya dönüşüm uygulamaz."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


# Proje kökünü bu betiğe göre bul; ham CSV yolunu tek noktada tanımla.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"

# Modelde izin verilen girdileri ve hedefi açıkça listele.
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
NUMERIC_FEATURES = FEATURE_COLUMNS[1:]
EXCLUDED_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
VALID_TYPES = {"L", "M", "H"}
VALID_TARGETS = {0, 1}


def main() -> None:
    # Girdi dosyasını doğrula, sonra Pandas ile yalnızca belleğe oku.
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Ham CSV dosyası bulunamadı: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    # Beklenen sütunların varlığını kontrol et; eksik ad varsa erken ve anlaşılır hata ver.
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN] + EXCLUDED_COLUMNS
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV içinde beklenen sütun(lar) yok: {missing_columns}")

    print(f"Kaynak dosya: {CSV_PATH}")
    print(f"Veri boyutu: {df.shape[0]:,} satır × {df.shape[1]} sütun")

    # DataFrame.info veri tiplerini ve dolu hücre sayılarını özetler.
    print("\n[1] Veri tipleri ve dolu değerler — df.info()")
    df.info()

    # isnull().sum her sütundaki boş hücreleri sayar; hiçbir satır silinmez.
    missing_counts = df.isnull().sum()
    print("\n[2] Eksik değer sayıları:")
    print(missing_counts.to_string())

    # duplicated().sum yinelenen tam satır sayısını bulur; kopyalar korunur.
    duplicate_count = int(df.duplicated().sum())
    print(f"\n[3] Yinelenen tam satır sayısı: {duplicate_count:,}")

    # Sayısal sütunlarda ±sonsuz değerleri ve sayısal olmayan beklenmedik girdileri kontrol et.
    # Dönüşüm yapmamak için numeric olmayan sütunları dönüştürmeden yalnızca raporla.
    numeric_columns = [column for column in df.columns if is_numeric_dtype(df[column])]
    infinite_counts = {}
    for column in numeric_columns:
        values = df[column].to_numpy(dtype=float, na_value=np.nan)
        infinite_counts[column] = int(np.isinf(values).sum())
    print("\n[4] Sayısal sütunlardaki sonsuz değer sayıları:")
    nonzero_infinite = {column: count for column, count in infinite_counts.items() if count}
    print(nonzero_infinite if nonzero_infinite else "Yok")

    # Model sensör sütunlarının numeric tipte olup olmadığını doğrula.
    non_numeric_sensors = [column for column in NUMERIC_FEATURES if not is_numeric_dtype(df[column])]
    print("Sayısal olması beklenen sensörlerde tip uyumsuzluğu:", non_numeric_sensors or "Yok")

    # Fiziksel olarak negatif sensör ölçümlerini ve çalışmayan (0 veya altı) devri raporla.
    # Bu kurallar yalnızca anomali kontrolüdür; gözlemler üzerinde düzeltme yapılmaz.
    invalid_physical_counts = {}
    for column in NUMERIC_FEATURES:
        if is_numeric_dtype(df[column]):
            invalid_physical_counts[column] = int((df[column] < 0).sum())
    if is_numeric_dtype(df["Rotational speed [rpm]"]):
        invalid_physical_counts["Rotational speed [rpm] <= 0"] = int(
            (df["Rotational speed [rpm]"] <= 0).sum()
        )
    invalid_physical_counts = {key: value for key, value in invalid_physical_counts.items() if value}
    print("Negatif sensör ölçümü / sıfır veya negatif devir:", invalid_physical_counts or "Yok")
    if non_numeric_sensors:
        for column in non_numeric_sensors:
            # Bu kontrol sadece sayı olmayan örnekleri gösterir; sütunu değiştirmez.
            parsed = pd.to_numeric(df[column], errors="coerce")
            invalid_values = df.loc[parsed.isna() & df[column].notna(), column].unique()[:10]
            print(f"  {column} — sayısal olmayan örnekler: {invalid_values}")

    # Kategorik Type ve ikili hedefte beklenen değer kümesi dışındakileri raporla.
    unexpected_types = sorted(set(df["Type"].dropna().unique()) - VALID_TYPES)
    unexpected_targets = sorted(set(df[TARGET_COLUMN].dropna().unique()) - VALID_TARGETS)
    print("Type sütununda beklenmeyen kategoriler:", unexpected_types or "Yok")
    print("Machine failure sütununda 0/1 dışı değerler:", unexpected_targets or "Yok")

    # Sayısal sensörlerde IQR dışındaki gözlemleri raporla; aykırıları silme/değiştirme.
    print("\n[5] IQR kuralına göre sensör aykırı değer sayıları (yalnızca rapor):")
    for column in NUMERIC_FEATURES:
        if not is_numeric_dtype(df[column]):
            print(f"{column}: Hesaplanamadı (sütun sayısal tipte değil)")
            continue
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_mask = (df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)
        print(f"{column}: {int(outlier_mask.sum()):,}")
    print("Not: IQR dışındaki değerler otomatik olarak hatalı değildir; bu aşamada hiçbir kayıt değiştirilmedi.")

    # X sadece izin verilen özellikleri, y sadece Machine failure hedefini taşır.
    # Kategorik Type olduğu gibi bırakılır; encoding, split sonrası pipeline aşamasına aittir.
    X = df.loc[:, FEATURE_COLUMNS].copy()
    y = df.loc[:, TARGET_COLUMN].copy()

    print("\n[6] Model özellikleri X")
    print(f"X boyutu: {X.shape}")
    print("X sütunları:", list(X.columns))
    print("\nHedef y")
    print(f"y boyutu: {y.shape}")
    print("y adı:", y.name)

    # object/string kategorik tipin beklendiğini, sensörlerin sayısal olduğunu kontrol et.
    type_is_categorical = not is_numeric_dtype(X["Type"])
    sensor_types = X[NUMERIC_FEATURES].dtypes
    sensors_are_numeric = all(is_numeric_dtype(X[column]) for column in NUMERIC_FEATURES)
    print("\n[7] Özellik tipi doğrulaması")
    print(f"Type kategorik (object/string): {type_is_categorical} — {X['Type'].dtype}")
    print("Sensör veri tipleri:")
    print(sensor_types.to_string())
    print(f"Tüm sensör sütunları sayısal: {sensors_are_numeric}")

    # X içindeki sütunları hem izin verilen listeyle hem de sızıntı sütunlarıyla karşılaştır.
    leakage_columns_in_X = sorted(set(X.columns) & (set(EXCLUDED_COLUMNS) | {TARGET_COLUMN}))
    unexpected_columns_in_X = sorted(set(X.columns) - set(FEATURE_COLUMNS))
    print("\n[8] Hedef sızıntısı kontrolü")
    print("X içinde hedef veya çıkarılacak sütunlar:", leakage_columns_in_X or "Yok")
    print("X içinde izin verilmeyen ek sütunlar:", unexpected_columns_in_X or "Yok")

    # value_counts, Machine failure sınıflarını 0 ve 1 sırasıyla sayar.
    class_counts = y.value_counts().reindex([0, 1], fill_value=0)
    print("\n[9] Machine failure sınıf dağılımı:")
    print(class_counts.to_string())

    print("\nÖzet: Ham CSV değiştirilmedi; encoding, resampling, split ve model eğitimi yapılmadı.")


if __name__ == "__main__":
    main()
