"""AI4I 2020 CSV dosyası için temel, salt okunur inceleme."""

from pathlib import Path

import pandas as pd


# Proje kökünü bu dosyanın konumundan bul; böylece betik farklı klasörlerden de çalışır.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


def print_section(title: str) -> None:
    """Terminal çıktısında bölümleri kolay ayırt etmek için başlık yazdırır."""
    print(f"\n{'=' * 18} {title} {'=' * 18}")


def main() -> None:
    # Dosya yoksa Pandas hata vermeden önce, konumu belirten anlaşılır bir hata üret.
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {CSV_PATH}")

    # read_csv CSV içeriğini DataFrame'e okur; kaynak dosyayı değiştirmez.
    df = pd.read_csv(CSV_PATH)

    print(f"İncelenen dosya: {CSV_PATH}")
    print(f"Dosya boyutu: {CSV_PATH.stat().st_size:,} bayt")

    # head/tail, DataFrame'in başındaki ve sonundaki ilk/son 5 kaydı gösterir.
    print_section("İlk 5 satır — df.head()")
    print(df.head().to_string(index=False))

    print_section("Son 5 satır — df.tail()")
    print(df.tail().to_string(index=False))

    # shape (satır, sütun) ikilisini verir; columns sütun adlarını taşır.
    print_section("Boyut — df.shape")
    print(f"Satır: {df.shape[0]:,} | Sütun: {df.shape[1]}")

    print_section("Sütun adları — df.columns")
    print(list(df.columns))

    # info, sütun bazında dolu değer sayısı ve veri tiplerini özetler.
    print_section("Genel bilgi — df.info()")
    df.info()

    # describe sayısal sütunlarda adet, ortalama, standart sapma ve yüzdelikleri özetler.
    print_section("Sayısal özet — df.describe()")
    print(df.describe().to_string())

    # isnull eksik hücreleri True olarak işaretler; sum sütun başına sayar.
    print_section("Eksik değer sayıları — df.isnull().sum()")
    print(df.isnull().sum().to_string())

    # dtypes her sütunun Pandas tarafından algılanan veri tipini verir.
    print_section("Veri tipleri — df.dtypes")
    print(df.dtypes.to_string())

    # value_counts kategorilerin adetlerini sayar. Sıfır ve bir sınıflarını
    # açıkça sırayla göstermek için reindex kullanılır; eksik sınıf varsa 0 görünür.
    print_section("Machine failure dağılımı")
    failure_counts = df["Machine failure"].value_counts().reindex([0, 1], fill_value=0)
    print(failure_counts.rename(index={0: "0 (arıza yok)", 1: "1 (arıza)"}).to_string())

    # Type sayımlarını istenen L, M, H sırasıyla göster; varsa eksik sınıf 0 olur.
    print_section("Type dağılımı (L, M, H)")
    type_counts = df["Type"].value_counts().reindex(["L", "M", "H"], fill_value=0)
    print(type_counts.to_string())


if __name__ == "__main__":
    main()
