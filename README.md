# Makine Arızası Tahmini ve Bakım Sınıflandırması

AI4I 2020 sentetik kestirimci bakım veri setiyle makine arızası tahmini ve bakım karar desteği üzerine öğrenme projesi.

## Proje yapısı

- `data/raw`: indirilen ham veriler (Git'e eklenmez)
- `data/interim`: ara veri dosyaları
- `data/processed`: işlenmiş veri çıktıları
- `notebooks`: keşif ve deney not defterleri
- `src`: yeniden kullanılabilir Python kodu
- `reports/figures`, `reports/tables`: rapor görselleri ve tabloları
- `tests`: ileride eklenecek doğrulamalar

## Ortamı başlatma

Python 3.9 veya üzeri gerekir. Sanal ortam oluşturup etkinleştirin:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ortam değişkenleri için `.env.example` dosyasını `.env` olarak kopyalayın. Gerçek API anahtarlarını `.env` içinde tutun; bu dosya Git'e eklenmez.

## Aşamalar

Bu başlangıç aşamasında yalnızca klasör yapısı ve Python geliştirme ortamı hazırlanmıştır. Veri indirme/analizi, model eğitimi ve LLM entegrasyonu sonraki aşamalardır.
