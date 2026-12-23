# Aşama 15 — Final ML modeli ve threshold karar analizi

## Test öncesi sabitlenen karar

**Model D (Tuned Random Forest), threshold=0.35.** Bu karar mevcut validation sonuçlarına dayanarak sabitlenmiştir. Son test değerlendirmesine kadar değiştirilmemelidir. Bu aşamada test verisi açılmadı, model eğitilmedi ve mevcut pipeline dosyaları değiştirilmedi.

İşletmeye ait yanlış alarm/kaçırılan arıza maliyetleri verilmediği için parasal varsayım yapmadım. Dengeli seçim ölçütü olarak F1'i kullandım: Model D@0.35, altı modelin denenen threshold grid'i içinde en yüksek F1'i (0.7600) sağlıyor. Ayrıca Model A'nın F1 eşiği olan 0.35'te aynı 11 FP ile 3 daha fazla arıza yakalıyor (38 TP/13 FN; A: 35 TP/16 FN).

## Altı model — threshold 0.50 validation özeti

| Model      | Accuracy | Precision | Recall | F1@0.50 | Average Precision | FP  | FN | TP | TN   | Best F1 threshold | Best F1 | Best F2 threshold | Best F2 |
| ---------- | -------- | --------- | ------ | ------- | ----------------- | --- | -- | -- | ---- | ----------------- | ------- | ----------------- | ------- |
| Model A    | 0.9793   | 0.7941    | 0.5294 | 0.6353  | 0.7387            | 7   | 24 | 27 | 1442 | 0.35              | 0.7216  | 0.2               | 0.7609  |
| Model B    | 0.9760   | 0.7778    | 0.4118 | 0.5385  | 0.6754            | 6   | 30 | 21 | 1443 | 0.25              | 0.6796  | 0.15              | 0.7143  |
| Model C    | 0.9567   | 0.4146    | 0.6667 | 0.5113  | 0.5431            | 48  | 17 | 34 | 1401 | 0.6               | 0.5263  | 0.25              | 0.6285  |
| Model D    | 0.9813   | 0.7949    | 0.6078 | 0.6889  | 0.7580            | 8   | 20 | 31 | 1441 | 0.35              | 0.7600  | 0.3               | 0.7663  |
| Model LR-A | 0.9680   | 0.6364    | 0.1373 | 0.2258  | 0.3844            | 4   | 44 | 7  | 1445 | 0.25              | 0.4375  | 0.2               | 0.4423  |
| Model LR-B | 0.8347   | 0.1365    | 0.7255 | 0.2298  | 0.3829            | 234 | 14 | 37 | 1215 | 0.6               | 0.2570  | 0.6               | 0.3980  |

Model D@0.50, Model A'ya göre biraz daha yüksek F1, Recall ve Average Precision sağlıyor; yanlış alarm sayısı 8'e karşı 7, kaçırılan arıza 20'ye karşı 24. Model C ve LR-B daha yüksek Recall sunuyor fakat daha fazla FP üretiyor. LR-A'nın FP'si az, ancak arızaların çoğunu kaçırıyor. Tek bir metrik nihai seçimi tek başına belirlemiyor.

## Model D ve Model A eşik adayları

| Aday                | Eşik   | Precision | Recall | F1     | F2     | TP | FP | TN   | FN | Toplam sembolik maliyet | D@0.35’e göre sembolik fark |
| ------------------- | ------ | --------- | ------ | ------ | ------ | -- | -- | ---- | -- | ----------------------- | --------------------------- |
| Model D — en iyi F2 | 0.3000 | 0.7018    | 0.7843 | 0.7407 | 0.7663 | 40 | 17 | 1432 | 11 | 17*C_FP + 11*C_FN       | + 6×C_FP − 2×C_FN           |
| Model D — en iyi F1 | 0.3500 | 0.7755    | 0.7451 | 0.7600 | 0.7510 | 38 | 11 | 1438 | 13 | 11*C_FP + 13*C_FN       | 0                           |
| Model A — en iyi F1 | 0.3500 | 0.7609    | 0.6863 | 0.7216 | 0.7000 | 35 | 11 | 1438 | 16 | 11*C_FP + 16*C_FN       | + 3×C_FN                    |
| Model A — en iyi F2 | 0.2000 | 0.5833    | 0.8235 | 0.6829 | 0.7609 | 42 | 30 | 1419 | 9  | 30*C_FP + 9*C_FN        | + 19×C_FP − 4×C_FN          |

### Model D@0.30 ile @0.35

- **0.30:** Precision 0.7018, Recall 0.7843, F1 0.7407, F2 0.7663; 40 TP, 17 FP, 1.432 TN, 11 FN.
- **0.35:** Precision 0.7755, Recall 0.7451, F1 0.7600, F2 0.7510; 38 TP, 11 FP, 1.438 TN, 13 FN.
- 0.35'e geçiş **6 yanlış alarmı azaltıyor**, **2 kaçırılan arızayı artırıyor**. F1 0.0193 yükselirken F2 0.0153 düşüyor. D@0.30 Model D'nin en iyi F2 eşiği; D@0.35 en iyi F1 eşiği.

### Model A'nın en iyi F1/F2 noktaları

- **En iyi F1 @0.35:** F1 0.7216; Precision 0.7609, Recall 0.6863; 11 FP, 16 FN, 35 TP.
- **En iyi F2 @0.20:** F2 0.7609; Precision 0.5833, Recall 0.8235; 30 FP, 9 FN, 42 TP.
- A@0.20, D@0.35'e göre 4 daha fazla TP ve 4 daha az FN sağlar; bunun karşılığında 19 ek FP üretir. Bu değişimin işletme açısından tercih edilip edilmeyeceği gerçek maliyet oranına bağlıdır.

## İşletme maliyeti tablosu

Gerçek maliyetler bilinmediğinden maliyeti sembolik tutuyorum:

`Toplam hata maliyeti = FP × C_FP + FN × C_FN`

`C_FP` yanlış alarm başına maliyet; `C_FN` kaçırılan arıza başına maliyettir. Seçilen D@0.35'e göre:

- D@0.30 farkı `+6×C_FP − 2×C_FN`. C_FN/C_FP oranı 3'ten yüksekse D@0.30 sembolik hata maliyetini düşürür; 3'ten düşükse D@0.35 düşürür.
- A@0.35 farkı `+3×C_FN` (FP aynı, 3 ilave FN).
- A@0.20 farkı `+19×C_FP − 4×C_FN`. A@0.20, C_FN/C_FP oranı 4,75'ten yüksekse sembolik maliyet açısından daha düşük olabilir.

Bu oranlar eşik adayları arasındaki sayım farklarından türetilen break-even koşullarıdır; işletme maliyeti ölçümü değildir.

## Calibration ve feature importance

Calibration uygulanmadı. Brier ve log loss, mevcut modellerin **validation** olasılıklarında ölçüldü:

| Model   | Brier    | Log loss | Validation prevalansı | Ortalama tahmin olasılığı |
| ------- | -------- | -------- | --------------------- | ------------------------- |
| Model A | 0.015756 | 0.076009 | 0.034000              | 0.032063                  |
| Model D | 0.014424 | 0.071739 | 0.034000              | 0.034035                  |

Model D'nin iki skoru da daha düşük; ortalama tahmini arıza olasılığı (%3,4035) validation prevalansına (%3,4) Model A'dan (%3,2063) daha yakın. Bu sadece mevcut validation split'i için kalibrasyon göstergesidir, üretim garantisi değildir. Permutation importance'ta D için öne çıkan özellikler Torque (AP düşüşü 0,4374), Rotational speed (0,4139), Air temperature (0,3834); A için Rotational speed (0,4102) ve Torque (0,4046). Bunlar ilişki katkısıdır, nedensellik değildir.

## Nihai seçim kaydı

**Sabit seçim: Model D + threshold 0.35.** Gerekçe: maliyet bilgisi yokken en yüksek dengeli F1, Model A@0.35'e göre aynı FP ile daha fazla TP ve Model D'nin daha iyi Average Precision/validation kalibrasyon ölçümleri. D@0.30, missed-failure maliyetinin öncelendiği senaryoda güçlü alternatif olsa da bu kararda F1 dengesi tercih edilmiştir. Son test değerlendirmesi seçimi yeniden ayarlamak için kullanılmayacaktır.
