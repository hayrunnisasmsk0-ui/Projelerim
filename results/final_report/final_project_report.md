# Makine Arızası Tahmini ve Bakım Sınıflandırması

## Final proje raporu

## 1. Projenin amacı ve problem tanımı

Bu projenin amacı, endüstriyel makinelerde arızayı sensör ölçümlerinden öngörmek ve üç yaklaşımı incelemektir: **ML Only**, **LLM Only** ve **Hybrid ML + LLM**. ML tarafında arıza sınıfı tahmin edilir; LLM tarafında sensör bağlamına dayalı metinsel açıklama ve bakım önerisi üretilir.

Arıza sınıfı azınlıkta olduğu için yalnızca Accuracy yeterli değildir. Precision ve Recall dengesi, F1/F2, Average Precision (PR-AUC), yanlış alarm (FP) ve kaçırılan arıza (FN) birlikte değerlendirilmiştir. Gerçek işletme hata maliyetleri verilmediğinden parasal maliyet varsayılmamıştır.

## 2. Kullanılan AI4I 2020 veri seti

Veri kaynağı UCI Machine Learning Repository’deki [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) veri setidir. Projedeki ham kopya `data/raw/ai4i2020.csv` konumundadır. Veri seti makine çalışma koşullarını ve arıza durumunu içeren sentetik bir kestirimci bakım veri setidir.

Model girdileri altı özelliktir:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Hedef `Machine failure` sütunudur. `UDI`, `Product ID` ve TWF, HDF, PWF, OSF, RNF arıza modu sütunları model girdilerinden çıkarılmıştır; bu sütunlar kimlik bilgisi veya hedefle doğrudan ilişkili arıza göstergeleri olduğundan tahmin girdisi olarak kullanılmamıştır.

Veri, sınıf oranını koruyan iki aşamalı stratified split ile ayrılmıştır: **Train 7.000**, **Validation 1.500**, **Test 1.500** kayıt. Train’de 237, validation’da 51, testte 51 arıza vardır. Dolayısıyla her bölmede arıza oranı yaklaşık %3,4’tür.

## 3. Veri ön işleme ve keşifsel veri analizi

Ham CSV korunmuş; modelleme için ayrı işlenmiş train, validation ve test CSV’leri `data/processed/` altında tutulmuştur. Eksik değer, duplicate ve geçersiz sayısal değer kontrolleri preprocessing aşamasında raporlanmıştır. Kategorik `Type` sütunu, veri bölme sonrasında pipeline içindeki OneHotEncoder ile kodlanmış; sayısal sensör sütunları sayısal biçimde kullanılmıştır. Encoder yalnızca eğitim verisinde fit edilmiştir.

EDA çalışmaları `src/eda.py` ile gerçekleştirilmiş, grafikler `results/eda/` altında saklanmıştır. İncelemeler şunları kapsar:

- Machine failure ve Type dağılımları
- Beş sayısal sensör için histogram ve boxplot’lar
- Sensör korelasyon heatmap’i
- Sensör dağılımlarının arıza sınıfına göre karşılaştırması
- Type başına arıza oranı
- Train, validation ve test sınıf dağılımları

Bu grafikler sınıf dengesizliğini, sensörlerin dağılımını ve değişkenler arası ilişkileri görsel olarak inceler. Korelasyon veya feature importance tek başına nedensellik göstermez.

## 4. Makine öğrenmesi modelleri ve Model D’nin seçilmesi

Validation karşılaştırmasında altı pipeline değerlendirilmiştir:

| Model | Yaklaşım | Validation’da öne çıkan özellik |
|---|---|---|
| Model A | Standart Random Forest | RF temel karşılaştırması |
| Model B | `class_weight="balanced"` Random Forest | Sınıf ağırlığıyla dengesizliği ele alır |
| Model C | SMOTENC + Random Forest | SMOTENC yalnızca train pipeline’ında uygulanmıştır; Type kategorik kabul edilmiştir |
| Model D | Hiperparametre ayarlı Random Forest | Model seçimi için ana aday; CV refit ölçütü Average Precision |
| LR-A | Standart Logistic Regression | Doğrusal temel karşılaştırma |
| LR-B | `class_weight="balanced"` Logistic Regression | Recall’ı artırmayı hedefleyen ağırlıklı karşılaştırma |

Model D için RandomizedSearchCV, 30 parametre örneği ve 3 katlı StratifiedKFold kullanmıştır. En iyi ayarlar: `n_estimators=200`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features="log2"`, `max_depth=None`. En iyi CV Average Precision **0.7598**, CV F1 **0.6580** olmuştur.

Validation eşik taramasında Model D’nin en yüksek F1’i 0.35’te **0.7600**, en yüksek F2’si 0.30’da **0.7663** olmuştur. Seçim aşamasında dengeli F1 ve Model A@0.35’e göre aynı FP ile daha çok arıza yakalama gerekçeleriyle **Model D ve 0.35 eşiği sabitlenmiştir**. Test sonuçları seçim kararını ayarlamak için kullanılmamıştır.

### Model karşılaştırması — validation, threshold 0.50

| Model | Accuracy | Precision | Recall | F1 | Average Precision | FP | FN | TP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A | 0.9793 | 0.7941 | 0.5294 | 0.6353 | 0.7387 | 7 | 24 | 27 | 1442 |
| Model B | 0.9760 | 0.7778 | 0.4118 | 0.5385 | 0.6754 | 6 | 30 | 21 | 1443 |
| Model C | 0.9567 | 0.4146 | 0.6667 | 0.5113 | 0.5431 | 48 | 17 | 34 | 1401 |
| Model D | 0.9813 | 0.7949 | 0.6078 | 0.6889 | 0.7580 | 8 | 20 | 31 | 1441 |
| LR-A | 0.9680 | 0.6364 | 0.1373 | 0.2258 | 0.3844 | 4 | 44 | 7 | 1445 |
| LR-B | 0.8347 | 0.1365 | 0.7255 | 0.2298 | 0.3829 | 234 | 14 | 37 | 1215 |

Bu tablo validation kümesinde ve aynı 0.50 eşiğinde karşılaştırmadır; nihai Model D test performansı değildir. Model C ile LR-B daha yüksek Recall sağlarken daha fazla yanlış alarm üretmiştir. Model LR-A’nın yanlış alarmı az, ancak kaçırdığı arıza sayısı yüksektir.

Model D için validation kalibrasyon ölçümleri: Brier **0.01442**, log loss **0.07174**. Model A değerleri sırasıyla 0.01576 ve 0.07601’dir. Olasılık kalibrasyonu uygulanmamıştır; bunlar validation üzerinde ölçülen mevcut olasılıkların skorlarıdır. Permutation importance’ta Model D için Torque ve Rotational speed öne çıkmıştır; bu sonuçlar önem ilişkisini gösterir, nedensellik kanıtı değildir.

## 5. ML Only sisteminin çalışma mantığı

`src/ml_only.py`, kullanıcıdan Type ve beş sensör değerini alır, eksik/geçersiz girdileri doğrular ve `models/model_d_tuned_rf_pipeline.joblib` pipeline’ını tahmin için kullanır. Pipeline yeniden eğitilmez. Arıza olasılığı `predict_proba()` içinden sınıf 1 sütunundan alınır:

- Olasılık **≥ 0.35** ise arıza tahmini (1)
- Olasılık **< 0.35** ise normal tahmini (0)

Terminalde sınıf, olasılık ve eşik gösterilir. `--json-out` verilirse tahmin kaydedilebilir. Birim testleri gerçek model veya test CSV’si kullanmadan sahte pipeline ile doğrulanmıştır.

## 6. LLM Only yaklaşımı ve Gemma 4:12B pilotu

Yerel Ollama ve `gemma4:12b` kullanılmıştır. LLM Only pilotu `data/processed/validation.csv` içinden stratified yöntemle seçilmiş aynı 30 kaydı sırayla işlemiştir. Her prompt’a altı sensör değeri verilmiş; gerçek `Machine failure` etiketi prompt’a gönderilmemiştir. Modelden JSON içinde `predicted_failure` ve `reason` alanları istenmiştir. Ayarlar temperature 0, `think=False` ve streaming kapalıdır.

Pilotta 30 isteğin tamamı başarılıdır. Örneklemde 29 normal ve 1 arıza bulunur:

| Metrik | LLM Only pilot sonucu |
|---|---:|
| Accuracy | 0.1667 |
| Precision | 0.0385 |
| Recall | 1.0000 |
| F1 | 0.0741 |
| TN / FP / FN / TP | 4 / 25 / 0 / 1 |

LLM pilotu bu küçük örnekte tek arızayı yakalamış, 25 normal kayda yanlış alarm vermiştir. Bu **30 kayıtlık pilot sonucu genel model performansı değildir** ve tek arıza nedeniyle belirsizliği yüksektir.

## 7. Hybrid ML + LLM mimarisi ve çalışma mantığı

`src/hybrid.py` önce mevcut ML Only fonksiyonuyla Model D tahminini üretir. Ardından sensör değerleri, Model D etiketi, arıza olasılığı ve 0.35 eşiği yerel Gemma’ya bağlam olarak verilir. JSON Schema ile iki metin alanı istenir: `explanation` ve `maintenance_recommendation`.

LLM sınıflandırma kararı vermez ve Model D kararını değiştirmez. Kullanıcıya ML sınıfı/olasılığı/eşiği ve LLM açıklama/önerisi ayrı gösterilir. Ollama veya JSON yanıtı başarısız olursa ML sonucu korunur; LLM metni doğrulanmış teşhis olarak sunulmaz.

## 8. Üç yaklaşımın karşılaştırılması

Aşağıdaki karşılaştırma yalnızca LLM Only pilotu için seçilmiş **aynı 30 validation kaydını** kullanır. Sample dağılımı 29 normal ve 1 arızadır.

| Yaklaşım | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ML Only (Model D, 0.35) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 29 | 0 | 0 | 1 |
| LLM Only | 0.1667 | 0.0385 | 1.0000 | 0.0741 | 4 | 25 | 0 | 1 |
| Hybrid (Model D kararı) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 29 | 0 | 0 | 1 |

Bu pilotta Hybrid ile ML Only sınıflandırma sonuçları aynıdır; çünkü Hybrid sınıf kararını Model D’den alır. LLM’nin rolü tahmin açıklaması ve bakım önerisidir. 30 kayıtlık ölçüm, bir arıza örneğine dayanır ve genel performans iddiası olarak yorumlanmamalıdır. Bu tablo bağımsız test değerlendirmesinin yerine geçmez.

## 9. Tahmin süresi ve token maliyetleri

Token sayıları API kullanım ölçümüdür; para maliyeti değildir. Yerel Ollama için bu raporda bulut API ücreti hesaplanmamıştır.

| Deney | İstek sayısı | Toplam süre | Ortalama / kayıt | Prompt token | Çıktı token |
|---|---:|---:|---:|---:|---:|
| LLM Only pilot | 30 | 154.89 sn | 5.13 sn | 6.284 | 1.731 |
| Hybrid aynı kayıtlar | 30 | 217.44 sn | yaklaşık 7.25 sn | 7.822 | 2.482 |

Hybrid toplam Python süresi, her kayıtta Model D çağrısı ve LLM açıklama isteğini kapsar. İstekler sırayla gönderilmiştir. Süreler bu çalışma ortamındaki tek pilot çalışmasına aittir; donanım ve model yükleme durumuna göre değişebilir.

## 10. Sonuçlar ve proje değerlendirmesi

### Bağımsız nihai test sonucu — yalnızca Model D

Model D sabit **0.35** eşiğiyle, yeniden fit edilmeden test kümesinde bağımsız nihai değerlendirmeye tabi tutulmuştur. Testte 1.500 kayıt, 51 arıza ve 1.449 normal kayıt vardır:

| Metrik | Test sonucu |
|---|---:|
| Accuracy | 0.9847 |
| Precision | 0.8333 |
| Recall | 0.6863 |
| F1 | 0.7527 |
| F2 | 0.7114 |
| Average Precision | 0.8037 |
| TN / FP / FN / TP | 1442 / 7 / 16 / 35 |

Validation’da D@0.35 için Precision 0.7755, Recall 0.7451, F1 0.7600 ve F2 0.7510’dur. Testte Recall validation’a göre 0.0588 düşmüş, Precision 0.0578 yükselmiştir; testte 3 daha az TP ve 4 daha az FP, ayrıca 3 daha fazla FN vardır. Testte yalnızca 51 arıza olduğundan, tek bir arıza örneği Recall’ı yaklaşık 1.96 yüzde puan etkiler.

Genel olarak Model D, proje içindeki ML adayları arasında validation aşamasında seçilen ve testte raporlanan sabit ML modelidir. LLM Only pilotu bu küçük alt kümede çok fazla yanlış alarm üretmiştir. Hybrid ise ML kararını koruyup açıklama ve bakım önerisi eklemiştir; sınıflandırma ölçütlerinde ML’den bağımsız bir sınıflandırıcı değildir.

## 11. Sınırlılıklar ve gelecekteki geliştirmeler

- LLM Only ve Hybrid karşılaştırması 30 validation kaydıyla sınırlıdır; yalnızca bir arıza örneği vardır. Metrikler küçük örneklem nedeniyle kararsızdır.
- Aynı 30 kayıt üzerinde ML Only ve Hybrid’in kusursuz metrikleri tüm validation/test popülasyonuna genellenemez.
- Model D testinde 51 arıza vardır; Recall ve FN ölçümleri örnekleme duyarlıdır.
- AI4I 2020 sentetik veri setidir. Gerçek fabrika koşullarında sensör hatası, dağılım kayması, bakım politikaları ve etiket kalitesi ayrıca değerlendirilmelidir.
- LLM açıklamalarının teknik doğruluğu veya önerilerin güvenliği uzmanlarca doğrulanmış değildir. LLM çıktısı bakım kararı ya da teşhis yerine geçmemelidir.
- Yanlış alarm ve kaçırılan arıza maliyetleri bilinmediğinden operasyonel optimum eşik hesaplanmamıştır. Model D’nin 0.35 seçimi proje validation kararına dayanır ve test sonrası değiştirilmemiştir.
- Model D olasılıklarına calibration uygulanmamıştır; Brier/log loss yalnızca validation üzerinde ölçülmüştür.
- Yerel Gemma inference süresi ve token tüketimi donanım yüküne, model bellekte bulunmasına ve prompt uzunluğuna bağlıdır.

Gelecek çalışma olarak aynı protokol daha geniş ve temsil gücü yüksek validation örneklerinde ölçülebilir; LLM açıklamaları bakım uzmanlarınca değerlendirilebilir; model/LLM çalışma süreleri ve bellek kullanımı farklı koşullarda kaydedilebilir. Daha ileri Hybrid yönlendirme veya kalibrasyon yapılacaksa geliştirme yalnızca train/validation üzerinde yürütülmeli; mevcut bağımsız test sonucu ayar seçimi için kullanılmamalıdır.

## Kullanılan proje çıktıları

- ML validation karşılaştırması: `results/all_model_comparison/validation_metrics_all_models.csv`
- Model seçimi: `results/final_model_selection/model_selection_report.md`
- Bağımsız test metrikleri: `results/final_test_evaluation/final_test_metrics.csv`
- Validation-test farkı: `results/final_test_evaluation/validation_vs_test_comparison.csv`
- LLM Only pilotu: `results/llm/llm_only_pilot.json`
- Aynı 30 kayıtta Hybrid: `results/comparison/hybrid_validation_30.json`
- Üç yaklaşım karşılaştırması: `results/comparison/metrics_comparison.csv`
- Kayıt bazında karşılaştırma: `results/comparison/per_record_comparison.csv`
