# Aşama 16 — Final Test Evaluation

## Sabit değerlendirme protokolü

Bağımsız nihai test değerlendirmesinde yalnızca `models/model_d_tuned_rf_pipeline.joblib` kullanıldı. Pipeline yeniden eğitilmedi, fit edilmedi ve değiştirilmedi. 15. aşamada sabitlenen **threshold=0.35** aynen korundu. Arıza olasılığı `predict_proba()` çıktısında sınıf sıralaması `[0, 1]` içinden sınıf `1` sütunuyla alındı. Tahmin kuralı: `probability >= 0.35 → arıza (1)`.

Test kümesi bu proje içinde ilk kez nihai değerlendirme amacıyla yüklendi. Aşağıdaki test sonuçları bağımsız nihai performans raporudur; model veya threshold seçimini değiştirmek için kullanılmayacaktır.

## Train, validation ve test sınıf dağılımları

| split      | records | normal_0 | failure_1 | failure_percent |
| ---------- | ------- | -------- | --------- | --------------- |
| Train      | 7000    | 6763     | 237       | 3.386%          |
| Validation | 1500    | 1449     | 51        | 3.400%          |
| Test       | 1500    | 1449     | 51        | 3.400%          |

Test kümesinde **51 arıza** ve 1449 normal kayıt vardır. Azınlık sınıfındaki 51 örnek, özellikle Recall ve Precision tahminlerinin belirsizliğini artırır: tek bir ek/doğru/kaçırılmış arıza gözlemi oranları yaklaşık 1.96 yüzde puan etkiler. Bu nedenle sonuçlar bu sabit test örneklemi için yorumlanmalıdır.

## Test metrikleri — Model D @ 0.35

- **Accuracy:** 0.9847
- **Precision:** 0.8333
- **Recall:** 0.6863
- **F1:** 0.7527
- **F2:** 0.7114
- **Average Precision:** 0.8037

| Gerçek / Tahmin   | Tahmin normal (0) | Tahmin arıza (1) |
| ----------------- | ----------------- | ---------------- |
| Gerçek normal (0) | 1442              | 7                |
| Gerçek arıza (1)  | 16                | 35               |

- **TP:** 35 arıza doğru yakalandı.
- **FP:** 7 normal kayıt yanlış alarm oldu.
- **TN:** 1442 normal kayıt doğru sınıflandı.
- **FN:** 16 arıza kaçırıldı.
- **Average Precision / PR-AUC:** eşik bağımsız sıralama ölçüsüdür; arıza sınıfının az olduğu durumda PR davranışını özetler.

## Validation ile karşılaştırma

Validation değerleri `results/all_model_comparison/threshold_comparison_all_models.csv` dosyasından Model D ve 0.35 için alındı; validation üzerinde model tahmini yeniden hesaplanmadı.

| model   | threshold | metric            | validation_value | test_value | test_minus_validation |
| ------- | --------- | ----------------- | ---------------- | ---------- | --------------------- |
| Model D | 0.35      | accuracy          | 0.9840           | 0.9847     | +0.0007               |
| Model D | 0.35      | precision         | 0.7755           | 0.8333     | +0.0578               |
| Model D | 0.35      | recall            | 0.7451           | 0.6863     | -0.0588               |
| Model D | 0.35      | f1                | 0.7600           | 0.7527     | -0.0073               |
| Model D | 0.35      | f2                | 0.7510           | 0.7114     | -0.0396               |
| Model D | 0.35      | average_precision | 0.7580           | 0.8037     | +0.0457               |
| Model D | 0.35      | TN                | 1438.0000        | 1442.0000  | +4.0000               |
| Model D | 0.35      | FP                | 11.0000          | 7.0000     | -4.0000               |
| Model D | 0.35      | FN                | 13.0000          | 16.0000    | +3.0000               |
| Model D | 0.35      | TP                | 38.0000          | 35.0000    | -3.0000               |

## Değerlendirme ve sınırlılıklar

Modelin güçlü yönü, testte yakalanan arızaların oranı (Recall) ve yanlış alarm oranı (Precision) arasındaki dengeyi sabitlenen eşikte sunmasıdır. Zayıf yönü, kaçırılan arızaların (`FN=16`) operasyonel etkisinin bulunabilmesi ve testteki az sayıda arıza nedeniyle metriklerin örnekleme duyarlı olmasıdır. Accuracy, normal kayıtların çokluğu nedeniyle tek başına başarı ölçüsü olarak yorumlanmamalıdır.

Bu ölçüm bağımsız nihai değerlendirmedir; threshold 0.35 ve Model D kararı korunmuştur. Test sonuçlarına bakarak yeni seçim, eşik ayarı veya eğitim yapılmamıştır.
