# Project1 — Sistem Mimarisi

Bu doküman mevcut `src/` kodu ve `models/model_d_tuned_rf_pipeline.joblib` dosyasının yapısına göre hazırlanmıştır. Diyagramlarda yalnızca mevcut sistemde bulunan akışlar gösterilir.

## Model D Architecture

Model D, altı sensör özelliğini kabul eden kaydedilmiş bir scikit-learn `Pipeline` yapısıdır. `ColumnTransformer`, `Type` alanını `OneHotEncoder(handle_unknown="ignore")` ile kodlar; beş sayısal sensör alanını olduğu gibi geçirir. Fitted encoder’da Type kategorileri H, L ve M’dir. Dönüşümden sonra Random Forest’a üç kodlanmış Type alanı ve beş sayısal alan olmak üzere sekiz girdi gider.

Random Forest’ın kaydedilmiş ayarları: `n_estimators=200`, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features="log2"`, `random_state=42`, `n_jobs=1`. Pipeline sınıf sırası `[0, 1]`; arıza olasılığı sınıf 1’in `predict_proba()` sütunundan alınır. Sabit işletim eşiği 0.35’tir.

```mermaid
flowchart LR
    U[Altı sensör girdisi<br/>Type + 5 sayısal sensör] --> P[Model D Pipeline<br/>preprocessor]
    P --> C{ColumnTransformer}
    C --> O[Type: OneHotEncoder<br/>handle_unknown=ignore<br/>H, L, M kategorileri]
    C --> N[Beş sayısal sensör<br/>passthrough]
    O --> X[Birleştirilmiş özellikler<br/>3 Type + 5 sayısal]
    N --> X
    X --> RF[RandomForestClassifier<br/>200 karar ağacı]
    RF --> PROB[predict_proba<br/>sınıf 1 arıza olasılığı]
    PROB --> T{Olasılık >= 0.35?}
    T -->|Evet| FAIL[Arıza tahmini: 1]
    T -->|Hayır| NORMAL[Normal tahmini: 0]
```

## Overall System Architecture

### ML Only

`src/ml_only.py` kullanıcı girdilerini doğrular ve Model D pipeline’ını yükleyip tahmin eder. Karar eşik değeri 0.35’tir. İstenirse tahmin JSON olarak kaydedilebilir.

### LLM Only

`src/llm/llm_only_pilot.py` validation’dan seçilmiş 30 kayıt üzerinde Gemma’ya altı sensör değerini gönderir. Gerçek etiket karşılaştırma için yerel kayıtta tutulur ve prompt’a gönderilmez. Gemma JSON biçiminde kendi `predicted_failure` tahminini ve `reason` alanını üretir. Bu, Model D’den ayrı bir pilot tahmindir.

### Hybrid ML + LLM

`src/hybrid.py` önce Model D ile sınıf ve olasılık üretir. Sonra sensör değerlerini, Model D sınıfını, olasılığını ve eşiğini mevcut Ollama istemcisi üzerinden Gemma 4:12B’ye gönderir. Gemma yalnızca `explanation` ve `maintenance_recommendation` üretir. **Gemma sınıf tahminini değiştirmez; Hybrid sınıf kararı Model D’den gelir.** LLM isteği veya JSON doğrulaması hata verirse Model D sonucu kullanıcıya gösterilmeye devam eder.

```mermaid
flowchart TB
    INPUT[Altı sensör girdisi]

    subgraph MLO[ML Only]
        INPUT --> MLP[src/ml_only.py<br/>girdi doğrulama]
        MLP --> MD1[Model D Pipeline]
        MD1 --> MLPRED[ML sınıfı + arıza olasılığı<br/>eşik 0.35]
        MLPRED --> MLOUT[ML Only sonucu<br/>isteğe bağlı JSON kaydı]
    end

    subgraph LONLY[LLM Only pilot]
        INPUT --> LONLYS[Validation pilotundaki<br/>aynı altı sensör alanı]
        LONLYS --> OLLAMA1[OllamaClient<br/>Gemma 4:12B]
        OLLAMA1 --> LLMCLASS[LLM sınıf tahmini<br/>predicted_failure + reason]
    end

    subgraph HYB[Hybrid ML + LLM]
        INPUT --> HYBML[Model D Pipeline<br/>predict_failure]
        HYBML --> FIXED[ML sınıfı + olasılık<br/>eşik 0.35; karar sabit]
        INPUT --> CONTEXT[Altı sensör bağlamı]
        FIXED --> CONTEXT
        CONTEXT --> OLLAMA2[Mevcut OllamaClient<br/>chat_json + JSON Schema]
        OLLAMA2 --> WORDS[Gemma yalnızca açıklama<br/>ve bakım önerisi üretir]
        FIXED --> COMBINE[Sonucu ayrı alanlarla sun]
        WORDS --> COMBINE
        OLLAMA2 -. İstek / JSON hatası .-> FALLBACK[LLM metni yok;<br/>Model D tahmini korunur]
        FIXED --> FALLBACK
    end
```

### Bileşenlerin mevcut dosyaları

| Bileşen | Mevcut dosya |
|---|---|
| Model D pipeline | `models/model_d_tuned_rf_pipeline.joblib` |
| Model D hiperparametre araması ve preprocessing tanımı | `src/hyperparameter_tuning.py` |
| Tek kayıt ML Only girdi ve tahmin akışı | `src/ml_only.py` |
| Ollama ayarları | `src/llm/llm_config.py` |
| Yerel Ollama HTTP istemcisi ve JSON Schema doğrulaması | `src/llm/ollama_client.py` |
| LLM Only validation pilotu | `src/llm/llm_only_pilot.py` |
| Hybrid akışı | `src/hybrid.py` |

## Kaynak koddan doğrulanan kapsam

- Model D preprocessing’i OneHotEncoder ve sayısal passthrough adımlarından oluşur; sayısal ölçekleme eklenmemiştir.
- Model D sınıflandırıcısı Random Forest’tır ve yukarıda pipeline dosyasından okunan ayarlarla saklanmıştır.
- Model D sınıf kararı `failure_probability >= 0.35` koşuluyla verilir.
- Hybrid’de LLM sınıf tahmini veya threshold seçimi yapmaz; yalnızca iki şemalı metin alanı döndürür.
- LLM hata kolu ML sonucu ile birlikte çalışır; hata ML tahminini silmez veya değiştirmez.
- Diyagramlarda veri tabanı, web arayüzü, router, kalibratör veya başka bir servis varsayılmamıştır; bunlar mevcut gösterilen akışta bulunmamaktadır.
