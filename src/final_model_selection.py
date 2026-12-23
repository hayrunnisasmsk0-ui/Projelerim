from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / 'results/final_model_selection'
out.mkdir(parents=True, exist_ok=True)
validation = pd.read_csv(root/'results/all_model_comparison/validation_metrics_all_models.csv')
thresholds = pd.read_csv(root/'results/all_model_comparison/threshold_comparison_all_models.csv')
best = pd.read_csv(root/'results/all_model_comparison/best_thresholds_all_models.csv')
cal = pd.read_csv(root/'results/model_interpretation/calibration_metrics.csv')
perm = pd.read_csv(root/'results/model_interpretation/permutation_importance_validation.csv')

# Model candidates: validation metrics at 0.50 plus the best F1/F2 grid points.
bw = best.pivot(index='model', columns='metric', values=['best_threshold','score'])
bw.columns = [f'{field}_{metric.lower()}' for field, metric in bw.columns]
bw = bw.rename(columns={'best_threshold_f1':'best_f1_threshold','score_f1':'best_f1_score',
                         'best_threshold_f2':'best_f2_threshold','score_f2':'best_f2_score'}).reset_index()
perm_ranked = perm.sort_values(['model','importance_mean_average_precision_drop'], ascending=[True,False])
perm_rows=[]
for model, group in perm_ranked.groupby('model'):
    top=group.head(2).reset_index(drop=True)
    perm_rows.append({'model':model,'permutation_top_feature':top.loc[0,'feature'],
                      'permutation_top_ap_drop':top.loc[0,'importance_mean_average_precision_drop'],
                      'permutation_second_feature':top.loc[1,'feature'],
                      'permutation_second_ap_drop':top.loc[1,'importance_mean_average_precision_drop']})
candidate = validation.merge(bw,on='model',how='left').merge(cal,on='model',how='left').merge(pd.DataFrame(perm_rows),on='model',how='left')
candidate.to_csv(out/'final_candidate_comparison.csv',index=False)

points=[('Model D',.30,'Model D — en iyi F2'),('Model D',.35,'Model D — en iyi F1'),
        ('Model A',.35,'Model A — en iyi F1'),('Model A',.20,'Model A — en iyi F2')]
rows=[]
for model,thr,role in points:
    r=thresholds[(thresholds.model==model)&(thresholds.threshold.sub(thr).abs()<1e-9)].iloc[0]
    rows.append({'candidate':role,'model':model,'threshold':thr,'precision':r.precision,'recall':r.recall,
                 'f1':r.f1,'f2':r.f2,'TP':int(r.TP),'FP':int(r.FP),'TN':int(r.TN),'FN':int(r.FN),
                 'cost_expression':f'{int(r.FP)}*C_FP + {int(r.FN)}*C_FN'})
decision=pd.DataFrame(rows)
base=decision[(decision.model=='Model D')&(decision.threshold==.35)].iloc[0]
decision['delta_FP_vs_selected_D_0_35']=decision.FP-base.FP
decision['delta_FN_vs_selected_D_0_35']=decision.FN-base.FN
def format_delta_cost(row):
    terms=[]
    for delta, symbol in ((int(row.delta_FP_vs_selected_D_0_35),'C_FP'),(int(row.delta_FN_vs_selected_D_0_35),'C_FN')):
        if delta:
            sign='+' if delta > 0 else '−'
            terms.append(f'{sign} {abs(delta)}×{symbol}')
    return '0' if not terms else ' '.join(terms)
decision['delta_cost_expression_vs_selected_D_0_35']=decision.apply(format_delta_cost,axis=1)
decision.to_csv(out/'threshold_decision_comparison.csv',index=False)

# Plots: all-model validation scores, candidate score trade-off, errors, and existing calibration metrics.
metric_cols=['precision','recall','f1','average_precision']
fig,ax=plt.subplots(figsize=(12,6))
validation.set_index('model')[metric_cols].plot(kind='bar',ax=ax,color=['#4C78A8','#E45756','#72B7B2','#F2CF5B'])
ax.set(title='Altı model — validation, threshold=0.50',ylabel='Skor',xlabel='Model',ylim=(0,1))
ax.tick_params(axis='x',rotation=20); ax.grid(axis='y',alpha=.3)
ax.legend(['Precision','Recall','F1','Average Precision'],ncol=2); fig.tight_layout()
fig.savefig(out/'six_model_validation_metrics.png',dpi=150,bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(11,6))
decision.set_index('candidate')[['precision','recall','f1','f2']].plot(kind='bar',ax=ax,color=['#4C78A8','#E45756','#72B7B2','#F2CF5B'])
ax.set(title='Aday eşiklerin Precision / Recall / F1 / F2 karşılaştırması',ylabel='Skor',xlabel='Aday',ylim=(0,1))
ax.tick_params(axis='x',rotation=18); ax.grid(axis='y',alpha=.3); fig.tight_layout()
fig.savefig(out/'candidate_threshold_metrics.png',dpi=150,bbox_inches='tight'); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,5.5))
for ax,metric,title,color in [(axes[0],'FP','Yanlış alarm (FP)','#E45756'),(axes[1],'FN','Kaçırılan arıza (FN)','#4C78A8')]:
    bars=ax.bar(decision.candidate,decision[metric],color=color); ax.bar_label(bars,padding=3)
    ax.set(title=title,ylabel='Kayıt sayısı'); ax.tick_params(axis='x',rotation=22); ax.grid(axis='y',alpha=.3)
fig.suptitle('Aday eşiklerde validation hata adetleri'); fig.tight_layout()
fig.savefig(out/'candidate_threshold_error_counts.png',dpi=150,bbox_inches='tight'); plt.close(fig)
cal_ab=cal[cal.model.isin(['Model A','Model D'])].set_index('model').loc[['Model A','Model D']]
fig,axes=plt.subplots(1,2,figsize=(10,4.8))
for ax,metric,title in [(axes[0],'brier_score','Brier score (düşük daha iyi)'),(axes[1],'log_loss','Log loss (düşük daha iyi)')]:
    bars=ax.bar(cal_ab.index,cal_ab[metric],color=['#4C78A8','#72B7B2']); ax.bar_label(bars,fmt='%.4f',padding=3)
    ax.set(title=title,ylabel='Skor'); ax.grid(axis='y',alpha=.3)
fig.suptitle('Model A ve D — validation kalibrasyon ölçümleri'); fig.tight_layout()
fig.savefig(out/'model_a_d_calibration_comparison.png',dpi=150,bbox_inches='tight'); plt.close(fig)

# Markdown summary tables.
sumcols=['model','accuracy','precision','recall','f1','average_precision','FP','FN','TP','TN',
         'best_f1_threshold','best_f1_score','best_f2_threshold','best_f2_score']
st=candidate[sumcols].rename(columns={'model':'Model','accuracy':'Accuracy','precision':'Precision','recall':'Recall',
 'f1':'F1@0.50','average_precision':'Average Precision','best_f1_threshold':'Best F1 threshold','best_f1_score':'Best F1',
 'best_f2_threshold':'Best F2 threshold','best_f2_score':'Best F2'})
for c in ['Accuracy','Precision','Recall','F1@0.50','Average Precision','Best F1','Best F2']:
    st[c]=st[c].map(lambda x:f'{x:.4f}')
def markdown_table(frame):
    headers = [str(column) for column in frame.columns]
    body = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    widths = [max(len(headers[i]), *(len(row[i]) for row in body)) for i in range(len(headers))]
    header_line = '| ' + ' | '.join(headers[i].ljust(widths[i]) for i in range(len(headers))) + ' |'
    separator = '| ' + ' | '.join('-' * widths[i] for i in range(len(headers))) + ' |'
    body_lines = ['| ' + ' | '.join(row[i].ljust(widths[i]) for i in range(len(headers))) + ' |' for row in body]
    return '\n'.join([header_line, separator] + body_lines)
summary_md=markdown_table(st)
dt=decision[['candidate','threshold','precision','recall','f1','f2','TP','FP','TN','FN','cost_expression','delta_cost_expression_vs_selected_D_0_35']].rename(columns={
 'candidate':'Aday','threshold':'Eşik','precision':'Precision','recall':'Recall','f1':'F1','f2':'F2',
 'cost_expression':'Toplam sembolik maliyet','delta_cost_expression_vs_selected_D_0_35':'D@0.35’e göre sembolik fark'})
for c in ['Eşik','Precision','Recall','F1','F2']: dt[c]=dt[c].map(lambda x:f'{x:.4f}')
decision_md=markdown_table(dt)
ct=cal_ab.reset_index()[['model','brier_score','log_loss','validation_prevalence','mean_predicted_failure_probability']].rename(columns={
 'model':'Model','brier_score':'Brier','log_loss':'Log loss','validation_prevalence':'Validation prevalansı','mean_predicted_failure_probability':'Ortalama tahmin olasılığı'})
for c in ['Brier','Log loss','Validation prevalansı','Ortalama tahmin olasılığı']: ct[c]=ct[c].map(lambda x:f'{x:.6f}')
cal_md=markdown_table(ct)
report=f'''# Aşama 15 — Final ML modeli ve threshold karar analizi

## Test öncesi sabitlenen karar

**Model D (Tuned Random Forest), threshold=0.35.** Bu karar mevcut validation sonuçlarına dayanarak sabitlenmiştir. Son test değerlendirmesine kadar değiştirilmemelidir. Bu aşamada test verisi açılmadı, model eğitilmedi ve mevcut pipeline dosyaları değiştirilmedi.

İşletmeye ait yanlış alarm/kaçırılan arıza maliyetleri verilmediği için parasal varsayım yapmadım. Dengeli seçim ölçütü olarak F1'i kullandım: Model D@0.35, altı modelin denenen threshold grid'i içinde en yüksek F1'i (0.7600) sağlıyor. Ayrıca Model A'nın F1 eşiği olan 0.35'te aynı 11 FP ile 3 daha fazla arıza yakalıyor (38 TP/13 FN; A: 35 TP/16 FN).

## Altı model — threshold 0.50 validation özeti

{summary_md}

Model D@0.50, Model A'ya göre biraz daha yüksek F1, Recall ve Average Precision sağlıyor; yanlış alarm sayısı 8'e karşı 7, kaçırılan arıza 20'ye karşı 24. Model C ve LR-B daha yüksek Recall sunuyor fakat daha fazla FP üretiyor. LR-A'nın FP'si az, ancak arızaların çoğunu kaçırıyor. Tek bir metrik nihai seçimi tek başına belirlemiyor.

## Model D ve Model A eşik adayları

{decision_md}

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

{cal_md}

Model D'nin iki skoru da daha düşük; ortalama tahmini arıza olasılığı (%3,4035) validation prevalansına (%3,4) Model A'dan (%3,2063) daha yakın. Bu sadece mevcut validation split'i için kalibrasyon göstergesidir, üretim garantisi değildir. Permutation importance'ta D için öne çıkan özellikler Torque (AP düşüşü 0,4374), Rotational speed (0,4139), Air temperature (0,3834); A için Rotational speed (0,4102) ve Torque (0,4046). Bunlar ilişki katkısıdır, nedensellik değildir.

## Nihai seçim kaydı

**Sabit seçim: Model D + threshold 0.35.** Gerekçe: maliyet bilgisi yokken en yüksek dengeli F1, Model A@0.35'e göre aynı FP ile daha fazla TP ve Model D'nin daha iyi Average Precision/validation kalibrasyon ölçümleri. D@0.30, missed-failure maliyetinin öncelendiği senaryoda güçlü alternatif olsa da bu kararda F1 dengesi tercih edilmiştir. Son test değerlendirmesi seçimi yeniden ayarlamak için kullanılmayacaktır.
'''
(out/'model_selection_report.md').write_text(report,encoding='utf-8')
print('Completed output files:')
for p in sorted(out.iterdir()): print(p.name, p.stat().st_size)
print('\nSelected choice: Model D threshold 0.35')
print(decision[['candidate','threshold','precision','recall','f1','f2','TP','FP','TN','FN','delta_cost_expression_vs_selected_D_0_35']].to_string(index=False))
