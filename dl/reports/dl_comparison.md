# Tablosal Veride Derin Öğrenme: MLP ile Gelir Tahmini ve Karar Ağacı/XGBoost Karşılaştırması

Bu dosya `dl/run.py` tarafından üretilir; elle değiştirme. Commit `4c4e892` (commit edilmemiş değişiklik var), 2026-12-08 12:48.

Sıfırdan karar ağacı (yargucu) Yapay Öğrenme dersi kapsamında geliştirilmiştir. Bu derste yeni olan kısım MLP deneyi ve ortak değerlendirmedir.

## Kurulum

- Veri: UCI Adult. 96 özellik (one-hot sonrası). Train 26,048, doğrulama 6,513 (stratified, seed 42), test 16,281 (`adult.test`).
- **Tüm modeller aynı train kümesinde eğitildi.** Ayar, erken durdurma ve eşik seçimi yalnızca doğrulama kümesinde yapıldı.
- "Ders ayarı": Yapay Öğrenme projesindeki hiperparametreler. "Ayarlı": doğrulama PR-AUC'si en yüksek aday.
- MLP: 5 seed, ortalama ± standart sapma. Adam lr 1e-3, batch 256, doğrulama kaybında erken durdurma (sabır 10). Sayısal sütunlar train istatistikleriyle standartlaştırıldı.
- Kontrol: yargucu tüm `adult.data` ile eğitilince test F1 0,6542 (Yapay Öğrenme raporu: 0,6542).

## Test sonuçları, eşik 0,5

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Yargucu (sıfırdan), ders ayarı | 79,47 | 54,33 | 82,11 | 0,6539 | 0,8883 | 0,6981 |
| Yargucu (sıfırdan), ayarlı | 79,25 | 53,79 | 86,32 | 0,6628 | 0,9039 | 0,7738 |
| sklearn ağaç, ders ayarı | 79,41 | 54,24 | 81,98 | 0,6529 | 0,8876 | 0,6956 |
| sklearn ağaç, ayarlı | 79,53 | 54,23 | 85,73 | 0,6643 | 0,9035 | 0,7733 |
| XGBoost, ders ayarı | 82,89 | 59,41 | 87,08 | 0,7063 | 0,9256 | 0,8211 |
| XGBoost, ayarlı | 83,30 | 60,24 | 86,19 | 0,7092 | 0,9268 | 0,8246 |
| MLP, plan ayarı | 80,33 ± 0,26 | 55,45 ± 0,44 | 85,20 ± 0,58 | 0,6717 ± 0,0016 | 0,9045 ± 0,0004 | 0,7577 ± 0,0013 |
| MLP, ayarlı | 80,78 ± 0,37 | 56,16 ± 0,65 | 85,23 ± 0,89 | 0,6770 ± 0,0021 | 0,9092 ± 0,0007 | 0,7739 ± 0,0009 |
| MLP + embedding | 80,58 ± 0,21 | 55,77 ± 0,34 | 86,04 ± 0,39 | 0,6767 ± 0,0015 | 0,9101 ± 0,0007 | 0,7765 ± 0,0025 |

## Test sonuçları, doğrulamada F1'i en yükselten eşik

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Yargucu (sıfırdan), ders ayarı | 80,76 | 56,84 | 77,15 | 0,6545 | 0,8883 | 0,6981 |
| Yargucu (sıfırdan), ayarlı | 84,97 | 68,32 | 67,84 | 0,6808 | 0,9039 | 0,7738 |
| sklearn ağaç, ders ayarı | 80,73 | 56,82 | 76,70 | 0,6528 | 0,8876 | 0,6956 |
| sklearn ağaç, ayarlı | 84,96 | 68,39 | 67,60 | 0,6799 | 0,9035 | 0,7733 |
| XGBoost, ders ayarı | 85,54 | 66,50 | 78,11 | 0,7184 | 0,9256 | 0,8211 |
| XGBoost, ayarlı | 86,59 | 71,02 | 73,04 | 0,7202 | 0,9268 | 0,8246 |
| MLP, plan ayarı | 83,35 ± 0,41 | 62,06 ± 1,27 | 76,21 ± 2,16 | 0,6837 ± 0,0018 | 0,9045 ± 0,0004 | 0,7577 ± 0,0013 |
| MLP, ayarlı | 84,27 ± 0,29 | 64,72 ± 1,07 | 73,58 ± 1,47 | 0,6884 ± 0,0009 | 0,9092 ± 0,0007 | 0,7739 ± 0,0009 |
| MLP + embedding | 84,28 ± 0,31 | 64,62 ± 1,29 | 74,21 ± 2,07 | 0,6904 ± 0,0019 | 0,9101 ± 0,0007 | 0,7765 ± 0,0025 |

ROC-AUC ve PR-AUC eşikten bağımsızdır, iki tabloda aynıdır.

## Seçilen ayarlar

| Model | Ayar (ayarlı) | Aday sayısı | Eşik (val) | Eğitim süresi (sn) |
|---|---|---|---|---|
| Yargucu (sıfırdan) | max_depth=12, min_samples_leaf=50, criterion=entropy | 24 | 0,670 | 2,269 |
| sklearn ağaç | max_depth=12, min_samples_leaf=50, criterion=entropy | 24 | 0,672 | 0,096 |
| XGBoost | max_depth=5, learning_rate=0.1, ağaç sayısı=287 | 6 | 0,677 | 0,860 |
| MLP | hidden=(128, 64), dropout=0.25, pos_weight=True, log1p=False | 6 | 0,653 | 2,89 |
| MLP + embedding | hidden=(128, 64), dropout=0.25, pos_weight=True, log1p=False, max_dim=2 | 3 | 0,636 | 7,58 |

Parametre sayısı: one-hot MLP 20,737, embedding MLP 11,205. Süreler CPU'da (4 thread) ölçüldü.

## Ablation (yalnızca doğrulama kümesi)

| Varyant | Parametre | Epoch | Recall | Precision | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| taban (128-64, dropout 0,25) | 20,737 | 17 | 87,44 | 56,76 | 0,6883 ± 0,0020 | 0,7786 ± 0,0021 |
| class weight kapalı | 20,737 | 22 | 64,48 | 73,08 | 0,6849 ± 0,0073 | 0,7781 ± 0,0026 |
| dropout yok | 20,737 | 10 | 87,18 | 56,61 | 0,6864 ± 0,0037 | 0,7775 ± 0,0024 |
| dropout 0,5 | 20,737 | 26 | 88,19 | 55,74 | 0,6829 ± 0,0053 | 0,7760 ± 0,0057 |
| tek katman (64) | 6,273 | 48 | 87,65 | 56,35 | 0,6860 ± 0,0025 | 0,7740 ± 0,0041 |
| geniş-derin (256-128-64) | 66,049 | 8 | 87,18 | 56,80 | 0,6878 ± 0,0034 | 0,7765 ± 0,0028 |
| log1p kapalı | 20,737 | 11 | 87,41 | 57,53 | 0,6938 ± 0,0029 | 0,7950 ± 0,0012 |
| embedding (boyut ≤16) | 15,954 | 12 | 87,60 | 57,10 | 0,6913 ± 0,0030 | 0,7924 ± 0,0013 |
| embedding (boyut ≤2) | 11,205 | 24 | 87,70 | 56,80 | 0,6894 ± 0,0032 | 0,7957 ± 0,0016 |
| embedding + log1p | 15,954 | 14 | 87,17 | 56,15 | 0,6830 ± 0,0019 | 0,7694 ± 0,0023 |

One-hot satırları taban ayardan tek bir şeyi değiştirir. Embedding satırları kendi aralarında karşılaştırılır; her kategorik değişken için min(üst sınır, (kategori sayısı+1)//2) boyutlu bir vektör öğrenilir.

## Özellik önemi (permutation, doğrulama kümesi, PR-AUC kaybı)

| Değişken | Yargucu | XGBoost | MLP (one-hot) | MLP (embedding) |
|---|---|---|---|---|
| capital-gain | 0,233 | 0,234 | 0,186 | 0,192 |
| education-num | 0,092 | 0,064 | 0,066 | 0,072 |
| age | 0,043 | 0,062 | 0,039 | 0,051 |
| marital-status | 0,168 | 0,115 | 0,038 | 0,053 |
| relationship | 0,002 | 0,019 | 0,038 | 0,042 |
| occupation | 0,019 | 0,032 | 0,034 | 0,033 |
| hours-per-week | 0,028 | 0,020 | 0,022 | 0,024 |

Yargucu'nun ders ayarındaki kök kuralı: `marital-status_Married-civ-spouse`. İlişkili değişkenler (`marital-status` / `relationship`, `education` / `education-num`) önemi paylaşır.

## Kararlar ve gerekçeleri

- **Ayrı doğrulama kümesi:** test setine bakarak ayar seçmek sonucu olduğundan iyi gösterir.
- **Ağaçlara da ayar hakkı:** yalnız MLP ayarlansaydı karşılaştırma MLP lehine olurdu.
- **Seçim ölçütü PR-AUC:** veri dengesiz (%76/%24) ve PR-AUC eşikten bağımsız.
- **`pos_weight` = negatif/pozitif:** ağaçlardaki `class_weight='balanced'` ile aynı göreli ağırlık.
- **Standartlaştırma ve log1p:** ağaçlar ölçekten etkilenmez, MLP etkilenir.
- **Yargucu olasılıkları:** yapraktaki ağırlıklı pozitif oranı; ağacın kodu değiştirilmedi.

## Sınırlar

- Tek veri seti ve tek train/doğrulama ayrımı. Ağaçlar deterministik olduğundan onlar için std verilmedi; modeller arası küçük farklar bu yüzden kesin bir sıralama sayılmamalı.
- Aday sayıları eşit değil (tablodaki "Aday sayısı").
- Eksik değer modları, Yapay Öğrenme ön işlemesindeki gibi tüm `adult.data` üzerinden hesaplanır (doğrulama dahil, test hariç).

## Grafikler

![Model karşılaştırması](figures/model_comparison.png)
![PR eğrisi](figures/pr_curve.png)
![ROC eğrisi](figures/roc_curve.png)
![Karışıklık matrisleri](figures/confusion_matrices.png)
![Eğitim eğrisi](figures/training_curve.png)
![Özellik önemi](figures/feature_importance.png)

Grafiklerde ağaçlar "ayarlı" hâlidir; eğri ve matrislerde MLP'ler seed 0'dır.
