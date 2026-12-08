# Tablosal Veride Derin Öğrenme

MLP ile gelir tahmini ve sıfırdan karar ağacı / XGBoost karşılaştırması (Derin Öğrenme dersi).

Sıfırdan karar ağacı (`../src/yargucu`) Yapay Öğrenme dersi kapsamında geliştirilmiştir. Bu klasör onu yalnızca içe aktarır; o projenin dosyalarını ve çıktılarını değiştirmez.

## Soru ve sonuç

Tablo biçimindeki bir veride küçük bir sinir ağı, karar ağacı ve XGBoost ile yarışabiliyor mu?

| Test (ayarlanmış modeller) | F1 (eşik 0,5) | PR-AUC |
|---|---|---|
| Yargucu (sıfırdan ağaç) | 0,663 | 0,774 |
| MLP, one-hot (20.737 parametre) | 0,677 | 0,774 |
| MLP, embedding (11.205 parametre) | 0,677 | 0,777 |
| XGBoost | 0,709 | 0,825 |

Bu veride MLP'ler tek ağaç düzeyinde, XGBoost önde. Ayrıntılar: [rapor](reports/dl_comparison.md), [sunum rehberi](SUNUM.md).

## Çalıştırma (depo kökünden)

```powershell
uv run --project dl python dl/run.py
```

Yaklaşık 5 dakika sürer (CPU). Çıktılar `dl/reports/` altına yazılır: `dl_comparison.md`, `results.json`, `run.log`, `figures/`.

## Testler

```powershell
uv run --project dl pytest dl/tests
```

## Yapı

| Dosya | İçerik |
|---|---|
| `gelir/data.py` | Ön işleme, train/doğrulama/test ayrımı, ölçekleme |
| `gelir/models.py` | MLP eğitimi, yargucu yaprak olasılıkları |
| `gelir/scoring.py` | Ortak metrikler ve eşik seçimi |
| `gelir/experiment.py` | Hiperparametre adayları, ablation, final ölçümler |
| `gelir/report.py` | Grafikler ve rapor |
