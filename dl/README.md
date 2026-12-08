# Tablosal Veride Derin Öğrenme

MLP ile gelir tahmini ve sıfırdan karar ağacı / XGBoost karşılaştırması (Derin Öğrenme dersi).

Sıfırdan karar ağacı (`../src/yargucu`) Yapay Öğrenme dersi kapsamında geliştirilmiştir. Bu klasör onu yalnızca içe aktarır; o projenin dosyalarını ve çıktılarını değiştirmez.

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
