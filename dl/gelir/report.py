"""Grafikler, results.json ve dl_comparison.md."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

# Renk modele bağlıdır; tüm grafiklerde aynı kalır.
MODELS = {
    "yargucu": ("Yargucu (sıfırdan)", "#257de0"),
    "sklearn": ("sklearn ağaç", "#f47230"),
    "xgboost": ("XGBoost", "#00b894"),
    "mlp": ("MLP (one-hot)", "#f2a600"),
    "embedding": ("MLP (embedding)", "#ee7fac"),
}

plt.rcParams.update({
    "figure.dpi": 200, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(importance: dict, out: Path) -> None:
    keys = ["yargucu", "xgboost", "mlp", "embedding"]
    top = sorted(importance["mlp"], key=lambda v: -np.mean([importance[k][v] for k in keys]))[:7]
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(top))
    height = 0.2
    for i, key in enumerate(keys):
        label, color = MODELS[key]
        ax.barh(y + (i - 1.5) * height, [importance[key][v] for v in top], height * 0.92, color=color, label=label)
    ax.set_yticks(y, top)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title="Değişken karıştırılınca PR-AUC düşüşü (doğrulama)", xlabel="PR-AUC kaybı")
    ax.legend()
    _save(fig, out / "feature_importance.png")


def plot_all(split, trees: dict, mlps: dict, importance: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plot_importance(importance, out)
    mlp, emb = mlps["tuned"], mlps["embedding"]
    first = mlp["runs"][0]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    epochs = range(1, len(first["history"]["train"]) + 1)
    ax.plot(epochs, first["history"]["train"], lw=2, color="#257de0", label="eğitim")
    ax.plot(epochs, first["history"]["val"], lw=2, color="#f47230", label="doğrulama")
    ax.axvline(first["best_epoch"], color="#666666", ls="--", lw=1)
    ax.annotate(f"en iyi epoch: {first['best_epoch']}", (first["best_epoch"], ax.get_ylim()[1]),
                xytext=(4, -12), textcoords="offset points", color="#666666", fontsize=9)
    ax.set(title="MLP eğitim eğrisi (seed 0)", xlabel="epoch", ylabel="ağırlıklı BCE kaybı")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend()
    _save(fig, out / "training_curve.png")

    probas = {k: trees[k]["tuned"]["_proba_test"] for k in trees}
    probas |= {"mlp": first["_proba_test"], "embedding": emb["runs"][0]["_proba_test"]}
    for fname, title, curve in [("roc_curve.png", "ROC eğrisi (test)", "roc"),
                                ("pr_curve.png", "Precision-Recall eğrisi (test)", "pr")]:
        fig, ax = plt.subplots(figsize=(6, 5.2))
        for key, (label, color) in MODELS.items():
            if curve == "roc":
                x, y, _ = roc_curve(split.y_test, probas[key])
                ax.plot(x, y, lw=2, color=color, label=label)
            else:
                precision, recall, _ = precision_recall_curve(split.y_test, probas[key])
                ax.plot(recall, precision, lw=2, color=color, label=label)
        if curve == "roc":
            ax.plot([0, 1], [0, 1], color="#999999", ls=":", lw=1)
            ax.set(xlabel="yanlış pozitif oranı", ylabel="doğru pozitif oranı")
        else:
            ax.set(xlabel="recall", ylabel="precision")
        ax.set_title(title)
        ax.legend(loc="lower right" if curve == "roc" else "lower left")
        _save(fig, out / fname)

    matrices = {k: trees[k]["tuned"]["test"]["confusion_matrix"] for k in trees}
    matrices["mlp"] = first["test"]["confusion_matrix"]
    matrices["embedding"] = emb["runs"][0]["test"]["confusion_matrix"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    for ax, (key, (label, _)) in zip(axes, MODELS.items()):
        cm = np.array(matrices[key])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n%{100 * share[i, j]:.0f}", ha="center", va="center",
                        color="white" if share[i, j] > 0.55 else "#191919", fontsize=10)
        ax.set(title=label, xticks=[0, 1], yticks=[0, 1], xlabel="tahmin")
        ax.set_xticklabels(["≤50K", ">50K"])
        ax.set_yticklabels(["≤50K", ">50K"])
        ax.grid(False)
    axes[0].set_ylabel("gerçek")
    _save(fig, out / "confusion_matrices.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (metric, title) in zip(axes, [("f1", "F1 (eşik 0,5)"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]):
        for i, (key, (label, color)) in enumerate(MODELS.items()):
            if key in ("mlp", "embedding"):
                source = mlp if key == "mlp" else emb
                value, err = source["test"][metric]["mean"], source["test"][metric]["std"]
            else:
                value, err = trees[key]["tuned"]["test"][metric], None
            ax.bar(i, value, width=0.7, color=color, yerr=err, capsize=4)
            ax.text(i, value + 0.02, f"{value:.3f}", ha="center", fontsize=10)
        ax.set(title=title, ylim=(0, 1.05), xticks=range(5))
        ax.set_xticklabels(["Yargucu", "sklearn", "XGBoost", "MLP", "Emb. MLP"], fontsize=9)
        ax.grid(axis="x", visible=False)
    _save(fig, out / "model_comparison.png")


def strip_private(value):
    """Olasılık dizileri gibi `_` ile başlayan alanları JSON'dan çıkarır."""
    if isinstance(value, dict):
        return {k: strip_private(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [strip_private(v) for v in value]
    return value


def _pct(x: float) -> str:
    return f"{100 * x:.2f}".replace(".", ",")


def _dec(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _cells(result: dict) -> str:
    if isinstance(result["f1"], dict):
        cells = [f"{_pct(result[k]['mean'])} ± {_pct(result[k]['std'])}" for k in ["accuracy", "precision", "recall"]]
        cells += [f"{_dec(result[k]['mean'])} ± {_dec(result[k]['std'])}" for k in ["f1", "roc_auc", "pr_auc"]]
    else:
        cells = [_pct(result[k]) for k in ["accuracy", "precision", "recall"]]
        cells += [_dec(result[k]) for k in ["f1", "roc_auc", "pr_auc"]]
    return " | ".join(cells)


def _params(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items() if k not in ("early_stop", "kind"))


def write_report(payload: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(strip_private(payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    meta, trees, mlp, ablation = payload["meta"], payload["trees"], payload["mlp"], payload["ablation"]
    head = "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |\n|---|---|---|---|---|---|---|"

    def table(key: str) -> str:
        rows = [head]
        for kind in ["yargucu", "sklearn", "xgboost"]:
            rows.append(f"| {MODELS[kind][0]}, ders ayarı | {_cells(trees[kind]['course'][key])} |")
            rows.append(f"| {MODELS[kind][0]}, ayarlı | {_cells(trees[kind]['tuned'][key])} |")
        rows.append(f"| MLP, plan ayarı | {_cells(mlp['plan'][key])} |")
        rows.append(f"| MLP, ayarlı | {_cells(mlp['tuned'][key])} |")
        rows.append(f"| MLP + embedding | {_cells(mlp['embedding'][key])} |")
        return "\n".join(rows)

    config_rows = ["| Model | Ayar (ayarlı) | Aday sayısı | Eşik (val) | Eğitim süresi (sn) |", "|---|---|---|---|---|"]
    for kind in ["yargucu", "sklearn", "xgboost"]:
        t = trees[kind]["tuned"]
        extra = f", ağaç sayısı={t['best_iteration']}" if "best_iteration" in t else ""
        params = {k: v for k, v in t["params"].items() if not (extra and k == "n_estimators")}
        config_rows.append(f"| {MODELS[kind][0]} | {_params(params)}{extra} | {trees[kind]['n_candidates']} | "
                           f"{_dec(t['threshold'], 3)} | {_dec(t['fit_time'], 3)} |")
    m = mlp["tuned"]
    config_rows.append(f"| MLP | {_params(m['config'])} | {payload['mlp_candidates']} | "
                       f"{_dec(m['threshold'], 3)} | {_dec(m['fit_time'], 2)} |")

    e = mlp["embedding"]
    config_rows.append(f"| MLP + embedding | {_params(e['config'])} | {len(payload['embedding_trials'])} | "
                       f"{_dec(e['threshold'], 3)} | {_dec(e['fit_time'], 2)} |")

    importance = payload["importance"]
    imp_rows = ["| Değişken | Yargucu | XGBoost | MLP (one-hot) | MLP (embedding) |", "|---|---|---|---|---|"]
    for variable in sorted(importance["mlp"], key=lambda v: -importance["mlp"][v])[:7]:
        cells = [_dec(importance[k][variable], 3) for k in ["yargucu", "xgboost", "mlp", "embedding"]]
        imp_rows.append("| " + " | ".join([variable, *cells]) + " |")

    abl_rows = ["| Varyant | Parametre | Epoch | Recall | Precision | F1 | PR-AUC |", "|---|---|---|---|---|---|---|"]
    for name, a in (ablation | payload["embedding_trials"]).items():
        v = a["val"]
        abl_rows.append(
            f"| {name} | {a['n_params']:,} | {a['best_epoch']:.0f} | {_pct(v['recall']['mean'])} | "
            f"{_pct(v['precision']['mean'])} | {_dec(v['f1']['mean'])} ± {_dec(v['f1']['std'])} | "
            f"{_dec(v['pr_auc']['mean'])} ± {_dec(v['pr_auc']['std'])} |"
        )

    nl = "\n"
    text = f"""# Tablosal Veride Derin Öğrenme: MLP ile Gelir Tahmini ve Karar Ağacı/XGBoost Karşılaştırması

Bu dosya `dl/run.py` tarafından üretilir; elle değiştirme. Commit `{meta['git_hash']}`{' (commit edilmemiş değişiklik var)' if meta['dirty'] else ''}, {meta['date']}.

Sıfırdan karar ağacı (yargucu) Yapay Öğrenme dersi kapsamında geliştirilmiştir. Bu derste yeni olan kısım MLP deneyi ve ortak değerlendirmedir.

## Kurulum

- Veri: UCI Adult. {meta['n_features']} özellik (one-hot sonrası). Train {meta['n_train']:,}, doğrulama {meta['n_val']:,} (stratified, seed {meta['split_seed']}), test {meta['n_test']:,} (`adult.test`).
- **Tüm modeller aynı train kümesinde eğitildi.** Ayar, erken durdurma ve eşik seçimi yalnızca doğrulama kümesinde yapıldı.
- "Ders ayarı": Yapay Öğrenme projesindeki hiperparametreler. "Ayarlı": doğrulama PR-AUC'si en yüksek aday.
- MLP: {len(meta['seeds'])} seed, ortalama ± standart sapma. Adam lr 1e-3, batch 256, doğrulama kaybında erken durdurma (sabır 10). Sayısal sütunlar train istatistikleriyle standartlaştırıldı.
- Kontrol: yargucu tüm `adult.data` ile eğitilince test F1 {_dec(meta['reproduction_f1'])} (Yapay Öğrenme raporu: 0,6542).

## Test sonuçları, eşik 0,5

{table('test')}

## Test sonuçları, doğrulamada F1'i en yükselten eşik

{table('test_tuned_threshold')}

ROC-AUC ve PR-AUC eşikten bağımsızdır, iki tabloda aynıdır.

## Seçilen ayarlar

{nl.join(config_rows)}

Parametre sayısı: one-hot MLP {m['n_params']:,}, embedding MLP {e['n_params']:,}. Süreler CPU'da ({meta['torch_threads']} thread) ölçüldü.

## Ablation (yalnızca doğrulama kümesi)

{nl.join(abl_rows)}

One-hot satırları taban ayardan tek bir şeyi değiştirir. Embedding satırları kendi aralarında karşılaştırılır; her kategorik değişken için min(üst sınır, (kategori sayısı+1)//2) boyutlu bir vektör öğrenilir.

## Özellik önemi (permutation, doğrulama kümesi, PR-AUC kaybı)

{nl.join(imp_rows)}

Yargucu'nun ders ayarındaki kök kuralı: `{meta['yargucu_root']}`. İlişkili değişkenler (`marital-status` / `relationship`, `education` / `education-num`) önemi paylaşır.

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
"""
    (out / "dl_comparison.md").write_text(text, encoding="utf-8")
