"""Tek komut: uv run --project dl python dl/run.py"""

import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from gelir import experiment as ex
from gelir.data import ROOT, SPLIT_SEED, load_split
from gelir.report import plot_all, write_report
from yargucu.evaluation.metrics import f1_score
from yargucu.tree.decision_tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parent / "reports"
THREADS = 4


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        lines.append(line)
        print(line, flush=True)

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)

    split = load_split()
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "git_hash": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", "dl/gelir", "dl/run.py", "src")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": THREADS,
        "split_seed": SPLIT_SEED,
        "seeds": ex.SEEDS,
        "n_features": len(split.features),
        "n_train": len(split.y_train),
        "n_val": len(split.y_val),
        "n_test": len(split.y_test),
    }
    log(f"commit {meta['git_hash']}, torch {meta['torch']}, {meta['n_features']} özellik")

    course = DecisionTreeClassifier(class_weight="balanced", **ex.TREE_COURSE)
    course.fit(split.X_full, split.y_full)
    meta["reproduction_f1"] = f1_score(split.y_test, course.predict(split.X_test))
    log(f"kontrol: yargucu (tüm adult.data) test F1 {meta['reproduction_f1']:.4f}")

    trees = {kind: ex.run_tree(kind, split, log) for kind in ["yargucu", "sklearn", "xgboost"]}
    ablation = ex.run_ablation(split, log)

    # Ayarlı MLP: class weight açık varyantlar arasında val PR-AUC'si en yüksek olan.
    candidates = {k: v for k, v in ablation.items() if v["config"]["pos_weight"]}
    best_name = max(candidates, key=lambda k: candidates[k]["val"]["pr_auc"]["mean"])
    log(f"ayarlı MLP: {best_name}")
    mlp = {
        "plan": ex.run_mlp_final(split, ex.MLP_BASE, log),
        "tuned": ex.run_mlp_final(split, ablation[best_name]["config"], log),
    }

    payload = {
        "meta": meta, "trees": trees, "ablation": ablation,
        "mlp": mlp, "mlp_candidates": len(candidates),
    }
    plot_all(split, trees, mlp["tuned"], OUT / "figures")
    write_report(payload, OUT)
    (OUT / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"bitti: {OUT}")


if __name__ == "__main__":
    main()
