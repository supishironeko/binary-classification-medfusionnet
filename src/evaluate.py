"""Hitung semua metrik dari hasil training Colab (colab_results/*.json).

Hasil:
- results/accuracy_split.csv : loss dan accuracy train/val/test per model
- results/metrics_test.csv   : metrik test lengkap per model (+ confusion matrix TN/FP/FN/TP)

Jalankan: pixi run evaluate
"""
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

cfg = tomllib.loads(Path("config.toml").read_text())["eval"]
thr = cfg["threshold"]


def metrics(y, p):
    """Sama dengan hitung_metrik() di notebook."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "npv": tn / (tn + fn),
        "f1": f1_score(y, pred, zero_division=0),
        "auc_roc": roc_auc_score(y, p),
        "auc_pr": average_precision_score(y, p),
        "mcc": matthews_corrcoef(y, pred),
        "kappa": cohen_kappa_score(y, pred),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


split_rows, test_rows = [], []
for name in cfg["models"]:
    res = json.loads(Path(f"colab_results/{name}.json").read_text())
    for s in ["train", "val", "test"]:
        y, p = np.array(res[s]["y"]), np.array(res[s]["prob"])
        split_rows.append({"model": name, "split": s, "n": len(y), "loss": res[s]["loss"],
                           "accuracy": accuracy_score(y, (p >= thr).astype(int))})
    y, p = np.array(res["test"]["y"]), np.array(res["test"]["prob"])
    test_rows.append({"model": name, **metrics(y, p), "test_loss": res["test"]["loss"],
                      "best_epoch": res["best_epoch"], "epochs_run": len(res["history"]),
                      "train_time_s": round(res["train_time_s"])})

Path("results").mkdir(exist_ok=True)
pd.DataFrame(split_rows).to_csv("results/accuracy_split.csv", index=False)
test = pd.DataFrame(test_rows).sort_values("f1", ascending=False)
test.to_csv("results/metrics_test.csv", index=False)

print(f"Threshold {thr}")
print(test[["model", "accuracy", "f1", "auc_roc", "mcc", "TN", "FP", "FN", "TP"]].round(4).to_string(index=False))
