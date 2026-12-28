"""Bagi data per pasien jadi train/val/test (70/15/15), sama seperti notebook Colab.

Lalu cek: label di tiap split harus sama persis dengan yang dipakai waktu
training di Colab (colab_results/*.json). Kalau beda, script berhenti dengan error.

Jalankan: pixi run prepare
"""
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

cfg = tomllib.loads(Path("config.toml").read_text())
data_dir = Path(cfg["data"]["dir"])
classes = cfg["data"]["classes"]
sp = cfg["split"]


def patient_id(filename):
    """person1_bacteria_1.jpeg -> person1, IM-0001-0001.jpeg -> IM-0001"""
    m = re.match(r"(person\d+)_", filename) or re.match(r"((?:NORMAL2-)?IM-\d+)-", filename)
    return m.group(1) if m else filename


# 1. Daftar semua gambar (urutannya sama dengan notebook)
rows = []
for folder in ["train", "val", "test"]:
    for label, cls in enumerate(classes):
        for p in sorted((data_dir / folder / cls).glob("*.jpeg")):
            rows.append({"path": p.relative_to(data_dir).as_posix(), "label": label,
                         "folder": folder, "patient": patient_id(p.name)})
df = pd.DataFrame(rows)
# Nomor pasien di folder test Kaggle terpisah dari train, jadi folder ikut jadi bagian ID
df["group"] = np.where(df.folder == "test", "test/", "trainval/") + df.patient

# 2. Split per pasien: 20 bagian, 3 bagian test, 3 bagian val, sisanya train
sgkf = StratifiedGroupKFold(n_splits=sp["n_folds"], shuffle=True, random_state=sp["seed"])
fold = np.zeros(len(df), dtype=int)
for k, (_, idx) in enumerate(sgkf.split(df, df.label, df.group)):
    fold[idx] = k
test_end = sp["test_folds"]
val_end = test_end + sp["val_folds"]
df["split"] = np.select([fold < test_end, fold < val_end], ["test", "val"], "train")

assert df.groupby("group").split.nunique().max() == 1, "ada pasien di lebih dari satu split!"

# 3. Cek: label tiap split sama persis dengan hasil Colab
for f in sorted(Path("colab_results").glob("*.json")):
    res = json.loads(f.read_text())
    for s in ["train", "val", "test"]:
        if df.label[df.split == s].tolist() != [int(v) for v in res[s]["y"]]:
            raise SystemExit(f"Split '{s}' BEDA dengan {f.name}. Cek versi scikit-learn "
                             f"(sekarang {sklearn.__version__}, Colab pakai < 1.8).")
print("Cek OK: split sama persis dengan yang dipakai di Colab")

# 4. Simpan
Path("data/processed").mkdir(parents=True, exist_ok=True)
df.to_csv("data/processed/split.csv", index=False)

counts = pd.crosstab(df.split, df.label.map(dict(enumerate(classes)))).loc[["train", "val", "test"]]
counts["total"] = counts.sum(axis=1)
counts["patients"] = df.groupby("split").group.nunique()
Path("results").mkdir(exist_ok=True)
counts.to_csv("results/split_counts.csv")
print(counts)
