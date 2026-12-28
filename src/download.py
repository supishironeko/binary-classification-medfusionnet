"""Download dataset chest X-ray dari Kaggle, cek md5, lalu extract ke data/raw/.

Jalankan: pixi run download
"""
import hashlib
import os
import tomllib
import urllib.request
import zipfile
from pathlib import Path

cfg = tomllib.loads(Path("config.toml").read_text())["data"]
zip_path = Path(cfg["zip"])
data_dir = Path(cfg["dir"])
expected_md5 = Path("metadata/checksums.md5").read_text().split()[0]


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if data_dir.exists():
    print("Data sudah ada:", data_dir)
    raise SystemExit(0)

# 1. Download (kalau zip belum ada)
zip_path.parent.mkdir(parents=True, exist_ok=True)
if not zip_path.exists():
    print("Download", cfg["url"])
    req = urllib.request.Request(cfg["url"], headers={"User-Agent": "Mozilla/5.0"})
    tmp = zip_path.with_suffix(".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total, done = int(r.headers["Content-Length"]), 0
        for chunk in iter(lambda: r.read(1 << 22), b""):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.rename(zip_path)

# 2. Cek md5
got = md5sum(zip_path)
if got != expected_md5:
    raise SystemExit(f"md5 TIDAK COCOK: {got} (harusnya {expected_md5}). Hapus {zip_path} lalu coba lagi.")
print("md5 OK:", got)

# 3. Extract folder utama saja (zip berisi duplikat chest_xray/chest_xray/ dan __MACOSX)
n = 0
with zipfile.ZipFile(zip_path) as z:
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) == 4 and parts[1] in ("train", "val", "test") and parts[3].endswith(".jpeg"):
            z.extract(name, data_dir.parent)
            n += 1

# 4. Data mentah dibuat read-only supaya tidak sengaja diubah
for p in data_dir.rglob("*.jpeg"):
    os.chmod(p, 0o444)
print(f"{n} gambar diextract ke {data_dir}")
