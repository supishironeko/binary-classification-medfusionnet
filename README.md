# Binary Classification with MedFusionNet

*Chest X-ray: normal vs pneumonia*

[![Reproduce](https://github.com/supishironeko/binary-classification-medfusionnet/actions/workflows/reproduce.yml/badge.svg)](https://github.com/supishironeko/binary-classification-medfusionnet/actions/workflows/reproduce.yml)

Project akhir (capstone) saya untuk workshop **Reproducible Research** (CBIO7501).

Penulis: Sultan Hafidzh Polihito (ORCID [0009-0004-4896-4615](https://orcid.org/0009-0004-4896-4615))

## Tentang project ini

Di Tugas Akhir / magang, saya memakai arsitektur **MedFusionNet** (Gorbachev et al., 2026).
Di paper aslinya MedFusionNet dipakai untuk klasifikasi **multilabel**. Pertanyaan project ini:
**apakah MedFusionNet juga bisa dipakai untuk klasifikasi binary?**

Saya coba dulu di data TA saya (data klinis Ashoka, buried vs normal). Hasil terbaiknya
MedFusionNet-MobileNetV2 dengan akurasi test 0.9259 (n = 27). Data itu data medis privat, jadi
tidak ada di repo ini. Supaya bisa direproduksi orang lain, pipeline yang sama saya terapkan ke
dataset publik chest X-ray (Kermany et al., 2018), dan hasilnya saya bandingkan dengan Modified
DenseNet-121 dari Arulananth et al. (2024). **Repo ini hanya berisi bagian chest X-ray.**

Ada 6 model: 3 CNN (DenseNet121, MobileNetV2, EfficientNetB0) dan 3 MedFusionNet binary dengan
backbone yang sama (CNN + ViT-B/16 + fusion, output 1 sigmoid). Data dibagi 70/15/15 per pasien,
semua setting dikunci (seed 42, batch 22, threshold 0.5).

**Hasil utama (test set, 866 gambar):**

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| CNN-DenseNet121 (terbaik) | 0.9688 | 0.9784 | 0.9936 |
| MedFusionNet-MobileNetV2 | 0.9677 | 0.9775 | 0.9935 |
| Paper (Modified DenseNet-121) | 0.9703 | - | 0.9634 |

Tabel lengkap, confusion matrix, ROC dan kurva training ada di laporan (`reports/report.html`
setelah `pixi run reproduce`).

## Publikasi terkait

Belum ada publikasi dari project ini. Project ini memakai:

- Arulananth TS, et al. (2024). Classification of paediatric pneumonia using modified DenseNet-121
  deep-learning model. *IEEE Access* 12:35716. (pembanding)
- Gorbachev et al. (2026). MedFusionNet. *Communications Medicine* 6:47. (arsitektur)
- Kermany DS, et al. (2018). *Cell* 172(5):1122-1131.e9. https://doi.org/10.1016/j.cell.2018.02.010 (data)

## Isi repository

| Path | Isi |
|---|---|
| `config.toml` | semua setting (URL data, split, threshold, daftar model, angka paper) |
| `pixi.toml`, `pixi.lock` | environment software (versi dikunci) |
| `src/download.py` | download data dari Kaggle, cek md5, extract (read-only) |
| `src/prepare.py` | split 70/15/15 per pasien + cek split sama dengan Colab |
| `src/evaluate.py` | hitung metrik dari hasil training |
| `reports/report.qmd` | laporan Quarto (semua angka dihitung saat render) |
| `colab_results/` | hasil training GPU dari Colab (probabilitas prediksi per gambar), lihat README di dalamnya |
| `notebooks/` | notebook Colab asli yang dipakai untuk training, lengkap dengan output |
| `metadata/` | sumber data, lisensi data, checksum md5 |
| `data/`, `results/` | dibuat oleh pipeline, tidak masuk Git |
| `.github/workflows/reproduce.yml` | GitHub Actions: `pixi run reproduce` dari clone baru |

## Hardware

- **Reproduce (`pixi run reproduce`):** Linux x86-64 (`linux-64`), tanpa GPU, sekitar 4 GB disk
  (data 2.46 GB + hasil extract), koneksi internet. Di GitHub Actions selesai sekitar 2 menit.
  Dites di WSL2 Ubuntu dan GitHub Actions (`ubuntu-latest`).
- **Training (notebook):** GPU. Saya pakai Google Colab dengan Tesla T4, total sekitar 45 menit
  untuk 6 model.

## Cara reproduce

Butuh [Pixi](https://pixi.sh) dan Git.

```bash
git clone https://github.com/supishironeko/binary-classification-medfusionnet.git
cd binary-classification-medfusionnet
pixi install --locked
pixi run reproduce
```

`pixi run reproduce` menjalankan semua langkah berurutan:

| Task | Yang dilakukan |
|---|---|
| `download` | download data Kaggle, cek md5, extract |
| `prepare` | split per pasien, cek sama persis dengan split waktu training |
| `evaluate` | hitung metrik semua model |
| `report` | render `reports/report.qmd` |

**Training ulang (opsional, butuh GPU):** buka `notebooks/tuning_3backbone_medfusionnet.ipynb`
di Google Colab dan jalankan semua cell. Hasilnya (`run1/*.json`) bisa menggantikan isi
`colab_results/`, lalu jalankan `pixi run reproduce` lagi. Training tidak masuk `reproduce` karena
GitHub Actions tidak punya GPU.

## Output

- `reports/report.html`: laporan lengkap
- `results/split_counts.csv`: jumlah gambar dan pasien per split
- `results/accuracy_split.csv`: loss dan accuracy train/val/test per model
- `results/metrics_test.csv`: metrik test lengkap per model (termasuk TN/FP/FN/TP)

## Ketersediaan data

Data chest X-ray (Kermany, Zhang & Goldbaum, 2018) tersedia publik dengan lisensi CC BY 4.0 di
[Mendeley Data](https://doi.org/10.17632/rscbjbr9sj.2) dan
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Data tidak
disimpan di repo ini; `pixi run download` mengunduhnya dari Kaggle dan mengecek md5-nya
(`metadata/checksums.md5`). Data TA (Ashoka) adalah data klinis privat dan tidak dibagikan.

## Lisensi

- **Kode** (`src/`, `notebooks/`, `reports/report.qmd`, config): MIT license, lihat `LICENSE`.
- **Teks** (README, laporan): CC BY 4.0.
- **Data:** milik pembuat aslinya, CC BY 4.0 (tidak disimpan di repo ini).

## Cara cite

Lihat `CITATION.cff`, atau klik **Cite this repository** di halaman GitHub.

## Kontak

Sultan Hafidzh Polihito. Pertanyaan atau masalah: buka
[issue](https://github.com/supishironeko/binary-classification-medfusionnet/issues) di GitHub.
