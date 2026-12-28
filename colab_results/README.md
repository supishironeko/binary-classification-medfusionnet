# Hasil training dari Google Colab (GPU)

Training 6 model butuh GPU, jadi dijalankan sekali di Google Colab dan hasilnya disimpan di sini.
`pixi run reproduce` menghitung ulang semua metrik, tabel, dan gambar dari file-file ini.

- **Dibuat oleh:** `notebooks/tuning_3backbone_medfusionnet.ipynb` (notebook lengkap dengan output)
- **Hardware:** Google Colab, GPU Tesla T4
- **Software:** torch 2.14.1+cu130, torchvision 0.29.1+cu130
- **Tanggal:** 25 Desember 2026
- **Setting:** seed 42, batch 22, threshold 0.5, 1 run (lihat notebook)

Isi tiap `<model>.json`:
- `history`: loss dan akurasi train/val per epoch
- `best_epoch`, `train_time_s`
- `train`, `val`, `test`: `prob` (probabilitas pneumonia per gambar) dan `y` (label asli, 1 = pneumonia)
