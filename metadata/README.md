# Metadata data

## Sumber data
- **Dataset:** Chest X-Ray Images (Pneumonia), dari Kaggle:
  https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- **Sumber asli:** Kermany, Zhang & Goldbaum (2018), "Labeled Optical Coherence
  Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data,
  https://doi.org/10.17632/rscbjbr9sj.2
- **Paper:** Kermany DS, et al. (2018). Identifying medical diagnoses and treatable
  diseases by image-based deep learning. *Cell* 172(5):1122-1131.e9.
  https://doi.org/10.1016/j.cell.2018.02.010
- **Lisensi data:** CC BY 4.0
- **Isi:** 5856 gambar JPEG (1583 NORMAL, 4273 PNEUMONIA)

## Checksum
`checksums.md5` berisi md5 file zip dari Kaggle. `src/download.py` mengecek md5 ini
sebelum extract. Cek manual: `cd data/raw && md5sum -c ../../metadata/checksums.md5`
