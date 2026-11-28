# PLAN: Model AI Klasifikasi Tumor Otak (MRI)

Dokumen ini adalah panduan kerja untuk model/agent AI. Kerjakan **per fase, berurutan**. Jangan lompat fase. Setelah tiap fase selesai, berhenti, ringkas hasilnya, dan tunggu konfirmasi user sebelum lanjut.

## Aturan untuk Agent

1. Kerjakan satu fase per sesi/prompt.
2. Tulis kode dulu, **jangan jalankan install/training sebelum user review**.
3. Jangan mengubah struktur folder tanpa izin.
4. Setiap fase punya **Deliverable** dan **Acceptance Criteria**. Fase dianggap selesai jika semuanya terpenuhi.
5. Kalau ada error, tampilkan traceback, jelaskan penyebab, lalu perbaiki.
6. Fokus kode sederhana dan terbaca, beri komentar singkat.
7. Model ini alat bantu riset, bukan pengganti diagnosis dokter.

## Ringkasan Proyek

| Item        | Keterangan                                                                    |
| ----------- | ----------------------------------------------------------------------------- |
| Tujuan      | Klasifikasi citra MRI otak ke 4 kelas: glioma, meningioma, pituitary, notumor |
| Framework   | PyTorch                                                                       |
| Model       | Transfer learning (ResNet50 / EfficientNet-B0)                                |
| Dataset     | Brain Tumor MRI Dataset (Kaggle: `masoudnickparvar/brain-tumor-mri-dataset`)  |
| Output      | Model `.pth`, laporan evaluasi, Grad-CAM, API FastAPI                         |
| Environment | Python 3.10+, VS Code / Antigravity, training di lokal atau Colab             |

## Struktur Folder Target

```
brain-tumor-ai/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
├── models/
├── reports/
├── api/
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Fase 0: Setup Project

**Tugas**

- [ ] Buat struktur folder di atas
- [ ] Buat `requirements.txt` (torch, torchvision, scikit-learn, matplotlib, seaborn, pandas, pillow, opencv-python, tqdm, grad-cam, fastapi, uvicorn, python-multipart)
- [ ] Buat `.gitignore` (abaikan `data/`, `models/`, `venv/`, `__pycache__/`)
- [ ] Buat `src/config.py` berisi: path data, nama kelas, image size (224), batch size, learning rate, epoch, seed
      **Deliverable:** struktur folder, `requirements.txt`, `.gitignore`, `config.py`

**Acceptance Criteria**

- Semua folder ada
- `config.py` bisa di-import tanpa error

---

## Fase 1: Dataset dan EDA

**Tugas**

- [ ] Panduan download dataset ke `data/raw/`
- [ ] Buat `notebooks/01_eda.ipynb`:
  - Hitung jumlah gambar per kelas (train dan test)
  - Visualisasi bar chart distribusi kelas
  - Tampilkan 4 contoh gambar per kelas
  - Cek ukuran gambar (min, max, rata-rata)
  - Cek duplikat (hash gambar)
  - Cek file korup
    **Deliverable:** notebook EDA dan ringkasan temuan (ketidakseimbangan kelas, ukuran gambar, duplikat)

**Acceptance Criteria**

- Notebook jalan dari atas ke bawah tanpa error
- Ada kesimpulan tertulis di akhir notebook

---

## Fase 2: Preprocessing dan Split Data

**Tugas**

- [ ] Buat `src/dataset.py`:
  - Class `Dataset` custom atau `ImageFolder`
  - Transform train: resize 224, random rotation (maks 15°), horizontal flip, brightness/contrast ringan, ubah ke 3 channel, normalisasi ImageNet
  - Transform val/test: resize 224, 3 channel, normalisasi saja (tanpa augmentasi)
  - Fungsi `get_dataloaders()` mengembalikan train, val, test
- [ ] Split: ambil validation (15%) dari data train secara **stratified**
- [ ] Hitung class weight untuk menangani imbalance
- [ ] Jika dataset tidak punya ID pasien, catat risiko data leakage di README
      **Deliverable:** `dataset.py`, fungsi class weight

**Acceptance Criteria**

- Satu batch bisa diambil dan shape-nya benar `(B, 3, 224, 224)`
- Augmentasi hanya aktif di train
- Tidak ada gambar yang sama di train dan val

---

## Fase 3: Arsitektur Model

**Tugas**

- [ ] Buat `src/model.py`:
  - Fungsi `build_model(name, num_classes, freeze_backbone=True)`
  - Dukung `resnet50` dan `efficientnet_b0` (pretrained ImageNet)
  - Ganti layer klasifikasi akhir sesuai 4 kelas
  - Fungsi `unfreeze_backbone(model)` untuk fine-tuning tahap 2
- [ ] Tampilkan jumlah parameter total dan trainable
      **Deliverable:** `model.py`

**Acceptance Criteria**

- Forward pass dummy tensor `(2, 3, 224, 224)` menghasilkan output `(2, 4)`
- Mode freeze dan unfreeze mengubah jumlah trainable params

---

## Fase 4: Training

**Tugas**

- [ ] Buat `src/train.py`:
  - Loss: CrossEntropyLoss (dengan class weight)
  - Optimizer: Adam
  - Scheduler: ReduceLROnPlateau atau CosineAnnealing
  - Early stopping (patience 5) berdasarkan val loss
  - Tahap 1: freeze backbone (±5 epoch), tahap 2: unfreeze dengan LR lebih kecil
  - Simpan model terbaik ke `models/best_model.pth`
  - Simpan history (loss/acc per epoch) ke `reports/history.csv`
  - Progress bar (tqdm), auto pakai GPU jika ada
  - Set random seed agar reproducible
- [ ] Buat plot kurva loss dan accuracy di `reports/`
      **Deliverable:** `train.py`, `best_model.pth`, `history.csv`, plot kurva

**Acceptance Criteria**

- Training berjalan sampai selesai atau early stop
- Val accuracy meningkat dibanding epoch awal
- Tidak ada tanda overfitting parah (gap train-val wajar)

---

## Fase 5: Evaluasi

**Tugas**

- [ ] Buat `src/evaluate.py`, evaluasi di **test set**:
  - Accuracy, precision, recall, F1 per kelas (`classification_report`)
  - Confusion matrix (simpan gambar)
  - ROC-AUC per kelas (one-vs-rest) dan kurva ROC
  - Daftar sampel yang salah prediksi (simpan path-nya)
- [ ] Simpan semua hasil ke `reports/`
- [ ] Tulis analisis singkat: kelas mana paling sering salah dan kemungkinan penyebabnya
      **Deliverable:** `evaluate.py`, `reports/metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `misclassified.csv`

**Acceptance Criteria**

- Test set tidak dipakai saat training atau tuning
- **Recall** setiap kelas tumor dilaporkan jelas
- Ada analisis error tertulis

---

## Fase 6: Explainability (Grad-CAM)

**Tugas**

- [ ] Buat `src/gradcam.py`:
  - Fungsi Grad-CAM untuk satu gambar (target layer terakhir backbone)
  - Overlay heatmap di atas citra asli
  - Simpan 3 contoh benar dan 3 contoh salah per kelas ke `reports/gradcam/`
- [ ] Catat apakah model fokus pada area tumor atau pada artefak (tepi gambar, label teks)
      **Deliverable:** `gradcam.py`, gambar di `reports/gradcam/`

**Acceptance Criteria**

- Heatmap tampil dan sesuai ukuran gambar
- Ada catatan interpretasi singkat

---

## Fase 7: Inference

**Tugas**

- [ ] Buat `src/predict.py`:
  - Fungsi `predict_image(path)` mengembalikan kelas, confidence, dan probabilitas semua kelas
  - Load model sekali, dukung CPU/GPU
  - Validasi input (format gambar, file korup)
- [ ] Opsional: export ke ONNX
      **Deliverable:** `predict.py`

**Acceptance Criteria**

- Prediksi satu gambar berjalan dari command line
- Hasil sama dengan hasil di evaluasi untuk gambar yang sama

---

## Fase 8: API (FastAPI)

**Tugas**

- [ ] Buat `api/main.py`:
  - `GET /health`
  - `POST /predict` (upload gambar) mengembalikan JSON: `label`, `confidence`, `probabilities`
  - `POST /predict/explain` (opsional) mengembalikan gambar Grad-CAM (base64)
  - Batasi ukuran dan tipe file upload
  - Tambahkan disclaimer di response: "Bukan pengganti diagnosis medis"
- [ ] Uji lewat Swagger UI (`/docs`)
      **Deliverable:** `api/main.py`

**Acceptance Criteria**

- `uvicorn api.main:app --reload` jalan
- Upload gambar valid mengembalikan hasil, file invalid mengembalikan error 400

---

## Fase 9: Dokumentasi dan Penutup

**Tugas**

- [ ] Isi `README.md`: deskripsi, cara install, cara training, cara evaluasi, cara menjalankan API, hasil metrik, keterbatasan
- [ ] Tulis bagian **Keterbatasan dan Etika**: dataset terbatas, belum divalidasi klinis, risiko bias, privasi data pasien
- [ ] Rapikan kode dan pastikan semua script bisa dijalankan dari nol
      **Deliverable:** `README.md` final

**Acceptance Criteria**

- Orang lain bisa menjalankan project hanya dengan mengikuti README

---

## Checklist Akhir

- [ ] Fase 0 sampai 9 selesai
- [ ] Recall setiap kelas tumor sudah dievaluasi
- [ ] Tidak ada data leakage
- [ ] Grad-CAM sudah dicek manual
- [ ] API berjalan
- [ ] README lengkap

## Prompt Siap Pakai per Fase (contoh)

**Fase 2**

> Baca PLAN.md, kerjakan **hanya Fase 2**. Buat `src/dataset.py` dengan PyTorch DataLoader untuk 4 kelas, augmentasi hanya untuk train, split val stratified 15%, dan hitung class weight. Jangan jalankan apa pun sebelum aku review. Setelah selesai, ringkas hasilnya dan berhenti.

**Fase 4**

> Baca PLAN.md, kerjakan **hanya Fase 4**. Buat `src/train.py` dengan 2 tahap training (freeze lalu unfreeze), early stopping, dan simpan model terbaik. Tampilkan kode dulu, jangan jalankan training sebelum aku setuju.

## Catatan Tambahan

- Tanpa GPU, training sebaiknya di Google Colab atau Kaggle Notebook.
- Kalau hasil kurang bagus: coba EfficientNet, perbesar epoch, tambah augmentasi, atau ensemble.
- Opsi pengembangan lanjut: segmentasi tumor (U-Net / BraTS), Vision Transformer, uji di dataset eksternal.
