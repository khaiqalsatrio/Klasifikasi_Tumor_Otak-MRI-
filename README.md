# Klasifikasi Tumor Otak (MRI) — ResNet50, Grad-CAM, FastAPI & Streamlit

Proyek *deep learning* untuk klasifikasi citra MRI otak ke dalam **4 kelas** (`glioma`, `meningioma`, `pituitary`, `notumor`) menggunakan PyTorch (*transfer learning* **ResNet50** / **EfficientNet-B0**), dilengkapi visualisasi **Grad-CAM**, REST API (**FastAPI**), dan antarmuka web (**Streamlit**).

> **Disclaimer Medis:** Model dan aplikasi ini adalah alat bantu riset serta edukasi, **bukan pengganti diagnosis medis** oleh dokter spesialis neurologi atau radiologi.

---

## Struktur Proyek

```text
prediksi_kanker_otak_model/
├── api/
│   └── main.py              # Backend REST API (FastAPI)
├── data/
│   ├── raw/                 # Dataset mentah (Training/ & Testing/)
│   └── processed/
├── models/
│   └── best_model.pth       # Checkpoint model terbaik hasil training
├── notebooks/
│   └── 01_eda.ipynb         # Exploratory Data Analysis (EDA)
├── reports/
│   ├── history.csv          # Log loss & accuracy per epoch
│   ├── training_curves.png  # Kurva loss & accuracy
│   ├── metrics.json         # Metrik evaluasi test set
│   ├── confusion_matrix.png # Confusion matrix test set
│   ├── roc_curve.png        # Kurva ROC one-vs-rest
│   ├── misclassified.csv    # Daftar sampel salah prediksi
│   └── gradcam/             # Sampel visualisasi Grad-CAM benar & salah
├── src/
│   ├── config.py            # Konfigurasi path, kelas, dan hyperparameter
│   ├── dataset.py           # Dataset, augmentasi, stratified split, class weight
│   ├── model.py             # Arsitektur ResNet50 & EfficientNet-B0
│   ├── train.py             # Training 2 tahap + early stopping
│   ├── evaluate.py          # Evaluasi lengkap di test set
│   ├── gradcam.py           # Generator heatmap Grad-CAM
│   └── predict.py           # Inference satu gambar (CLI & modul)
├── app.py                   # Frontend web (Streamlit)
├── requirements.txt
└── README.md
```

---

## Cara Install & Persiapan Dataset

### 1. Install Dependensi
Pastikan menggunakan **Python 3.10+**, lalu install seluruh library:

```powershell
pip install -r requirements.txt
```

### 2. Unduh Dataset
Dataset berasal dari Kaggle: `masoudnickparvar/brain-tumor-mri-dataset` (7.200 citra MRI: 5.600 Training, 1.600 Testing).

Unduh dan ekstrak ke `data/raw/` (pastikan `kaggle.json` sudah ada di `C:\Users\<USER>\.kaggle\kaggle.json`, atau unduh manual `.zip` dari Kaggle lalu ekstrak):

```powershell
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/raw --unzip
```

Pastikan di dalam `data/raw/` terdapat folder `Training/` dan `Testing/` yang masing-masing berisi 4 folder kelas: `glioma`, `meningioma`, `notumor`, `pituitary`.

---

## Cara Menjalankan Pipeline (Dari Nol)

### 1. Exploratory Data Analysis (Opsional)
Buka dan jalankan semua sel di [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) untuk melihat distribusi kelas, ukuran gambar, pemeriksaan file korup, serta deteksi duplikat.

### 2. Training Model
Menjalankan training 2 tahap (Tahap 1: *freeze backbone* 5 epoch `lr=1e-3`; Tahap 2: *unfreeze* hingga 20 epoch `lr=1e-4` dengan *early stopping* `patience=5`):

```powershell
python -m src.train
```

Untuk menggunakan arsitektur yang lebih ringan di CPU (`EfficientNet-B0`):

```powershell
python -m src.train --model efficientnet_b0
```

Output tersimpan di `models/best_model.pth`, `reports/history.csv`, dan `reports/training_curves.png`.

### 3. Evaluasi pada Test Set
```powershell
python -m src.evaluate
```

Menghasilkan `reports/metrics.json`, `reports/confusion_matrix.png`, `reports/roc_curve.png`, dan `reports/misclassified.csv`.

### 4. Visualisasi Explainability (Grad-CAM)
```powershell
python -m src.gradcam
```

Menyimpan hingga 3 contoh benar dan 3 contoh salah per kelas ke `reports/gradcam/`.

### 5. Prediksi Satu Gambar (CLI)
```powershell
python -m src.predict data/raw/Testing/glioma/Te-gl_1.jpg
```

### 6. Menjalankan Frontend Web (Streamlit)
```powershell
streamlit run app.py
```

### 7. Menjalankan Backend REST API (FastAPI)
```powershell
uvicorn api.main:app --reload
```

Akses dokumentasi interaktif Swagger UI di `http://127.0.0.1:8000/docs`. Endpoint yang tersedia:
- `GET /health` — cek status layanan dan ketersediaan model
- `POST /predict` — unggah citra MRI, mengembalikan `label`, `confidence`, `probabilities`, dan `disclaimer`
- `POST /predict/explain` — mengembalikan hasil prediksi beserta `gradcam_base64`

---

## Hasil Metrik Evaluasi (ResNet50 — Test Set)

Evaluasi dilakukan pada **1.600 citra** (`400` per kelas) yang tidak pernah digunakan saat training maupun tuning:

- **Test Accuracy:** `95.50%` (`72` salah prediksi dari `1.600`)
- **Macro ROC-AUC (One-vs-Rest):** `0.9901`

| Kelas | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| --- | --- | --- | --- | --- | --- |
| **glioma** | 1.0000 | 0.8350 | 0.9101 | 0.9656 | 400 |
| **meningioma** | 0.9294 | 0.9875 | 0.9576 | 0.9966 | 400 |
| **pituitary** | 0.9876 | 0.9975 | 0.9925 | 1.0000 | 400 |
| **notumor** | 0.9153 | 1.0000 | 0.9558 | 0.9982 | 400 |

### Ringkasan Analisis Error & Grad-CAM
- Sebagian besar kesalahan (`66` dari `72` sampel) terjadi pada kelas `glioma` (`36` terprediksi `notumor`, `29` terprediksi `meningioma`, `1` terprediksi `pituitary`).
- Pemeriksaan Grad-CAM menunjukkan bahwa pada prediksi benar, aktivasi model berfokus tepat pada massa tumor, sedangkan pada sampel `glioma` yang salah, perhatian model bergeser ke area tepi gambar/tengkorak sehingga lesi tidak tertangkap optimal.

---

## Catatan Risiko Data Leakage

- Dataset Kaggle (`masoudnickparvar/brain-tumor-mri-dataset`) **tidak menyertakan ID pasien** (*patient ID*).
- Pada EDA ditemukan 187 file duplikat identik (hash MD5 sama) di dalam masing-masing split, namun **0 duplikat lintas Train–Test**.
- Di `src/dataset.py`, file dengan hash MD5 identik disaring terlebih dahulu sebelum *stratified split* 85%/15% (`train`/`val`) sehingga tidak ada gambar identik yang masuk ke `train` dan `val` sekaligus. Meski demikian, beberapa irisan (*slice*) berbeda dari pasien yang sama masih mungkin tersebar antar *split* karena ketiadaan ID pasien.

---

## Keterbatasan dan Etika

1. **Belum Divalidasi Klinis**: Model hanya dievaluasi pada dataset publik Kaggle dan belum melalui uji validasi klinis prospektif di lingkungan rumah sakit.
2. **Keterbatasan Dataset & Risiko Bias**: Citra berasal dari kompilasi dataset publik dengan variasi resolusi (`150–1375` px) dan mode warna (`RGB`, grayscale `L`, `RGBA`). Performa dapat menurun pada citra dari perangkat MRI, sekuens, atau protokol rumah sakit yang berbeda (*domain shift*).
3. **Bukan Pengganti Tenaga Medis**: Hasil prediksi hanya boleh digunakan sebagai alat bantu riset/pembelajaran. Keputusan diagnosis dan terapi pasien harus selalu dilakukan oleh dokter spesialis.
4. **Privasi Data Pasien**: Apabila aplikasi diuji dengan citra medis nyata, pastikan seluruh data pasien telah melalui proses anonimisasi (menghapus nama, tanggal lahir, nomor rekam medis, atau metadata DICOM) sebelum diunggah atau diproses.
