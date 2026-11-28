"""Konfigurasi utama proyek klasifikasi tumor otak (MRI)."""

from pathlib import Path

# Root direktori proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Path data
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = RAW_DATA_DIR / "Training"
TEST_DIR = RAW_DATA_DIR / "Testing"

# Path output model & laporan
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
REPORTS_DIR = BASE_DIR / "reports"

# Kelas target (4 kelas sesuai dataset)
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
NUM_CLASSES = len(CLASS_NAMES)

# Pengaturan citra & DataLoader
IMAGE_SIZE = 224
BATCH_SIZE = 32
VAL_SPLIT = 0.15
NUM_WORKERS = 2

# Statistik normalisasi ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Hyperparameter training
MODEL_NAME = "resnet50"
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
EPOCHS_STAGE1 = 5
EPOCHS_STAGE2 = 20
EARLY_STOPPING_PATIENCE = 5
SEED = 42
