from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()  # .env 로드

BASE_DIR = Path(__file__).parent

# 모델/스케일러 경로
MODEL_DIR = BASE_DIR / "models"
GRU_MODEL_PATH = MODEL_DIR / "gru_model.keras"
SCALER_X_PATH  = MODEL_DIR / "scaler_x.pkl"
SCALER_Y_PATH  = MODEL_DIR / "scaler_y.pkl"
FEATURE_INFO_JSON = MODEL_DIR / "feature_info.json"

# Gemini API 설정
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # <-- 여기 새로 추가
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# 입력 피처 순서 (predictor에서 사용)
FEATURE_ORDER = [
    "B_mag",
    "By_GSM",
    "Bz_GSM",
    "V_kms",
    "Density_cc",
    "Pressure_nPa",
    "Temp_K",
    "F10_7",
    "Kp10",
    "Dst_nT"
]
