import re
import numpy as np
import tensorflow as tf
import joblib
from config import GRU_MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH, FEATURE_ORDER

# 모델 & 스케일러 로드
GRU_MODEL = tf.keras.models.load_model(str(GRU_MODEL_PATH))
SCALER_X = joblib.load(str(SCALER_X_PATH))
SCALER_Y = joblib.load(str(SCALER_Y_PATH))

# 사용자가 문장으로 입력한 피처 텍스트를 숫자 딕셔너리로 변환
def parse_feature_text_to_dict(text: str) -> dict:
    lowered = text.lower()
    values = {}

    # 매칭 규칙 정의 (자연어 → feature명)
    alias = {
        "solar_flux": ["flux", "f10", "f10.7", "f107", "radio"],
        "kp_index": ["kp", "k-index", "k index"],
        "proton_density": ["density", "밀도", "n_p", "np"],
        "solar_speed": ["speed", "velocity", "v_sw", "vsw", "속도"],
        "bt": ["bt", "btotal", "b_t", "자기장", "bmag"],
        "bz_gsm": ["bz", "bz_gsm", "bzgsm"]
    }

    # 패턴: 숫자 추출
    for key, words in alias.items():
        for w in words:
            match = re.search(rf"{w}\s*[:=]?\s*(-?\d+\.?\d*)", lowered)
            if match:
                values[key] = float(match.group(1))

    # 숫자만 쭉 나열된 경우 처리 (fallback)
    if not values:
        nums = re.findall(r"(-?\d+\.?\d*)", lowered)
        if len(nums) >= len(FEATURE_ORDER):
            for i, key in enumerate(FEATURE_ORDER):
                values[key] = float(nums[i])

    return values

# feature 순서 맞추기
def order_features(values: dict) -> list:
    # FEATURE_ORDER 기준으로 feature 정렬
    return [values.get(k, 0.0) for k in FEATURE_ORDER]


# 예측 함수
def predict_next_day(features_list):
    """
    GRU 모델은 (batch, 60, 10)을 입력으로 기대하므로,
    1일치 데이터를 60번 반복해 시계열 형태로 맞춘다.
    """
    import numpy as np
    x = np.array([features_list], dtype=np.float32)  # (1, 10)

    # 스케일링 (1, 10)
    x_scaled = SCALER_X.transform(x)

    # GRU 입력 형태로 변환 (1, 60, 10)
    x_seq = np.repeat(x_scaled[:, np.newaxis, :], 60, axis=1)

    # 예측 수행
    y_scaled = GRU_MODEL.predict(x_seq, verbose=0)
    y = SCALER_Y.inverse_transform(y_scaled)
    return float(y[0][0])
