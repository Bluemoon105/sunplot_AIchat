import requests
import pandas as pd

def fetch_noaa_latest():
    try:
        base = "https://services.swpc.noaa.gov/products/solar-wind"
        mag = requests.get(f"{base}/mag-1-day.json", timeout=10).json()
        plasma = requests.get(f"{base}/plasma-1-day.json", timeout=10).json()

        mag_df = pd.DataFrame(mag[1:], columns=mag[0])
        plasma_df = pd.DataFrame(plasma[1:], columns=plasma[0])
        if mag_df.empty or plasma_df.empty:
            return None

        m = mag_df.iloc[-1]
        p = plasma_df.iloc[-1]

        # FEATURE_ORDER와 동일한 10개 키로 반환
        return {
            "B_mag": float(m.get("bt", 0.0)),
            "By_GSM": float(m.get("by_gsm", 0.0)),
            "Bz_GSM": float(m.get("bz_gsm", 0.0)),
            "V_kms": float(p.get("speed", 0.0)),
            "Density_cc": float(p.get("density", 0.0)),
            "Pressure_nPa": 2.0,       # 기본값
            "Temp_K": 50000.0,         # 기본값
            "F10_7": 150.0,            # 기본값
            "Kp10": 20.0,              # 기본값
            "Dst_nT": -20.0            # 기본값
        }
    except Exception:
        return None

import requests
from datetime import datetime, timedelta

def fetch_noaa_history(days=7):
    """
    최근 N일간 NOAA 태양 흑점 수 데이터를 반환
    예시: [{"date": "2025-10-22", "sunspot": 45}, ...]
    """
    try:
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        url = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"
        res = requests.get(url, timeout=10)
        res.raise_for_status()

        data = res.json()
        result = []
        for row in data[-days:]:
            date_str = row.get("time-tag", "")[:10]
            sunspot = row.get("ssn", None)
            if date_str and sunspot is not None:
                result.append({"date": date_str, "sunspot": sunspot})
        return result

    except Exception as e:
        print("NOAA 데이터 불러오기 실패:", e)
        return None
