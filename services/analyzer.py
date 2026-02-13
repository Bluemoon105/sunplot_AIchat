from langchain_core.messages import HumanMessage, SystemMessage
from llm.client import get_llm
from llm.prompt import get_system_prompt   # (예측 해설용 시스템 프롬프트)
from predictors.sunspot_predictor import order_features, predict_next_day
from utils.data_loader import fetch_noaa_latest
from config import FEATURE_INFO_JSON
import json


GENERAL_SYSTEM_PROMPT = """\
너는 친절한 과학/우주/일반 상식 챗봇이야.
질문이 오면 한국어로 간결하고 정확하게 답해줘.
모르면 모른다고 말하고, 가능한 경우 관련 배경지식도 짧게 덧붙여줘.
"""


def load_feature_info():
    """feature_info.json 파일 로드"""
    try:
        with open(FEATURE_INFO_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def analyze_and_explain(user_text: str) -> str:
    try:
        llm = get_llm()
        text_lower = (user_text or "").lower()
        feature_info = load_feature_info()

        # 1) "변수/feature" 관련 질문
        if any(k in text_lower for k in ["feature", "변수", "입력값", "입력 변수", "사용된 변수"]):
            # 특정 feature 이름을 포함한 질문인지 확인
            matched = [f for f in feature_info if f.lower() in text_lower]
            if matched:
                f_name = matched[0]
                desc = feature_info[f_name].get("desc", "설명이 등록되어 있지 않습니다.")
                unit = feature_info[f_name].get("unit", "")
                return f"**{f_name}** ({unit}) — {desc}"
            else:
                desc_list = [f"- **{k}** ({v.get('unit', '')}): {v.get('desc', '')}" for k, v in feature_info.items()]
                return "모델 예측에 사용된 주요 입력 변수는 다음과 같습니다:\n\n" + "\n".join(desc_list)

        # 2) 예측 모드: “내일 흑점” 관련 키워드 감지
        predict_keywords = ["내일 흑점", "흑점 수 예측", "흑점 예측"]
        if any(k in text_lower for k in predict_keywords):
            values = fetch_noaa_latest()
            if not values:
                return "NOAA 실시간 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."

            ordered = order_features(values)
            y_pred = predict_next_day(ordered)
            pretty_inputs = ", ".join([f"{k}={v:.2f}" for k, v in values.items()])

            system_msg = get_system_prompt()
            user_msg = HumanMessage(content=(
                f"NOAA 실시간 데이터 기반:\n{pretty_inputs}\n\n"
                f"GRU 모델 예측: 다음날 흑점 수 ≈ {y_pred:.2f}\n"
                "이 데이터를 기반으로 태양 활동 수준을 4문장 이내로 설명해줘."
            ))
            resp = llm.invoke([system_msg, user_msg])
            return str(resp.content)

        # 3) 일반 챗봇 모드
        system_msg = SystemMessage(content=GENERAL_SYSTEM_PROMPT)
        user_msg = HumanMessage(content=user_text)
        resp = llm.invoke([system_msg, user_msg])
        return str(resp.content)

    except Exception as e:
        return f"예측 중 오류 발생: {e}"
