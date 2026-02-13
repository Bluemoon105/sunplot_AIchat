# services/hybrid_service.py
from llm.client import get_llm
from predictors.sunspot_predictor import predict_next_day, order_features
from utils.data_loader import fetch_latest_solar_data

def classify_intent(question: str, llm) -> str:
    """
    Gemini에게 질문의 의도를 분류하도록 요청
    """
    prompt = f"""
    다음 문장이 사용자의 질문입니다:
    "{question}"

    아래 중 하나로만 답하세요:
    - predict : 내일 또는 미래 흑점 수 예측 요청일 때
    - explain : 태양활동, 흑점 원리 등 과학적 설명일 때
    - other   : 일반 대화 또는 모호한 질문
    """
    result = llm.invoke(prompt).content.strip().lower()
    if "predict" in result:
        return "predict"
    elif "explain" in result:
        return "explain"
    return "other"


def run_prediction(llm):
    """
    NOAA API에서 실시간 데이터 받아 GRU 모델로 예측
    """
    data = fetch_latest_solar_data()
    features = [data[k] for k in order_features(data)]
    y_pred = predict_next_day(features)

    explain_prompt = f"""
    NOAA 실시간 데이터를 기반으로 GRU 모델이 예측한 내일 흑점 수는 약 {y_pred:.2f} 입니다.
    아래 데이터를 참고하여 활동 수준을 과학적으로 해설해 주세요:
    {data}
    """
    return llm.invoke(explain_prompt).content


def run_general_answer(llm, question: str):
    """
    일반 질문은 Gemini가 자체 추론으로 답변
    """
    prompt = f"사용자의 질문: {question}\n태양, 흑점, 우주물리 지식을 바탕으로 쉽고 과학적으로 설명해 주세요."
    return llm.invoke(prompt).content


def chat_with_sunspot_system(user_input: str):
    """
    전체 하이브리드 시스템
    """
    llm = get_llm()
    intent = classify_intent(user_input, llm)

    if intent == "predict":
        return run_prediction(llm)
    elif intent == "explain":
        return run_general_answer(llm, user_input)
    else:
        return "질문이 명확하지 않아요. 흑점 예측이나 태양활동에 대해 물어보실 수 있어요."
