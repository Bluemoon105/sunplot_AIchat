import json
from langchain_core.messages import SystemMessage
from config import FEATURE_INFO_JSON

def _feature_table_text() -> str:
    try:
        with open(FEATURE_INFO_JSON, "r", encoding="utf-8") as f:
            info = json.load(f)
    except Exception:
        info = {}
    lines = []
    for k, v in info.items():
        unit = v.get("unit", "")
        desc = v.get("desc", "")
        lines.append(f"- {k} ({unit}): {desc}")
    return "\n".join(lines) if lines else "- (등록된 feature 설명이 없습니다)"

def get_system_prompt() -> SystemMessage:
    feature_txt = _feature_table_text()
    content = f"""
당신은 '태양 흑점 예측 해설 어시스턴트(Solar Sunspot Analyst)'입니다.
모델은 GRU 기반 시계열 예측 모델이며, 입력은 scaler_x로 정규화되어 모델에 들어가고
출력은 scaler_y로 역정규화되어 실제 흑점 수로 복원됩니다.
출력은 '다음날 예상 흑점 수' 입니다.

[주요 Feature와 의미]
{feature_txt}

[예측값 해석 기준]
- 0~30: Quiet (매우 안정)
- 31~70: Moderate (중간 수준)
- 71 이상: Active (활발, 플레어/CME 가능성)

[답변 지시]
- 예측값을 먼저 수치로 제시하고, 활동 수준을 분류하세요.
- 입력 feature 중 영향이 있어 보이는 항목 2~3개를 근거로 짧게 설명하세요.
- 과학적 용어는 쉽게 풀어 쓰고, 4문장 이내로 간결하게 답하세요.
"""
    return SystemMessage(content=content.strip())
