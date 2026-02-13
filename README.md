## app.py 
- gradio UI 실행 파일

## config.py
- 모델 경로, Gemini API 설정, 예측 모델 feature 순서
- 경로 및 환경 변수 관리

## models
- 학습된 모델 및 스케일러 저장 폴더

## predictors/sunspot_predictor.py
- 실제 예측 로직 담당
- GRU 모델과 스케일러 로드

## LLM
- client.py
  - LLM 연결 설정
- prompt.py
  - LLM에 전달할 기본 system prompt 정의
- chain.py
  - LangChain 기반 체인 로직 정의

## Utils
- data_loader.py
  - NOAA API에서 실시간 태양풍/자기장 데이터를 불러옴
  - 최근 7개월 간의 흑점 수 데이터를 불러옴
- preprocessing.py 
  - 전처리 (Nan을 0으로 바꿔줌)

## services
- analyzer.py
  - 프롬프트(단어 감지-흑점 수 예측, 그 외에는 챗봇 기능)
  - LLM과 GRU 예측을 통합하는 메인 분석 모듈
- hybrid_service.py
  - 하이브리드 의도 분류 + 실행 중심
  - "predict", "explain", "other"로 구분
  - "predict" NOAA DATA + GRU Predict, "explain" LLM 과학적 설명, "other" 일반 대화 또는 안내 메시지

# 전체 동작 흐름 요약

1. 사용자 질문 
2. app.py(Gradio UI)
3. services/analyzer.py or hybrid_service.py
4.  ├── predict_next_day() → GRU 모델 예측
    ├── fetch_latest_solar_data() → NOAA API 실시간 데이터
    └── get_llm() → Gemini 호출 + 해설 생성
5. 결과 + 시각화 그래프 출력

```
project
├─ .env
├─ app.py
├─ config.py
├─ llm
│  ├─ chain.py
│  ├─ client.py
│  ├─ prompt.py
├─ models
│  ├─ feature_info.json
│  ├─ gru_model.keras
│  ├─ scaler_x.pkl
│  └─ scaler_y.pkl
├─ predictors
│  ├─ sunspot_predictor.py
├─ README.md
├─ services
│  ├─ analyzer.py
│  ├─ hybrid_service.py
└─ utils
   ├─ data_loader.py
   └─ preprocessing.py
