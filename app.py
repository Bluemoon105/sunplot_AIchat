import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta

from services.analyzer import analyze_and_explain
from utils.data_loader import fetch_noaa_latest, fetch_noaa_history


# NOAA 최근 7일 흑점 수 시계열 그래프
def generate_static_plot():
    history = fetch_noaa_history(days=7)  # 최근 7일치 실데이터 불러오기
    if not history:
        plt.figure(figsize=(6,3))
        plt.text(0.5, 0.5, " NOAA DATA LOAD FAIL", ha="center", va="center")
        plt.axis("off")
        return plt.gcf()

    dates = [h["date"] for h in history]
    sunspots = [h["sunspot"] for h in history]

    plt.figure(figsize=(6, 3))
    plt.plot(dates, sunspots, marker="o", color="orange", label="Observed Sunspots")
    plt.title(" Number of sunspots in the last 7 Months (NOAA)")
    plt.xlabel("Month")
    plt.ylabel("Number of Sunspots")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt.gcf()


# 채팅 응답 (예측 + 해설)
def chat_fn(message, history):
    try:
        response_text = analyze_and_explain(message)
        history.append((message, response_text))
        return history, ""
    except Exception as e:
        return f"오류 발생: {e}"

# Gradio UI
with gr.Blocks(theme="soft") as demo:
    gr.Markdown("## 🌞 태양 흑점 예측 시스템 (GRU + LLM + NOAA)")

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="대화창", height=450)
            msg_box = gr.Textbox(label="메시지 입력", placeholder="예: 내일 흑점 수 예측해줘")
            msg_box.submit(chat_fn, [msg_box, chatbot], [chatbot, msg_box])

        with gr.Column(scale=1):
            gr.Plot(generate_static_plot(), label="최근 7일 NOAA 흑점 수", show_label=False)

if __name__ == "__main__":
    demo.launch()
