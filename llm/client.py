# llm/client.py
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, LLM_TEMPERATURE

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=LLM_TEMPERATURE,
        google_api_key=GOOGLE_API_KEY
    )
