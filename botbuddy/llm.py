"""Tạo chat model Gemini qua LangChain (langchain-google-genai)."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from botbuddy.config import Settings


class MissingApiKeyError(RuntimeError):
    pass


def create_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    if not settings.google_api_key:
        raise MissingApiKeyError(
            "Chưa có GOOGLE_API_KEY. Tạo file .env (xem .env.example) rồi chạy "
            "`uv run python scripts/check_gemini.py` để kiểm tra key."
        )
    cfg = settings.llm
    kwargs: dict = {
        "model": cfg.model,
        "api_key": settings.google_api_key,
        "max_retries": cfg.max_retries,
    }
    if cfg.temperature is not None:
        kwargs["temperature"] = cfg.temperature
    if cfg.max_output_tokens:
        kwargs["max_output_tokens"] = cfg.max_output_tokens
    if cfg.timeout:
        kwargs["timeout"] = cfg.timeout
    return ChatGoogleGenerativeAI(**kwargs)
