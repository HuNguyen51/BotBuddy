"""
Cấu hình của botbuddy.

Thứ tự ưu tiên (cao xuống thấp):
1. Biến môi trường / file `.env` ở thư mục gốc
2. `configs/config.yaml`
3. Giá trị mặc định trong file này
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class LLMSettings(BaseModel):
    model: str = "gemini-3.5-flash-lite"
    temperature: float | None = None
    max_output_tokens: int | None = 2048
    timeout: float | None = 60
    max_retries: int = 2


class AgentSettings(BaseModel):
    recursion_limit: int = 25
    max_history_messages: int = 30


class SearchSettings(BaseModel):
    mode: Literal["keyword", "semantic"] = "keyword"
    top_k: int = 5


class SemanticSettings(BaseModel):
    embedding_model: str = "AITeamVN/Vietnamese_Embedding"
    qdrant_path: str = "data/.qdrant"
    collection_name: str = "botbuddy_menu"
    quality_threshold: int = 60


class DataSettings(BaseModel):
    dir: str = "data"


class LoggingSettings(BaseModel):
    level: str = "INFO"


class Settings(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    semantic: SemanticSettings = Field(default_factory=SemanticSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    google_api_key: str = ""

    def resolve_path(self, path: str) -> Path:
        """Đường dẫn tương đối trong config được tính từ thư mục gốc dự án."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def data_dir(self) -> Path:
        return self.resolve_path(self.data.dir)


def load_settings(config_path: Path | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    path = config_path or CONFIG_PATH
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    settings = Settings(**raw)

    # Ghi đè từ biến môi trường
    settings.google_api_key = (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    ).strip()
    if os.getenv("GEMINI_MODEL"):
        settings.llm.model = os.environ["GEMINI_MODEL"].strip()
    if os.getenv("BOTBUDDY_SEARCH_MODE"):
        settings.search.mode = os.environ["BOTBUDDY_SEARCH_MODE"].strip()  # type: ignore[assignment]
    if os.getenv("BOTBUDDY_DATA_DIR"):
        settings.data.dir = os.environ["BOTBUDDY_DATA_DIR"].strip()

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
