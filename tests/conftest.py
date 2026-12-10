from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from botbuddy.config import Settings
from botbuddy.store import DataStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class ScriptedChatModel(BaseChatModel):
    """Model giả lập: trả lần lượt các AIMessage định sẵn, dùng để test graph mà không cần Gemini."""

    responses: list[AIMessage]
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        msg = self.responses.pop(0) if self.responses else AIMessage("(hết kịch bản)")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def tool_call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(DATA_DIR, target, ignore=shutil.ignore_patterns(".qdrant"))
    return target


@pytest.fixture
def store(data_dir: Path) -> DataStore:
    return DataStore(data_dir)


@pytest.fixture
def settings(data_dir: Path) -> Settings:
    s = Settings()
    s.data.dir = str(data_dir)
    return s
