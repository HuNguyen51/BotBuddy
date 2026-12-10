"""Tìm món trong menu: keyword (mặc định, không cần tải model) hoặc semantic (embedding + Qdrant)."""

from __future__ import annotations

import logging

from botbuddy.config import Settings
from botbuddy.search.base import MenuSearch, SearchHit
from botbuddy.search.keyword import KeywordMenuSearch
from botbuddy.store import DataStore

logger = logging.getLogger(__name__)

__all__ = ["MenuSearch", "SearchHit", "KeywordMenuSearch", "create_menu_search"]


def create_menu_search(settings: Settings, store: DataStore) -> MenuSearch:
    """Tạo bộ tìm kiếm theo `search.mode`. Semantic lỗi (chưa cài thư viện) thì quay về keyword."""
    if settings.search.mode == "semantic":
        try:
            from botbuddy.search.semantic import SemanticMenuSearch

            return SemanticMenuSearch(store, settings.semantic, settings.resolve_path(settings.semantic.qdrant_path))
        except ImportError as e:
            logger.warning(
                "Không dùng được semantic search (%s). Cài bằng `uv sync --extra semantic`. "
                "Tạm dùng keyword search.", e,
            )
    return KeywordMenuSearch(store)
