"""
Semantic search (tuỳ chọn): embed mô tả món bằng AITeamVN/Vietnamese_Embedding,
lưu vào Qdrant local, tìm theo ý nghĩa câu hỏi. Đây là luồng đã chạy trong notebook cũ.

Cần cài thêm: `uv sync --extra semantic` (model ~2GB, tải lần đầu từ Hugging Face).
Index được tạo tự động lần đầu dùng, hoặc chạy trước: `uv run python scripts/build_semantic_index.py`.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from botbuddy.config import SemanticSettings
from botbuddy.search.base import SearchHit, passes_filters
from botbuddy.search.scorer import ProductScorer
from botbuddy.store import DataStore

logger = logging.getLogger(__name__)


def dish_document(dish: dict[str, Any]) -> str:
    """Ghép các trường của món thành một đoạn văn giàu ngữ nghĩa để embed."""
    parts = [
        f"Tên món: {dish['name']}",
        f"Danh mục: {dish.get('category', '')}",
        f"Mô tả: {dish.get('description', '')}",
    ]
    if dish.get("ingredients"):
        parts.append(f"Nguyên liệu: {', '.join(dish['ingredients'])}")
    if dish.get("tags"):
        parts.append(f"Đặc điểm: {', '.join(dish['tags'])}")
    if dish.get("available_time"):
        parts.append(f"Phục vụ: {dish['available_time']}")
    return "\n".join(parts)


class SemanticMenuSearch:
    def __init__(self, store: DataStore, cfg: SemanticSettings, qdrant_path: Path) -> None:
        self._store = store
        self._cfg = cfg
        logger.info("Đang tải embedding model %s ...", cfg.embedding_model)
        self._model = SentenceTransformer(cfg.embedding_model)
        self._dim = self._model.get_sentence_embedding_dimension()
        qdrant_path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(qdrant_path))
        if not self._client.collection_exists(cfg.collection_name):
            self.build_index()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    def build_index(self) -> None:
        """Xoá và tạo lại index cho toàn bộ menu các quán."""
        name = self._cfg.collection_name
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
        self._client.create_collection(name, vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE))

        scorer = ProductScorer(self._cfg.quality_threshold)
        for restaurant in self._store.list_restaurants():
            rid = restaurant["id"]
            report = scorer.score_products(self._store.get_menu(rid))
            dishes = [s.product for s in report.passed]
            logger.info("[%s] %s", rid, report.summary())
            if not dishes:
                continue
            vectors = self._embed([dish_document(d) for d in dishes])
            self._client.upsert(name, points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{rid}::{d['id']}")),
                    vector=v,
                    payload={"restaurant_id": rid, "dish_id": d["id"]},
                )
                for d, v in zip(dishes, vectors)
            ])

    def search(
        self,
        restaurant_id: str,
        query: str,
        *,
        top_k: int = 5,
        category: str | None = None,
        max_price: int | None = None,
    ) -> list[SearchHit]:
        result = self._client.query_points(
            self._cfg.collection_name,
            query=self._embed([query])[0],
            query_filter=Filter(must=[FieldCondition(key="restaurant_id", match=MatchValue(value=restaurant_id))]),
            limit=top_k * 3,  # lấy dư rồi lọc theo danh mục / giá
        )
        hits: list[SearchHit] = []
        for point in result.points:
            dish = self._store.get_dish(restaurant_id, point.payload["dish_id"])
            if dish and passes_filters(dish, category, max_price):
                hits.append(SearchHit(dish, round(point.score, 4)))
        return hits[:top_k]
