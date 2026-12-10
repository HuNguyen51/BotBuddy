from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class SearchHit:
    dish: dict[str, Any]
    score: float


class MenuSearch(Protocol):
    def search(
        self,
        restaurant_id: str,
        query: str,
        *,
        top_k: int = 5,
        category: str | None = None,
        max_price: int | None = None,
    ) -> list[SearchHit]: ...


def passes_filters(dish: dict[str, Any], category: str | None, max_price: int | None) -> bool:
    from botbuddy.text import fold

    if category and fold(category) not in fold(dish.get("category", "")):
        return False
    if max_price is not None and dish.get("price", 0) > max_price:
        return False
    return True
