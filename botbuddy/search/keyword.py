"""
Keyword search: chấm điểm từng món theo số từ khoá khớp ở tên, tag, danh mục,
nguyên liệu và mô tả. So khớp không dấu, có ưu tiên khi khớp cả dấu
(để "gà" không bị nhầm hoàn toàn với "ga").

Không cần model hay database nên chạy được ngay. Gemini tự rút từ khoá
từ câu nói của khách trước khi gọi tool nên cách này đủ tốt với menu nhỏ.
"""

from __future__ import annotations

from typing import Any

from botbuddy.search.base import SearchHit, passes_filters
from botbuddy.store import DataStore
from botbuddy.text import fold, tokens

# Từ không mang nghĩa tìm kiếm
_STOPWORDS = {
    "toi", "minh", "em", "anh", "chi", "ban", "muon", "can", "tim", "cho", "xin", "goi", "y",
    "mon", "do", "gi", "nao", "co", "khong", "la", "va", "voi", "mot", "chut", "hoi",
    "an", "uong", "thu", "nhe", "a", "di", "duoc", "nay", "kia", "nhung", "cac", "nhieu",
    "the", "thi", "loai", "kieu", "dang", "ve", "quan", "menu",
}

# Mở rộng từ khoá đơn giản
_SYNONYMS = {
    "nhau": ["bia", "co con", "mon nham"],
    "ruou": ["co con", "soju"],
    "bia": ["co con"],
    "giai nhiet": ["lanh", "thanh mat"],
    "mat": ["lanh", "thanh mat"],
    "tre": ["tre em"],
    "chay": ["chay"],
    "trang mieng": ["trang mieng", "kem", "che", "banh"],
    "cafe": ["ca phe"],
    "coffee": ["ca phe"],
    "hai san": ["hai san", "tom", "muc"],
    "bo": ["bo"],
    "heo": ["heo"],
    "ga": ["ga"],
}

_FIELD_WEIGHTS = {"name": 3.0, "tags": 2.5, "category": 2.0, "ingredients": 1.5, "description": 1.0}


def _fields(dish: dict[str, Any]) -> dict[str, str]:
    return {
        "name": dish.get("name", ""),
        "tags": " | ".join(dish.get("tags", [])),
        "category": dish.get("category", ""),
        "ingredients": " | ".join(dish.get("ingredients", [])),
        "description": dish.get("description", ""),
    }


def _contains_phrase(haystack_tokens: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return any(haystack_tokens[i:i + n] == phrase for i in range(len(haystack_tokens) - n + 1))


class KeywordMenuSearch:
    def __init__(self, store: DataStore) -> None:
        self._store = store

    @staticmethod
    def _query_terms(query: str) -> list[list[str]]:
        all_words = tokens(query)
        words = [w for w in all_words if w not in _STOPWORDS]
        terms: list[list[str]] = [[w] for w in words if w != "it"]
        # Thêm cụm 2 từ để khớp "ca phe", "hai san", "khong cay", "it ngot"...
        terms += [
            [a, b] for a, b in zip(all_words, all_words[1:])
            if not (a in _STOPWORDS and b in _STOPWORDS) and a != b
        ]
        folded_query = " ".join(words)
        for key, extra in _SYNONYMS.items():
            if f" {key} " in f" {folded_query} ":
                terms += [e.split() for e in extra]
        # Bỏ trùng, giữ thứ tự
        seen, unique = set(), []
        for t in terms:
            if tuple(t) not in seen:
                seen.add(tuple(t))
                unique.append(t)
        return unique

    def search(
        self,
        restaurant_id: str,
        query: str,
        *,
        top_k: int = 5,
        category: str | None = None,
        max_price: int | None = None,
    ) -> list[SearchHit]:
        menu = [d for d in self._store.get_menu(restaurant_id) if passes_filters(d, category, max_price)]
        terms = self._query_terms(query)
        raw_query = query.lower()

        if not terms:
            # Không có từ khoá (vd: chỉ lọc theo danh mục/giá): trả về các món theo bộ lọc
            return [SearchHit(d, 0.0) for d in menu[:top_k]]

        negated = "khong cay" in fold(query)  # "không cay" là yêu cầu loại món cay
        hits: list[SearchHit] = []
        for dish in menu:
            fields = _fields(dish)
            score = 0.0
            for field, text in fields.items():
                field_tokens = tokens(text)
                for term in terms:
                    if _contains_phrase(field_tokens, term):
                        weight = _FIELD_WEIGHTS[field] * len(term)
                        # Thưởng thêm nếu khớp cả dấu với câu hỏi gốc
                        if len(term) == 1 and any(
                            w in raw_query and fold(w) == term[0] for w in text.lower().split()
                        ):
                            weight *= 1.3
                        score += weight
            if negated and "Cay" in dish.get("tags", []):
                score -= 5
            if score > 0:
                if not dish.get("is_available", True):
                    score *= 0.5  # vẫn hiện nhưng xếp sau, tool sẽ ghi rõ "tạm hết"
                hits.append(SearchHit(dish, round(score, 2)))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
