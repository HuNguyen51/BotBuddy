"""
ProductScorer: chấm điểm chất lượng dữ liệu một món (0-100).

Dùng khi index semantic: món thiếu thông tin (dưới ngưỡng) sẽ không được đưa
vào kho tìm kiếm, theo nguyên tắc "thà không gợi ý còn hơn tư vấn sai".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

_RULES: list[tuple[str, int, Callable[[Any], bool]]] = [
    ("name", 20, lambda v: isinstance(v, str) and len(v.strip()) >= 2),
    ("description", 25, lambda v: isinstance(v, str) and len(v.strip()) >= 20),
    ("price", 15, lambda v: isinstance(v, (int, float)) and v > 0),
    ("category", 10, lambda v: isinstance(v, str) and len(v.strip()) > 0),
    ("ingredients", 12, lambda v: isinstance(v, list) and len(v) >= 1),
    ("available_time", 8, lambda v: isinstance(v, str) and len(v.strip()) > 0),
    ("tags", 6, lambda v: isinstance(v, list) and len(v) >= 1),
    ("best_paired_with", 4, lambda v: isinstance(v, list) and len(v) >= 1),
]


@dataclass
class ScoredProduct:
    product: dict[str, Any]
    score: int
    passed: bool
    missing_fields: list[str]


@dataclass
class ScoringReport:
    total: int
    threshold: int
    passed: list[ScoredProduct] = field(default_factory=list)
    failed: list[ScoredProduct] = field(default_factory=list)

    def summary(self) -> str:
        return f"{len(self.passed)}/{self.total} món đủ chất lượng để AI tư vấn."


class ProductScorer:
    def __init__(self, threshold: int = 60) -> None:
        self.threshold = threshold

    def score_product(self, product: dict[str, Any]) -> ScoredProduct:
        score, missing = 0, []
        for name, weight, check in _RULES:
            value = product.get(name)
            if value is not None and check(value):
                score += weight
            else:
                missing.append(name)
        return ScoredProduct(product, score, score >= self.threshold, missing)

    def score_products(self, products: list[dict[str, Any]]) -> ScoringReport:
        report = ScoringReport(total=len(products), threshold=self.threshold)
        for p in products:
            scored = self.score_product(p)
            (report.passed if scored.passed else report.failed).append(scored)
        return report
