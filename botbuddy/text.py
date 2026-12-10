"""Tiện ích xử lý chuỗi tiếng Việt và định dạng tiền."""

from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    """Chuyển về chữ thường, bỏ dấu tiếng Việt: 'Phở Bò Tái' -> 'pho bo tai'."""
    text = text.lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    """Tách từ (đã bỏ dấu), bỏ ký tự đặc biệt."""
    return re.findall(r"[a-z0-9]+", fold(text))


def vnd(amount: int | float) -> str:
    """Định dạng tiền: 189000 -> '189.000đ'."""
    return f"{int(round(amount)):,}đ".replace(",", ".")
