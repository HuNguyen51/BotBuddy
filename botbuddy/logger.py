"""Logging đơn giản: chỉ cấu hình root logger một lần, các module dùng logging.getLogger(__name__)."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if any(getattr(h, "_botbuddy", False) for h in root.handlers):
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler._botbuddy = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)
    # Bớt log ồn từ thư viện HTTP
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
