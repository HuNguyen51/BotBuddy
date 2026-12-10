"""
Tạo lại index semantic (embedding + Qdrant) cho toàn bộ menu trong data/menus.
Chỉ cần khi dùng search.mode = semantic. Cài trước: uv sync --extra semantic

    uv run python scripts/build_semantic_index.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from botbuddy.config import load_settings  # noqa: E402
from botbuddy.logger import setup_logging  # noqa: E402
from botbuddy.search.semantic import SemanticMenuSearch  # noqa: E402
from botbuddy.store import DataStore  # noqa: E402

if __name__ == "__main__":
    setup_logging()
    settings = load_settings()
    search = SemanticMenuSearch(
        DataStore(settings.data_dir), settings.semantic, settings.resolve_path(settings.semantic.qdrant_path)
    )
    search.build_index()
    hits = search.search("seoul-bbq", "món gì đó ngọt ngọt", top_k=3)
    print("Thử tìm 'món gì đó ngọt ngọt' ở seoul-bbq:")
    for h in hits:
        print(f"  {h.score:.3f}  {h.dish['name']}")
