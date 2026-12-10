"""
DataStore: đọc/ghi dữ liệu mock dạng JSON trong thư mục `data/`.

    data/
    ├── customers.json        # [{username, name}]
    ├── restaurants.json      # thông tin quán, phí dịch vụ, VAT, voucher
    ├── menus/<restaurant_id>.json
    ├── messages.json         # lịch sử chat (UI đọc lại, agent dùng để nhớ khi khởi động lại)
    └── orders.json           # đơn hàng được tạo khi khách xác nhận thanh toán

Đây là lớp duy nhất chạm vào file, nên muốn đổi sang database thật chỉ cần thay lớp này.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from botbuddy.text import fold

Dish = dict[str, Any]


class DataStore:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._lock = threading.RLock()
        self._menu_cache: dict[str, list[Dish]] = {}

    # ------------------------------------------------------------------
    # File helpers
    # ------------------------------------------------------------------

    def _read(self, relative: str, default: Any) -> Any:
        path = self.data_dir / relative
        if not path.exists():
            return default
        with path.open(encoding="utf-8") as f:
            return json.load(f)

    def _write(self, relative: str, obj: Any) -> None:
        path = self.data_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    # ------------------------------------------------------------------
    # Customers
    # ------------------------------------------------------------------

    def list_customers(self) -> list[dict[str, str]]:
        return self._read("customers.json", [])

    def get_customer(self, username: str) -> dict[str, str] | None:
        username = username.strip().lower()
        return next((c for c in self.list_customers() if c["username"] == username), None)

    # ------------------------------------------------------------------
    # Restaurants & menus
    # ------------------------------------------------------------------

    def list_restaurants(self) -> list[dict[str, Any]]:
        return self._read("restaurants.json", [])

    def get_restaurant(self, restaurant_id: str) -> dict[str, Any] | None:
        return next((r for r in self.list_restaurants() if r["id"] == restaurant_id), None)

    def get_menu(self, restaurant_id: str) -> list[Dish]:
        if restaurant_id not in self._menu_cache:
            self._menu_cache[restaurant_id] = self._read(f"menus/{restaurant_id}.json", [])
        return self._menu_cache[restaurant_id]

    def get_dish(self, restaurant_id: str, dish_id: str) -> Dish | None:
        return next((d for d in self.get_menu(restaurant_id) if d["id"] == dish_id), None)

    def resolve_dish(self, restaurant_id: str, ref: str) -> Dish | None:
        """
        Tìm món theo ID hoặc tên (không phân biệt hoa thường, có dấu hay không).
        LLM đôi khi truyền tên món thay vì ID, hàm này giúp tool vẫn hoạt động.
        """
        ref = ref.strip()
        menu = self.get_menu(restaurant_id)
        by_id = next((d for d in menu if d["id"].lower() == ref.lower()), None)
        if by_id:
            return by_id
        key = fold(ref)
        exact = [d for d in menu if fold(d["name"]) == key]
        if exact:
            return exact[0]
        partial = [d for d in menu if key and key in fold(d["name"])]
        return partial[0] if len(partial) == 1 else None

    # ------------------------------------------------------------------
    # Messages (lịch sử chat)
    # ------------------------------------------------------------------

    def get_messages(self, username: str, restaurant_id: str) -> list[dict[str, Any]]:
        return [
            m for m in self._read("messages.json", [])
            if m["username"] == username and m["restaurant_id"] == restaurant_id
        ]

    def add_message(self, username: str, restaurant_id: str, role: str, content: str) -> dict[str, Any]:
        record = {
            "id": f"msg-{uuid.uuid4().hex[:12]}",
            "username": username,
            "restaurant_id": restaurant_id,
            "role": role,
            "content": content,
            "created_at": _now(),
        }
        with self._lock:
            messages = self._read("messages.json", [])
            messages.append(record)
            self._write("messages.json", messages)
        return record

    def clear_messages(self, username: str, restaurant_id: str) -> int:
        with self._lock:
            messages = self._read("messages.json", [])
            kept = [
                m for m in messages
                if not (m["username"] == username and m["restaurant_id"] == restaurant_id)
            ]
            self._write("messages.json", kept)
        return len(messages) - len(kept)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def list_orders(self, username: str | None = None) -> list[dict[str, Any]]:
        orders = self._read("orders.json", [])
        return [o for o in orders if username is None or o["username"] == username]

    def add_order(self, order: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            orders = self._read("orders.json", [])
            record = {"id": f"ord-{len(orders) + 1:04d}", "created_at": _now(), **order}
            orders.append(record)
            self._write("orders.json", orders)
        return record


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
