"""
ChatService: lớp nối giữa API và graph.

- Mỗi cặp (khách, quán) là một cuộc trò chuyện riêng: thread_id = "<username>:<restaurant_id>".
- Stream câu trả lời thành các event đơn giản cho giao diện.
- Ghi lịch sử vào data/messages.json; khi server khởi động lại, lịch sử này được
  nạp lại vào graph để agent vẫn nhớ ngữ cảnh (giỏ hàng thì không được lưu lại).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from botbuddy.agent.billing import compute_bill
from botbuddy.agent.graph import build_graph
from botbuddy.config import Settings
from botbuddy.llm import MissingApiKeyError, create_chat_model
from botbuddy.search import MenuSearch, create_menu_search
from botbuddy.store import DataStore

logger = logging.getLogger(__name__)

TOOL_LABELS = {
    "search_menu": "Đang tìm món",
    "get_menu": "Đang xem menu",
    "get_dish_detail": "Đang xem chi tiết món",
    "get_recommendations": "Đang tìm món ăn kèm",
    "add_to_cart": "Đang thêm vào giỏ",
    "remove_from_cart": "Đang cập nhật giỏ",
    "view_bill": "Đang tính tiền",
    "apply_voucher": "Đang áp mã giảm giá",
    "split_bill": "Đang chia hoá đơn",
    "checkout": "Đang chốt đơn",
    "get_restaurant_info": "Đang xem thông tin quán",
    "calculator": "Đang tính toán",
}


class ChatError(Exception):
    """Lỗi có thông điệp thân thiện để hiển thị cho người dùng."""


def message_text(content: Any) -> str:
    """Lấy phần text từ content của message (Gemini có thể trả về list các block)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, MissingApiKeyError):
        return str(exc)
    text = str(exc)
    lowered = text.lower()
    if "api key" in lowered or "api_key" in lowered or "permission" in lowered or "401" in text or "403" in text:
        return "Gemini từ chối API key. Hãy kiểm tra GOOGLE_API_KEY bằng `uv run python scripts/check_gemini.py`."
    if "404" in text or "not found" in lowered:
        return "Không tìm thấy model Gemini đã cấu hình. Kiểm tra `llm.model` trong configs/config.yaml hoặc GEMINI_MODEL."
    if "429" in text or "quota" in lowered or "resource_exhausted" in lowered:
        return "Gemini báo hết hạn mức (quota / rate limit). Đợi một lúc rồi thử lại."
    return f"Có lỗi khi xử lý: {text[:300]}"


class ChatService:
    def __init__(
        self,
        settings: Settings,
        store: DataStore | None = None,
        *,
        llm: BaseChatModel | None = None,
        search: MenuSearch | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or DataStore(settings.data_dir)
        self._llm = llm
        self._search = search
        self._checkpointer = InMemorySaver()
        self._graph = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @property
    def graph(self):
        if self._graph is None:
            llm = self._llm or create_chat_model(self.settings)  # có thể raise MissingApiKeyError
            search = self._search or create_menu_search(self.settings, self.store)
            self._graph = build_graph(
                llm,
                self.store,
                search,
                checkpointer=self._checkpointer,
                max_history_messages=self.settings.agent.max_history_messages,
                top_k=self.settings.search.top_k,
            )
        return self._graph

    @staticmethod
    def thread_id(username: str, restaurant_id: str) -> str:
        return f"{username}:{restaurant_id}"

    def _config(self, username: str, restaurant_id: str) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": self.thread_id(username, restaurant_id),
                "username": username,
                "restaurant_id": restaurant_id,
            },
            "recursion_limit": self.settings.agent.recursion_limit,
        }

    def validate(self, username: str, restaurant_id: str) -> None:
        if not self.store.get_customer(username):
            raise ChatError(f"Không tìm thấy khách hàng '{username}'.")
        if not self.store.get_restaurant(restaurant_id):
            raise ChatError(f"Không tìm thấy quán '{restaurant_id}'.")

    async def _seed_messages(self, username: str, restaurant_id: str, config: dict) -> list[BaseMessage]:
        """Nếu graph chưa có state cho thread này (vd: server vừa khởi động lại), nạp lịch sử từ messages.json."""
        snapshot = await self.graph.aget_state(config)
        if snapshot.values.get("messages"):
            return []
        history = self.store.get_messages(username, restaurant_id)[-self.settings.agent.max_history_messages:]
        seeded: list[BaseMessage] = []
        for m in history:
            seeded.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
        return seeded

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    async def stream(self, username: str, restaurant_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        """
        Yield các event:
            {"type": "tool_start", "name", "label", "args"}
            {"type": "tool_end", "name", "content"}
            {"type": "token", "content"}
            {"type": "cart", "cart": {...}}
            {"type": "done", "message"}
            {"type": "error", "detail"}
        """
        try:
            self.validate(username, restaurant_id)
            config = self._config(username, restaurant_id)
            seeded = await self._seed_messages(username, restaurant_id, config)
        except ChatError as e:
            yield {"type": "error", "detail": str(e)}
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("Không khởi tạo được agent")
            yield {"type": "error", "detail": friendly_error(e)}
            return

        self.store.add_message(username, restaurant_id, "user", message)
        steps: list[str] = []
        current = ""
        streamed = False

        try:
            async for mode, chunk in self.graph.astream(
                {"messages": [*seeded, HumanMessage(message)]},
                config=config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    msg, meta = chunk
                    if meta.get("langgraph_node") == "agent" and isinstance(msg, AIMessageChunk):
                        text = message_text(msg.content)
                        if text:
                            streamed = True
                            current += text
                            yield {"type": "token", "content": text}
                    continue

                # mode == "updates"
                for node, update in chunk.items():
                    updates = update if isinstance(update, list) else [update]
                    for upd in updates:
                        if not isinstance(upd, dict):
                            continue
                        for m in upd.get("messages", []) or []:
                            if node == "agent" and isinstance(m, AIMessage):
                                if not streamed:  # model không stream token: gửi cả đoạn
                                    text = message_text(m.content)
                                    if text:
                                        current += text
                                        yield {"type": "token", "content": text}
                                if current.strip():
                                    steps.append(current.strip())
                                current, streamed = "", False
                                for call in m.tool_calls:
                                    yield {
                                        "type": "tool_start",
                                        "name": call["name"],
                                        "label": TOOL_LABELS.get(call["name"], call["name"]),
                                        "args": call["args"],
                                    }
                            elif isinstance(m, ToolMessage):
                                yield {"type": "tool_end", "name": m.name, "content": message_text(m.content)[:500]}

            final = "\n\n".join(steps).strip() or "Xin lỗi, mình chưa có câu trả lời. Bạn thử hỏi lại nhé."
            self.store.add_message(username, restaurant_id, "assistant", final)
            yield {"type": "cart", "cart": await self.get_cart(username, restaurant_id)}
            yield {"type": "done", "message": final}
        except Exception as e:  # noqa: BLE001
            logger.exception("Lỗi khi chạy agent")
            yield {"type": "error", "detail": friendly_error(e)}

    async def chat(self, username: str, restaurant_id: str, message: str) -> dict[str, Any]:
        """Phiên bản không stream: chạy hết rồi trả về câu trả lời + giỏ hàng."""
        result: dict[str, Any] = {"message": "", "cart": None, "tools": []}
        async for event in self.stream(username, restaurant_id, message):
            if event["type"] == "tool_start":
                result["tools"].append({"name": event["name"], "args": event["args"]})
            elif event["type"] == "cart":
                result["cart"] = event["cart"]
            elif event["type"] == "done":
                result["message"] = event["message"]
            elif event["type"] == "error":
                raise ChatError(event["detail"])
        return result

    # ------------------------------------------------------------------
    # Giỏ hàng, lịch sử
    # ------------------------------------------------------------------

    async def get_cart(self, username: str, restaurant_id: str) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if self._graph is not None or self._llm is not None or self.settings.google_api_key:
            try:
                values = (await self.graph.aget_state(self._config(username, restaurant_id))).values
            except MissingApiKeyError:
                values = {}
        bill = compute_bill(
            values.get("cart") or {},
            self.store.get_menu(restaurant_id),
            self.store.get_restaurant(restaurant_id) or {},
            values.get("voucher"),
        )
        bill["voucher_saved"] = values.get("voucher")
        return bill

    def history(self, username: str, restaurant_id: str) -> list[dict[str, Any]]:
        return self.store.get_messages(username, restaurant_id)

    async def reset(self, username: str, restaurant_id: str) -> None:
        """Xoá lịch sử chat, giỏ hàng và state của cuộc trò chuyện."""
        await self._checkpointer.adelete_thread(self.thread_id(username, restaurant_id))
        self.store.clear_messages(username, restaurant_id)
