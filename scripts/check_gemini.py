"""
Kiểm tra API key Gemini và khả năng gọi tool, trước khi chạy botbuddy.

Cách chạy (ở thư mục gốc dự án):
    uv run python scripts/check_gemini.py
    uv run python scripts/check_gemini.py --model gemini-3.5-flash-lite
    uv run python scripts/check_gemini.py --quick     # chỉ test bước 1-2

Các bước:
    1. Gọi Gemini một câu đơn giản            -> kiểm tra key + tên model
    2. Gọi Gemini có bind tool                 -> kiểm tra function calling (agent cần cái này)
    3. Chạy thử 1 lượt agent botbuddy thật     -> kiểm tra toàn bộ graph + tools
       (dùng bản sao tạm của thư mục data/, không ghi vào dữ liệu thật)

Cả 3 bước OK nghĩa là `uv run python main.py` sẽ chat được.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

OK, FAIL = "[OK]  ", "[LỖI]"


def mask(key: str) -> str:
    return key[:4] + "..." + key[-4:] if len(key) > 10 else "***"


def hint(exc: Exception) -> str:
    text = str(exc)
    low = text.lower()
    if "api key not valid" in low or "api_key_invalid" in low or "401" in text:
        return "Key không hợp lệ. Tạo key mới tại https://aistudio.google.com/apikey"
    if "403" in text or "permission" in low:
        return "Key không có quyền dùng Gemini API (kiểm tra project / vùng / billing)."
    if "404" in text or "not found" in low:
        return "Tên model không đúng hoặc key không truy cập được model này. Thử --model gemini-2.5-flash-lite"
    if "429" in text or "quota" in low or "resource_exhausted" in low:
        return "Hết quota / bị giới hạn tốc độ. Đợi một lúc hoặc kiểm tra hạn mức trong AI Studio."
    if "timed out" in low or "connect" in low:
        return "Không kết nối được tới Google. Kiểm tra mạng / proxy."
    return ""


def fail(step: str, exc: Exception) -> None:
    print(f"{FAIL} {step}: {type(exc).__name__}: {str(exc)[:400]}")
    h = hint(exc)
    if h:
        print(f"       Gợi ý: {h}")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra Gemini API key cho botbuddy")
    parser.add_argument("--model", help="Ghi đè model (mặc định lấy từ configs/config.yaml hoặc GEMINI_MODEL)")
    parser.add_argument("--quick", action="store_true", help="Bỏ qua bước 3 (chạy thử agent)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    if args.model:
        os.environ["GEMINI_MODEL"] = args.model

    from botbuddy.config import load_settings

    settings = load_settings()
    key, model = settings.google_api_key, settings.llm.model
    if not key:
        print(f"{FAIL} Không tìm thấy GOOGLE_API_KEY (hoặc GEMINI_API_KEY).")
        print("       Tạo file .env ở thư mục gốc (copy từ .env.example) và điền key.")
        sys.exit(1)
    print(f"Key: {mask(key)} | Model: {model}\n")

    from langchain_core.tools import tool

    from botbuddy.llm import create_chat_model

    llm = create_chat_model(settings)

    # ---- Bước 1
    try:
        t = time.perf_counter()
        reply = llm.invoke("Chào bạn! Trả lời đúng một câu ngắn bằng tiếng Việt.")
        text = reply.text if isinstance(reply.text, str) else str(reply.content)
        print(f"{OK} Bước 1 - gọi model ({time.perf_counter() - t:.1f}s): {text.strip()[:120]}")
    except Exception as e:  # noqa: BLE001
        fail("Bước 1 - gọi model", e)

    # ---- Bước 2
    @tool
    def get_price(dish_name: str) -> str:
        """Tra giá của một món ăn theo tên."""
        return "65.000đ"

    try:
        t = time.perf_counter()
        resp = llm.bind_tools([get_price]).invoke("Phở bò tái giá bao nhiêu? Hãy dùng tool để tra.")
        if not resp.tool_calls:
            raise RuntimeError(f"Model không gọi tool. Trả lời: {resp.content!r}")
        call = resp.tool_calls[0]
        print(f"{OK} Bước 2 - gọi tool ({time.perf_counter() - t:.1f}s): {call['name']}({call['args']})")
    except Exception as e:  # noqa: BLE001
        fail("Bước 2 - gọi tool", e)

    if args.quick:
        print("\nĐã bỏ qua bước 3 (--quick).")
        return

    # ---- Bước 3
    from botbuddy.agent.service import ChatService
    from botbuddy.store import DataStore

    async def run_agent() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_copy = Path(tmp) / "data"
            shutil.copytree(settings.data_dir, data_copy, ignore=shutil.ignore_patterns(".qdrant"))
            service = ChatService(settings, DataStore(data_copy), llm=llm)
            t = time.perf_counter()
            result = await service.chat("an", "seoul-bbq", "Quán có món nào ngọt ngọt không? Gợi ý mình 2 món nhé")
            tools = ", ".join(c["name"] for c in result["tools"]) or "(không gọi tool)"
            print(f"{OK} Bước 3 - agent botbuddy ({time.perf_counter() - t:.1f}s), tools: {tools}")
            print("       Trả lời: " + result["message"].replace("\n", "\n       ")[:800])

    try:
        asyncio.run(run_agent())
    except Exception as e:  # noqa: BLE001
        fail("Bước 3 - agent botbuddy", e)

    print("\nTất cả đều OK. Chạy `uv run python main.py` rồi mở http://localhost:8000")


if __name__ == "__main__":
    main()
