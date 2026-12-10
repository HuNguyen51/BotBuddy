"""Test graph LangGraph + tools + ChatService bằng model giả lập (không gọi Gemini)."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from botbuddy.agent.service import ChatService
from tests.conftest import ScriptedChatModel, tool_call

U, R = "an", "seoul-bbq"


def make_service(settings, store, responses):
    llm = ScriptedChatModel(responses=responses, calls=[])
    return ChatService(settings, store, llm=llm), llm


async def collect(service, text):
    return [e async for e in service.stream(U, R, text)]


async def test_order_flow_search_add_bill_checkout(settings, store):
    service, llm = make_service(settings, store, [
        AIMessage("", tool_calls=[tool_call("search_menu", {"query": "hải sản"}, "c1")]),
        AIMessage("Mình gợi ý **Mực lá nướng sa tế** và **Tôm sú nướng muối ớt**."),
        # lượt 2: thêm 2 món song song rồi tính tiền
        AIMessage("", tool_calls=[
            tool_call("add_to_cart", {"dish": "bbq-06", "quantity": 1}, "c2"),
            tool_call("add_to_cart", {"dish": "Bia Sapporo tươi", "quantity": 2, "note": "thật lạnh"}, "c3"),
        ]),
        AIMessage("", tool_calls=[tool_call("view_bill", {}, "c4")]),
        AIMessage("Đã thêm vào giỏ cho bạn."),
        # lượt 3: chốt đơn
        AIMessage("", tool_calls=[tool_call("checkout", {"payment_method": "chuyển khoản"}, "c5")]),
        AIMessage("Đơn của bạn đã được xác nhận!"),
    ])

    events = await collect(service, "Có món hải sản nào không?")
    types = [e["type"] for e in events]
    assert types[0] == "tool_start" and events[0]["name"] == "search_menu"
    assert "tool_end" in types and types[-1] == "done"
    assert "Mực lá nướng" in events[-1]["message"]
    # Tool đã nhận đúng restaurant_id: kết quả search có món của Seoul BBQ
    tool_end = next(e for e in events if e["type"] == "tool_end")
    assert "bbq-06" in tool_end["content"]

    events = await collect(service, "Cho mình 1 mực và 2 bia")
    cart_event = next(e for e in events if e["type"] == "cart")
    lines = {l["dish_id"]: l for l in cart_event["cart"]["lines"]}
    assert lines["bbq-06"]["qty"] == 1 and lines["bbq-18"]["qty"] == 2
    assert lines["bbq-18"]["note"] == "thật lạnh"
    assert cart_event["cart"]["subtotal"] == 210000 + 2 * 55000
    # System prompt lượt sau có tóm tắt giỏ hàng + tên khách
    view_bill_result = [m for m in llm.calls[-1] if isinstance(m, ToolMessage)][-1].content
    assert "TỔNG CỘNG" in view_bill_result

    events = await collect(service, "Thanh toán chuyển khoản nhé")
    assert (await service.get_cart(U, R))["lines"] == []
    order = store.list_orders(U)[-1]
    assert order["payment_method"] == "chuyển khoản" and order["subtotal"] == 320000
    system_prompt = llm.calls[-1][0].content
    assert "Trần Bình An" in system_prompt and "Seoul BBQ House" in system_prompt

    history = service.history(U, R)
    assert [m["role"] for m in history] == ["user", "assistant"] * 3


async def test_unavailable_dish_is_not_added(settings, store):
    service, _ = make_service(settings, store, [
        AIMessage("", tool_calls=[tool_call("add_to_cart", {"dish": "bbq-01"}, "c1")]),
        AIMessage("Wagyu đang tạm hết ạ."),
    ])
    events = await collect(service, "Cho 1 Wagyu")
    assert "tạm hết" in next(e for e in events if e["type"] == "tool_end")["content"]
    assert (await service.get_cart(U, R))["lines"] == []


async def test_history_is_seeded_after_restart(settings, store):
    first, _ = make_service(settings, store, [AIMessage("Chào An!")])
    await collect(first, "Xin chào")

    # Service mới (giống server khởi động lại): graph chưa có state, phải nạp lại từ messages.json
    second, llm = make_service(settings, store, [AIMessage("Bạn vừa chào mình đó.")])
    await collect(second, "Mình vừa nói gì?")
    sent = [m.content for m in llm.calls[0] if isinstance(m, (HumanMessage, AIMessage))]
    assert sent == ["Xin chào", "Chào An!", "Mình vừa nói gì?"]


async def test_reset_clears_cart_and_history(settings, store):
    service, _ = make_service(settings, store, [
        AIMessage("", tool_calls=[tool_call("add_to_cart", {"dish": "bbq-20"}, "c1")]),
        AIMessage("Đã thêm."),
    ])
    await collect(service, "1 nước suối")
    assert (await service.get_cart(U, R))["item_count"] == 1
    await service.reset(U, R)
    assert (await service.get_cart(U, R))["item_count"] == 0
    assert service.history(U, R) == []


async def test_unknown_user_or_restaurant(settings, store):
    service, _ = make_service(settings, store, [])
    events = [e async for e in service.stream("nobody", R, "hi")]
    assert events == [{"type": "error", "detail": "Không tìm thấy khách hàng 'nobody'."}]


async def test_missing_api_key_gives_friendly_error(settings, store):
    settings.google_api_key = ""
    service = ChatService(settings, store)
    events = await collect(service, "hi")
    assert events[-1]["type"] == "error" and "GOOGLE_API_KEY" in events[-1]["detail"]
    assert (await service.get_cart(U, R))["lines"] == []  # vẫn đọc được giỏ (trống)
