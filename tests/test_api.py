import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from botbuddy.agent.service import ChatService
from botbuddy.api.app import create_app
from tests.conftest import ScriptedChatModel, tool_call


def make_client(settings, store, responses):
    service = ChatService(settings, store, llm=ScriptedChatModel(responses=responses, calls=[]))
    return TestClient(create_app(service))


def test_login_restaurants_menu(settings, store):
    with make_client(settings, store, []) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.post("/api/login", json={"username": "Linh"}).json()["name"] == "Lê Thuỳ Linh"
        assert client.post("/api/login", json={"username": "ghost"}).status_code == 404
        ids = [r["id"] for r in client.get("/api/restaurants").json()]
        assert ids == ["seoul-bbq", "pho-ha-thanh", "may-coffee"]
        assert len(client.get("/api/restaurants/pho-ha-thanh/menu").json()) == 16
        assert client.get("/api/chat/history", params={"username": "linh", "restaurant_id": "may-coffee"}).json()
        assert client.get("/", follow_redirects=False).status_code == 200


def test_chat_stream_and_cart(settings, store):
    responses = [
        AIMessage("", tool_calls=[tool_call("add_to_cart", {"dish": "pho-01", "quantity": 2}, "c1")]),
        AIMessage("Đã thêm 2 phở bò tái."),
    ]
    params = {"username": "an", "restaurant_id": "pho-ha-thanh"}
    with make_client(settings, store, responses) as client:
        with client.stream("POST", "/api/chat/stream", json={**params, "message": "2 phở tái"}) as res:
            assert res.headers["content-type"].startswith("text/event-stream")
            events = [json.loads(line[5:]) for line in res.iter_lines() if line.startswith("data:")]
        assert [e["type"] for e in events] == ["tool_start", "tool_end", "token", "cart", "done"]
        cart = client.get("/api/cart", params=params).json()
        assert cart["subtotal"] == 130000 and cart["total"] == 140400  # + VAT 8%
        assert client.delete("/api/chat", params=params).json() == {"status": "ok"}
        assert client.get("/api/cart", params=params).json()["item_count"] == 0
        assert client.get("/api/cart", params={"username": "an", "restaurant_id": "x"}).status_code == 404
