"""
Graph LangGraph của botbuddy (vòng lặp ReAct):

    START -> agent --(có tool_calls)--> tools -> agent -> ... -> END

- agent: gọi Gemini (đã bind tools) với system prompt + lịch sử gần nhất.
- tools: ToolNode chạy các tool LLM yêu cầu, kết quả quay lại agent.
- Checkpointer lưu state (messages, cart, voucher) theo thread_id.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from botbuddy.agent.billing import compute_bill
from botbuddy.agent.prompts import build_system_prompt
from botbuddy.agent.state import BotBuddyState
from botbuddy.agent.tools import build_tools
from botbuddy.search import MenuSearch
from botbuddy.store import DataStore
from botbuddy.text import vnd


def trim_history(messages: list[AnyMessage], max_messages: int) -> list[AnyMessage]:
    """Giữ khoảng `max_messages` tin gần nhất, cắt tại một HumanMessage để không tách rời cặp tool call / tool result."""
    if len(messages) <= max_messages:
        return messages
    start = len(messages) - max_messages
    while start < len(messages) and not isinstance(messages[start], HumanMessage):
        start += 1
    return messages[start:] if start < len(messages) else messages[-1:]


def cart_summary(store: DataStore, restaurant_id: str, state: dict[str, Any]) -> str:
    bill = compute_bill(
        state.get("cart") or {},
        store.get_menu(restaurant_id),
        store.get_restaurant(restaurant_id) or {},
        state.get("voucher"),
    )
    if not bill["lines"]:
        return "trống"
    items = ", ".join(f"{line['qty']} x {line['name']}" for line in bill["lines"])
    voucher = f", voucher {state['voucher']}" if state.get("voucher") else ""
    return f"{items} (tổng tạm tính {vnd(bill['total'])}{voucher})"


def build_graph(
    llm: BaseChatModel,
    store: DataStore,
    search: MenuSearch,
    *,
    checkpointer: Any = None,
    max_history_messages: int = 30,
    top_k: int = 5,
):
    tools = build_tools(store, search, default_top_k=top_k)
    llm_with_tools = llm.bind_tools(tools)

    async def agent(state: BotBuddyState, config: RunnableConfig) -> dict:
        conf = config.get("configurable", {})
        restaurant_id = conf.get("restaurant_id", "")
        restaurant = store.get_restaurant(restaurant_id) or {}
        customer = store.get_customer(conf.get("username", ""))
        system = SystemMessage(build_system_prompt(restaurant, customer, cart_summary(store, restaurant_id, state)))
        history = trim_history(state["messages"], max_history_messages)
        response = await llm_with_tools.ainvoke([system, *history], config)
        return {"messages": [response]}

    graph = StateGraph(BotBuddyState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


def make_graph():
    """Entry point cho LangGraph Studio / `langgraph dev` (xem langgraph.json)."""
    from botbuddy.config import get_settings
    from botbuddy.llm import create_chat_model
    from botbuddy.search import create_menu_search

    settings = get_settings()
    store = DataStore(settings.data_dir)
    return build_graph(
        create_chat_model(settings),
        store,
        create_menu_search(settings, store),
        max_history_messages=settings.agent.max_history_messages,
        top_k=settings.search.top_k,
    )
