"""
Các tool của agent.

Quán đang chat (`restaurant_id`) và khách (`username`) được hệ thống truyền qua
`config["configurable"]`, LLM không nhìn thấy và không cần điền. Giỏ hàng nằm
trong state của graph: tool đọc bằng InjectedState và ghi bằng Command.

Nhóm tool:
- Menu:      search_menu, get_menu, get_dish_detail, get_recommendations
- Giỏ hàng:  add_to_cart, remove_from_cart
- Tính tiền: view_bill, apply_voucher, split_bill, checkout
- Khác:      get_restaurant_info, calculator
"""

from __future__ import annotations

import ast
import logging
import math
import operator
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from botbuddy.agent.billing import compute_bill, find_voucher, format_bill, voucher_discount
from botbuddy.search import MenuSearch
from botbuddy.store import DataStore
from botbuddy.text import vnd

logger = logging.getLogger(__name__)


def _ctx(config: RunnableConfig) -> tuple[str, str]:
    conf = config.get("configurable", {})
    restaurant_id = conf.get("restaurant_id")
    if not restaurant_id:
        raise ValueError("Thiếu restaurant_id trong config.configurable")
    return restaurant_id, conf.get("username", "")


def _dish_line(dish: dict[str, Any]) -> str:
    status = "" if dish.get("is_available", True) else " [TẠM HẾT]"
    tags = ", ".join(dish.get("tags", []))
    return f"- [{dish['id']}] {dish['name']} | {vnd(dish['price'])} | {dish.get('category', '')} | {tags}{status}"


def _dish_detail(dish: dict[str, Any]) -> str:
    return "\n".join([
        f"ID: {dish['id']}",
        f"Tên: {dish['name']}",
        f"Giá: {vnd(dish['price'])}",
        f"Danh mục: {dish.get('category', '')}",
        f"Mô tả: {dish.get('description', '')}",
        f"Nguyên liệu: {', '.join(dish.get('ingredients', [])) or 'Không có thông tin'}",
        f"Đặc điểm: {', '.join(dish.get('tags', [])) or 'Không có'}",
        f"Thời gian phục vụ: {dish.get('available_time', 'Cả ngày')}",
        f"Tình trạng: {'Còn món' if dish.get('is_available', True) else 'Tạm hết'}",
        f"Hợp ăn kèm với (ID): {', '.join(dish.get('best_paired_with', [])) or 'Không có gợi ý'}",
    ])


# ----------------------------------------------------------------------
# Calculator an toàn (không dùng eval)
# ----------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor}


def safe_eval(expression: str) -> float:
    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("Số mũ quá lớn")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("Biểu thức không hợp lệ")

    return ev(ast.parse(expression.replace(",", ""), mode="eval"))


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------

def build_tools(store: DataStore, search: MenuSearch, default_top_k: int = 5) -> list[BaseTool]:

    def bill_for(state: dict[str, Any], restaurant_id: str, voucher: str | None = None) -> dict[str, Any]:
        return compute_bill(
            state.get("cart") or {},
            store.get_menu(restaurant_id),
            store.get_restaurant(restaurant_id) or {},
            voucher if voucher is not None else state.get("voucher"),
        )

    # ------------------------- Menu -------------------------

    @tool
    def search_menu(
        query: str,
        config: RunnableConfig,
        category: str | None = None,
        max_price: int | None = None,
        top_k: int = default_top_k,
    ) -> str:
        """Tìm món trong menu của quán theo mô tả, khẩu vị hoặc tên món.

        Dùng khi khách mô tả mong muốn, ví dụ "món gì đó ngọt", "đồ uống mát", "món cay nhắm bia",
        "phở gà". Nên truyền từ khoá ngắn gọn, giữ dấu tiếng Việt.

        Args:
            query: Từ khoá hoặc mô tả món cần tìm (vd: "ngọt", "cay hải sản", "cà phê ít đắng").
            category: (Tuỳ chọn) lọc theo danh mục, vd "Đồ uống", "Tráng miệng".
            max_price: (Tuỳ chọn) giá tối đa (VND), vd 100000.
            top_k: Số kết quả, mặc định 5, tối đa 10.
        """
        restaurant_id, _ = _ctx(config)
        hits = search.search(
            restaurant_id, query, top_k=min(max(top_k, 1), 10), category=category, max_price=max_price
        )
        logger.info("search_menu(%r) -> %d kết quả", query, len(hits))
        if not hits:
            categories = sorted({d.get("category", "") for d in store.get_menu(restaurant_id)})
            return (
                f"Không tìm thấy món phù hợp với '{query}'. "
                f"Các danh mục của quán: {', '.join(categories)}. Có thể thử từ khoá khác hoặc dùng get_menu."
            )
        return "Kết quả tìm kiếm (ID | tên | giá | danh mục | đặc điểm):\n" + "\n".join(_dish_line(h.dish) for h in hits)

    @tool
    def get_menu(config: RunnableConfig, category: str | None = None) -> str:
        """Xem menu của quán, có thể lọc theo danh mục.

        Dùng khi khách hỏi "quán có những món gì", "cho xem menu đồ uống".

        Args:
            category: (Tuỳ chọn) tên danh mục, vd "Đồ uống". Bỏ trống để xem toàn bộ menu.
        """
        from botbuddy.text import fold

        restaurant_id, _ = _ctx(config)
        menu = store.get_menu(restaurant_id)
        if category:
            menu = [d for d in menu if fold(category) in fold(d.get("category", ""))]
            if not menu:
                categories = sorted({d.get("category", "") for d in store.get_menu(restaurant_id)})
                return f"Không có danh mục '{category}'. Các danh mục: {', '.join(categories)}."
        groups: dict[str, list[str]] = {}
        for dish in menu:
            groups.setdefault(dish.get("category", "Khác"), []).append(_dish_line(dish))
        return "\n\n".join(f"## {cat}\n" + "\n".join(lines) for cat, lines in groups.items())

    @tool
    def get_dish_detail(dish: str, config: RunnableConfig) -> str:
        """Xem chi tiết một món: giá, mô tả, nguyên liệu, đặc điểm, tình trạng còn/hết.

        Dùng khi khách hỏi cụ thể về một món ("món này có cay không?", "nguyên liệu gồm gì?").

        Args:
            dish: ID món (vd "bbq-02") hoặc tên món.
        """
        restaurant_id, _ = _ctx(config)
        found = store.resolve_dish(restaurant_id, dish)
        if not found:
            return f"Không tìm thấy món '{dish}'. Hãy dùng search_menu để tìm đúng ID món."
        return _dish_detail(found)

    @tool
    def get_recommendations(dishes: list[str], config: RunnableConfig) -> str:
        """Gợi ý món ăn kèm / đồ uống hợp với các món khách đã chọn hoặc đang quan tâm.

        Args:
            dishes: Danh sách ID (hoặc tên) các món, vd ["bbq-06"].
        """
        restaurant_id, _ = _ctx(config)
        chosen = [d for d in (store.resolve_dish(restaurant_id, ref) for ref in dishes) if d]
        if not chosen:
            return "Không tìm thấy các món đã nêu. Hãy dùng search_menu để lấy đúng ID."
        chosen_ids = {d["id"] for d in chosen}
        reasons: dict[str, list[str]] = {}
        for dish in chosen:
            for pid in dish.get("best_paired_with", []):
                if pid not in chosen_ids:
                    reasons.setdefault(pid, []).append(dish["name"])
        recs = []
        for pid, sources in sorted(reasons.items(), key=lambda x: len(x[1]), reverse=True):
            rec = store.get_dish(restaurant_id, pid)
            if rec and rec.get("is_available", True):
                recs.append(f"{_dish_line(rec)}\n  Mô tả: {rec.get('description', '')}\n  Hợp với: {', '.join(sources)}")
        if not recs:
            return "Chưa có gợi ý ăn kèm cho các món này. Có thể dùng search_menu để tìm thêm."
        return "Gợi ý ăn kèm:\n" + "\n".join(recs)

    # ------------------------- Giỏ hàng -------------------------

    @tool
    def add_to_cart(
        dish: str,
        config: RunnableConfig,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        quantity: int = 1,
        note: str = "",
    ) -> Command:
        """Thêm món vào giỏ hàng (gọi món) khi khách đã đồng ý chọn món.

        Args:
            dish: ID món (vd "bbq-02") hoặc tên món.
            quantity: Số lượng, mặc định 1.
            note: Ghi chú cho bếp, vd "ít cay", "không hành".
        """
        restaurant_id, _ = _ctx(config)
        found = store.resolve_dish(restaurant_id, dish)
        if not found:
            msg, ops = f"Không tìm thấy món '{dish}'. Hãy dùng search_menu để lấy đúng ID.", []
        elif not found.get("is_available", True):
            msg, ops = f"Món {found['name']} hiện đang tạm hết, không thể thêm vào giỏ.", []
        elif quantity < 1 or quantity > 50:
            msg, ops = "Số lượng phải từ 1 đến 50.", []
        else:
            ops = [{"op": "add", "dish_id": found["id"], "qty": quantity, "note": note}]
            msg = f"Đã thêm {quantity} x {found['name']} ({vnd(found['price'])}/phần) vào giỏ."
        return Command(update={"cart": ops, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})

    @tool
    def remove_from_cart(
        dish: str,
        config: RunnableConfig,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        quantity: int | None = None,
    ) -> Command:
        """Bớt hoặc bỏ một món khỏi giỏ hàng.

        Args:
            dish: ID hoặc tên món trong giỏ.
            quantity: Số phần muốn bớt. Bỏ trống để bỏ hẳn món khỏi giỏ.
        """
        restaurant_id, _ = _ctx(config)
        cart = state.get("cart") or {}
        found = store.resolve_dish(restaurant_id, dish)
        if not found or found["id"] not in cart:
            msg, ops = f"Món '{dish}' không có trong giỏ hàng.", []
        else:
            ops = [{"op": "remove", "dish_id": found["id"], "qty": quantity}]
            remaining = cart[found["id"]]["qty"] - (quantity or cart[found["id"]]["qty"])
            msg = (
                f"Đã bớt {quantity} x {found['name']}, còn {remaining} phần."
                if remaining > 0 else f"Đã bỏ {found['name']} khỏi giỏ."
            )
        return Command(update={"cart": ops, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})

    # ------------------------- Tính tiền -------------------------

    @tool
    def view_bill(config: RunnableConfig, state: Annotated[dict, InjectedState]) -> str:
        """Xem giỏ hàng và tính tiền: tạm tính, giảm giá, phí phục vụ, VAT, tổng cộng.

        Dùng khi khách hỏi "tôi gọi những gì rồi", "hết bao nhiêu tiền", "tính tiền".
        """
        restaurant_id, _ = _ctx(config)
        return format_bill(bill_for(state, restaurant_id))

    @tool
    def apply_voucher(
        code: str,
        config: RunnableConfig,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Áp dụng mã giảm giá (voucher) cho hoá đơn. Truyền code rỗng "" để bỏ voucher.

        Args:
            code: Mã voucher khách cung cấp, vd "BBQ10".
        """
        restaurant_id, _ = _ctx(config)
        restaurant = store.get_restaurant(restaurant_id) or {}
        if not code.strip():
            return Command(update={"voucher": None, "messages": [ToolMessage("Đã bỏ voucher.", tool_call_id=tool_call_id)]})
        voucher = find_voucher(restaurant, code)
        if not voucher:
            codes = ", ".join(v["code"] for v in restaurant.get("vouchers", [])) or "không có"
            msg = f"Mã '{code}' không hợp lệ. Voucher hiện có của quán: {codes}."
            return Command(update={"messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})
        bill = bill_for(state, restaurant_id, voucher=None)
        discount, reason = voucher_discount(voucher, bill["subtotal"])
        msg = (
            f"Đã lưu mã {voucher['code']} ({voucher['description']}). "
            + (f"Hiện được giảm {vnd(discount)}." if discount else f"Chưa được giảm: {reason}")
        )
        return Command(update={"voucher": voucher["code"], "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})

    @tool
    def split_bill(people: int, config: RunnableConfig, state: Annotated[dict, InjectedState]) -> str:
        """Chia đều tổng hoá đơn hiện tại cho nhiều người.

        Args:
            people: Số người cùng trả, từ 2 trở lên.
        """
        restaurant_id, _ = _ctx(config)
        if people < 2:
            return "Số người phải từ 2 trở lên."
        bill = bill_for(state, restaurant_id)
        if not bill["lines"]:
            return "Giỏ hàng đang trống, chưa có gì để chia."
        each = math.ceil(bill["total"] / people / 1000) * 1000  # làm tròn lên hàng nghìn
        return (
            f"Tổng cộng {vnd(bill['total'])}, chia {people} người: mỗi người khoảng {vnd(each)} "
            f"(đã làm tròn lên hàng nghìn, tổng thu {vnd(each * people)})."
        )

    @tool
    def checkout(
        config: RunnableConfig,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        payment_method: str = "tiền mặt",
    ) -> Command:
        """Chốt đơn và thanh toán. CHỈ gọi sau khi đã đọc lại hoá đơn và khách xác nhận rõ ràng.

        Args:
            payment_method: Hình thức thanh toán: "tiền mặt", "chuyển khoản" hoặc "thẻ".
        """
        restaurant_id, username = _ctx(config)
        bill = bill_for(state, restaurant_id)
        if not bill["lines"]:
            msg = "Giỏ hàng đang trống, chưa thể thanh toán."
            return Command(update={"messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})
        order = store.add_order({
            "username": username,
            "restaurant_id": restaurant_id,
            "payment_method": payment_method,
            "status": "confirmed",
            **bill,
        })
        msg = f"Đã tạo đơn {order['id']} ({payment_method}).\n{format_bill(bill)}\nGiỏ hàng đã được làm trống."
        return Command(update={
            "cart": [{"op": "clear"}],
            "voucher": None,
            "messages": [ToolMessage(msg, tool_call_id=tool_call_id)],
        })

    # ------------------------- Khác -------------------------

    @tool
    def get_restaurant_info(config: RunnableConfig) -> str:
        """Thông tin quán: địa chỉ, giờ mở cửa, số điện thoại, phí phục vụ, VAT và các voucher đang có."""
        restaurant_id, _ = _ctx(config)
        r = store.get_restaurant(restaurant_id) or {}
        vouchers = "\n".join(f"  - {v['code']}: {v['description']}" for v in r.get("vouchers", [])) or "  (không có)"
        return (
            f"Tên: {r.get('name')}\nLoại hình: {r.get('cuisine')}\nGiới thiệu: {r.get('description')}\n"
            f"Địa chỉ: {r.get('address')}\nĐiện thoại: {r.get('phone')}\nGiờ mở cửa: {r.get('opening_hours')}\n"
            f"Phí phục vụ: {r.get('service_charge_rate', 0):.0%}\nVAT: {r.get('vat_rate', 0):.0%}\n"
            f"Voucher:\n{vouchers}"
        )

    @tool
    def calculator(expression: str) -> str:
        """Tính một biểu thức số học, vd "189000*2 + 55000*3" hoặc "round(450000/3)".

        Args:
            expression: Biểu thức chỉ gồm số, + - * / ** %, ngoặc và round/abs/min/max/sqrt/ceil/floor.
        """
        try:
            return f"{expression} = {safe_eval(expression):,}"
        except Exception as e:  # noqa: BLE001
            return f"Lỗi tính toán: {e}"

    return [
        search_menu, get_menu, get_dish_detail, get_recommendations,
        add_to_cart, remove_from_cart,
        view_bill, apply_voucher, split_bill, checkout,
        get_restaurant_info, calculator,
    ]
