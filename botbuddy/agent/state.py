"""
State của graph. Ngoài `messages`, graph giữ thêm giỏ hàng và voucher của
cuộc trò chuyện, nên agent nhớ khách đã gọi gì qua nhiều lượt chat
(lưu theo thread_id nhờ checkpointer).
"""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph import MessagesState

CartItem = dict[str, Any]  # {"qty": int, "note": str}
Cart = dict[str, CartItem]  # dish_id -> CartItem


def apply_cart_ops(cart: Cart | None, ops: list[dict[str, Any]] | Cart | None) -> Cart:
    """
    Reducer cho giỏ hàng. Tool không ghi đè cả giỏ mà gửi danh sách thao tác:

        {"op": "add", "dish_id": "bbq-02", "qty": 2, "note": "ít cay"}
        {"op": "remove", "dish_id": "bbq-02", "qty": 1}   # qty=None: bỏ hẳn món
        {"op": "clear"}

    Nhờ vậy khi Gemini gọi nhiều tool thêm món song song trong cùng một bước,
    các thao tác được cộng dồn thay vì ghi đè nhau.
    """
    result: Cart = {k: dict(v) for k, v in (cart or {}).items()}
    if not ops:
        return result
    if isinstance(ops, dict):  # cho phép set thẳng cả giỏ (vd: khi test / update_state)
        return {k: dict(v) for k, v in ops.items()}

    for op in ops:
        kind = op.get("op")
        if kind == "clear":
            result = {}
        elif kind == "add":
            item = result.setdefault(op["dish_id"], {"qty": 0, "note": ""})
            item["qty"] += int(op.get("qty", 1))
            if op.get("note"):
                item["note"] = op["note"]
        elif kind == "remove":
            if op["dish_id"] not in result:
                continue
            qty = op.get("qty")
            if qty is None or result[op["dish_id"]]["qty"] <= int(qty):
                del result[op["dish_id"]]
            else:
                result[op["dish_id"]]["qty"] -= int(qty)
    return result


class BotBuddyState(MessagesState):
    cart: Annotated[Cart, apply_cart_ops]
    voucher: str | None
