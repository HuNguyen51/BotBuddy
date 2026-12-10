"""
Tính tiền: thuần logic, không phụ thuộc LLM, để con số luôn chính xác.

Thứ tự tính:
    tạm tính  = tổng (giá x số lượng)
    giảm giá  = theo voucher (nếu đủ điều kiện)
    phí phục vụ = (tạm tính - giảm giá) x service_charge_rate
    VAT       = (tạm tính - giảm giá + phí phục vụ) x vat_rate
    tổng cộng = tạm tính - giảm giá + phí phục vụ + VAT
"""

from __future__ import annotations

from typing import Any

from botbuddy.text import vnd


def find_voucher(restaurant: dict[str, Any], code: str) -> dict[str, Any] | None:
    code = code.strip().upper()
    return next((v for v in restaurant.get("vouchers", []) if v["code"].upper() == code), None)


def voucher_discount(voucher: dict[str, Any], subtotal: int) -> tuple[int, str | None]:
    """Trả về (số tiền giảm, lý do không áp dụng được nếu có)."""
    if subtotal < voucher.get("min_subtotal", 0):
        return 0, f"Hoá đơn cần tối thiểu {vnd(voucher['min_subtotal'])} để dùng mã {voucher['code']}."
    if voucher["type"] == "percent":
        amount = subtotal * voucher["value"] / 100
    else:
        amount = voucher["value"]
    if voucher.get("max_discount"):
        amount = min(amount, voucher["max_discount"])
    return int(round(min(amount, subtotal))), None


def compute_bill(
    cart: dict[str, dict[str, Any]],
    menu: list[dict[str, Any]],
    restaurant: dict[str, Any],
    voucher_code: str | None = None,
) -> dict[str, Any]:
    menu_index = {d["id"]: d for d in menu}
    lines = []
    for dish_id, item in cart.items():
        dish = menu_index.get(dish_id)
        if not dish:
            continue
        lines.append({
            "dish_id": dish_id,
            "name": dish["name"],
            "unit_price": dish["price"],
            "qty": item["qty"],
            "note": item.get("note", ""),
            "amount": dish["price"] * item["qty"],
        })

    subtotal = sum(line["amount"] for line in lines)
    discount, voucher_note = 0, None
    if voucher_code:
        voucher = find_voucher(restaurant, voucher_code)
        if voucher is None:
            voucher_note = f"Mã {voucher_code} không tồn tại."
        else:
            discount, voucher_note = voucher_discount(voucher, subtotal)

    after_discount = subtotal - discount
    service_rate = restaurant.get("service_charge_rate", 0) or 0
    vat_rate = restaurant.get("vat_rate", 0) or 0
    service_charge = int(round(after_discount * service_rate))
    vat = int(round((after_discount + service_charge) * vat_rate))
    total = after_discount + service_charge + vat

    return {
        "lines": lines,
        "item_count": sum(line["qty"] for line in lines),
        "subtotal": subtotal,
        "voucher_code": voucher_code if discount > 0 else None,
        "voucher_note": voucher_note,
        "discount": discount,
        "service_charge_rate": service_rate,
        "service_charge": service_charge,
        "vat_rate": vat_rate,
        "vat": vat,
        "total": total,
    }


def format_bill(bill: dict[str, Any]) -> str:
    """Định dạng hoá đơn thành văn bản cho LLM đọc."""
    if not bill["lines"]:
        return "Giỏ hàng đang trống."
    rows = ["=== Hoá đơn tạm tính ==="]
    for line in bill["lines"]:
        note = f" (ghi chú: {line['note']})" if line["note"] else ""
        rows.append(
            f"- [{line['dish_id']}] {line['name']} x{line['qty']} @ {vnd(line['unit_price'])}"
            f" = {vnd(line['amount'])}{note}"
        )
    rows.append(f"Tạm tính: {vnd(bill['subtotal'])}")
    if bill["discount"]:
        rows.append(f"Giảm giá (mã {bill['voucher_code']}): -{vnd(bill['discount'])}")
    if bill["voucher_note"]:
        rows.append(f"Lưu ý voucher: {bill['voucher_note']}")
    if bill["service_charge"]:
        rows.append(f"Phí phục vụ {bill['service_charge_rate']:.0%}: {vnd(bill['service_charge'])}")
    if bill["vat"]:
        rows.append(f"VAT {bill['vat_rate']:.0%}: {vnd(bill['vat'])}")
    rows.append(f"TỔNG CỘNG: {vnd(bill['total'])}")
    return "\n".join(rows)
