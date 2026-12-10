from botbuddy.agent.billing import compute_bill
from botbuddy.agent.state import apply_cart_ops
from botbuddy.agent.tools import safe_eval


def test_cart_reducer_accumulates_parallel_adds():
    cart = apply_cart_ops({}, [{"op": "add", "dish_id": "a", "qty": 1}])
    cart = apply_cart_ops(cart, [{"op": "add", "dish_id": "a", "qty": 2, "note": "ít cay"}, {"op": "add", "dish_id": "b"}])
    assert cart == {"a": {"qty": 3, "note": "ít cay"}, "b": {"qty": 1, "note": ""}}
    cart = apply_cart_ops(cart, [{"op": "remove", "dish_id": "a", "qty": 1}])
    assert cart["a"]["qty"] == 2
    cart = apply_cart_ops(cart, [{"op": "remove", "dish_id": "a", "qty": None}])
    assert "a" not in cart
    assert apply_cart_ops(cart, [{"op": "clear"}]) == {}


def test_bill_with_service_vat_and_voucher(store):
    restaurant = store.get_restaurant("seoul-bbq")  # phí phục vụ 5%, VAT 8%
    menu = store.get_menu("seoul-bbq")
    cart = {"bbq-02": {"qty": 2, "note": ""}, "bbq-18": {"qty": 3, "note": ""}}  # 378k + 165k = 543k
    bill = compute_bill(cart, menu, restaurant)
    assert bill["subtotal"] == 543000
    assert bill["service_charge"] == 27150
    assert bill["vat"] == round((543000 + 27150) * 0.08)
    assert bill["total"] == 543000 + 27150 + bill["vat"]

    with_voucher = compute_bill(cart, menu, restaurant, "bbq10")  # giảm 10% = 54.300đ
    assert with_voucher["discount"] == 54300
    assert with_voucher["total"] < bill["total"]


def test_voucher_min_subtotal_and_invalid(store):
    restaurant, menu = store.get_restaurant("seoul-bbq"), store.get_menu("seoul-bbq")
    small = compute_bill({"bbq-20": {"qty": 1, "note": ""}}, menu, restaurant, "BBQ10")
    assert small["discount"] == 0 and "tối thiểu" in small["voucher_note"]
    invalid = compute_bill({"bbq-20": {"qty": 1, "note": ""}}, menu, restaurant, "XYZ")
    assert "không tồn tại" in invalid["voucher_note"]


def test_safe_eval():
    assert safe_eval("189000*2 + 55000*3") == 543000
    assert safe_eval("round(450000/3)") == 150000
    for bad in ["__import__('os')", "open('x')", "2**10000"]:
        try:
            safe_eval(bad)
            raise AssertionError(bad)
        except (ValueError, SyntaxError):
            pass
