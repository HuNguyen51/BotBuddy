from botbuddy.search import KeywordMenuSearch
from botbuddy.search.scorer import ProductScorer
from botbuddy.text import fold, vnd


def test_fold_and_vnd():
    assert fold("Phở Bò Đặc Biệt") == "pho bo dac biet"
    assert vnd(189000) == "189.000đ"


def test_mock_data_is_consistent(store):
    """Mọi best_paired_with phải trỏ tới món có thật trong cùng quán."""
    assert store.get_customer("AN")["name"] == "Trần Bình An"
    for r in store.list_restaurants():
        menu = store.get_menu(r["id"])
        ids = {d["id"] for d in menu}
        assert menu, r["id"]
        for d in menu:
            assert set(d["best_paired_with"]) <= ids, d["id"]


def test_resolve_dish_by_id_name_and_without_accent(store):
    assert store.resolve_dish("seoul-bbq", "bbq-06")["name"] == "Mực lá nướng sa tế"
    assert store.resolve_dish("seoul-bbq", "muc la nuong sa te")["id"] == "bbq-06"
    assert store.resolve_dish("pho-ha-thanh", "Bún chả")["id"] == "pho-05"
    assert store.resolve_dish("pho-ha-thanh", "phở bò") is None  # mơ hồ: nhiều món


def test_messages_and_orders(store):
    store.add_message("khoa", "may-coffee", "user", "xin chào")
    assert store.get_messages("khoa", "may-coffee")[-1]["content"] == "xin chào"
    assert store.clear_messages("khoa", "may-coffee") == 1
    order = store.add_order({"username": "khoa", "total": 1000})
    assert order["id"] == "ord-0001"
    assert store.list_orders("khoa")[0]["total"] == 1000


def test_keyword_search(store):
    search = KeywordMenuSearch(store)
    names = [h.dish["name"] for h in search.search("seoul-bbq", "hải sản")]
    assert {"Lẩu Thái hải sản", "Mực lá nướng sa tế", "Tôm sú nướng muối ớt"} <= set(names[:3])
    assert search.search("pho-ha-thanh", "phở gà")[0].dish["id"] == "pho-03"
    cheap = search.search("may-coffee", "bánh", max_price=30000)
    assert cheap and all(h.dish["price"] <= 30000 for h in cheap)
    drinks = search.search("seoul-bbq", "ngọt", category="Đồ uống")
    assert drinks and all(h.dish["category"] == "Đồ uống" for h in drinks)


def test_scorer():
    scorer = ProductScorer(threshold=60)
    full = {
        "name": "Phở bò", "description": "Nước dùng ninh xương 12 tiếng trong và ngọt", "price": 65000,
        "category": "Phở", "ingredients": ["Bánh phở"], "available_time": "Cả ngày", "tags": ["Nóng"],
        "best_paired_with": ["pho-07"],
    }
    assert scorer.score_product(full).score == 100
    weak = scorer.score_product({"name": "Nước lọc", "price": 5000})
    assert not weak.passed and "description" in weak.missing_fields
