# botbuddy

**botbuddy** là dự án nghiên cứu cá nhân về AI agent: một trợ lý tư vấn và gọi món cho quán ăn, quán cà phê (F&B). Khách đăng nhập bằng username, chọn quán, rồi nói chuyện bằng tiếng Việt tự nhiên. Agent tự tìm món, giải thích món, gợi ý món ăn kèm, ghi món vào giỏ, tính tiền, áp voucher, chia hoá đơn và chốt đơn.

- Agent: **LangGraph** (`StateGraph` + `ToolNode`, vòng lặp ReAct)
- LLM: **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`) qua `langchain-google-genai`
- Dữ liệu: file **JSON mock** trong `data/` (khách, quán, menu, tin nhắn, đơn hàng)
- Giao diện: web app tối màu, đen trắng, chạy cùng server FastAPI

---

## Demo

![Các màn hình của botbuddy](assets/botbuddy-ui-screens.png)

*Từ trái sang: đăng nhập bằng username, chọn quán, màn hình chat với câu hỏi gợi ý, và menu của quán.*

![Chat với agent](assets/botbuddy-ui-chat.png)

*Một lượt chat: agent gợi ý món ngọt, thêm món vào giỏ và tính tổng tiền (đã gồm phí phục vụ và VAT).*

---

## Chạy nhanh

Yêu cầu: Python 3.11+ và [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Cài thư viện
uv sync

# 2. Khai báo API key Gemini (tạo key tại https://aistudio.google.com/apikey)
cp .env.example .env
#    rồi mở .env và điền GOOGLE_API_KEY=...

# 3. Kiểm tra key + model + gọi tool + chạy thử 1 lượt agent
uv run python scripts/check_gemini.py

# 4. Chạy server và mở http://localhost:8000
uv run python main.py
```

Tài khoản mẫu để đăng nhập: `an`, `linh`, `minh`, `trang`, `khoa`.

### Script kiểm tra Gemini

`scripts/check_gemini.py` chạy 3 bước và dừng ở bước đầu tiên bị lỗi, kèm gợi ý cách sửa:

| Bước | Kiểm tra | Lỗi thường gặp |
|---|---|---|
| 1 | Gọi model một câu đơn giản | Sai key, sai tên model, hết quota |
| 2 | Gọi model có bind tool | Model không hỗ trợ / không gọi tool |
| 3 | Chạy một lượt agent botbuddy thật (trên bản sao tạm của `data/`) | Lỗi graph / tool |

Cả 3 bước OK thì giao diện chat chạy được. Tuỳ chọn: `--quick` (chỉ bước 1-2), `--model <tên model>` (thử model khác, vd `gemini-2.5-flash-lite`).

---

## botbuddy làm được gì

| Nhóm | Tool | Mô tả |
|---|---|---|
| Menu | `search_menu` | Tìm món theo mô tả / khẩu vị, lọc theo danh mục và giá tối đa |
| | `get_menu` | Xem menu, theo danh mục |
| | `get_dish_detail` | Chi tiết món: giá, nguyên liệu, đặc điểm, còn/hết |
| | `get_recommendations` | Gợi ý món ăn kèm dựa trên `best_paired_with` |
| Giỏ hàng | `add_to_cart`, `remove_from_cart` | Gọi món (kèm ghi chú cho bếp), bớt / bỏ món |
| Tính tiền | `view_bill` | Tạm tính, giảm giá, phí phục vụ, VAT, tổng cộng |
| | `apply_voucher` | Áp / bỏ mã giảm giá của quán |
| | `split_bill` | Chia đều hoá đơn cho nhiều người |
| | `checkout` | Chốt đơn, ghi vào `data/orders.json`, làm trống giỏ |
| Khác | `get_restaurant_info` | Địa chỉ, giờ mở cửa, phí, voucher |
| | `calculator` | Tính biểu thức số học (an toàn, không dùng `eval`) |

Một số điểm thiết kế:

- **Tách dữ liệu theo quán và khách**: `restaurant_id` và `username` được truyền qua `config["configurable"]`, LLM không nhìn thấy và không cần điền.
- **Giỏ hàng nằm trong state của graph** (`cart`, `voucher`), lưu theo `thread_id = "<username>:<restaurant_id>"`. Tool cập nhật giỏ bằng `Command` và một reducer cộng dồn thao tác, nên khi Gemini gọi nhiều `add_to_cart` song song thì không bị ghi đè nhau.
- **Tiền luôn được tính bằng code** (`botbuddy/agent/billing.py`), không để LLM tự nhẩm.
- **System prompt được tạo lại mỗi lượt**, có tên quán, tên khách, giờ hiện tại và tóm tắt giỏ hàng.
- Tool nhận được cả **ID hoặc tên món** (có dấu hay không dấu đều được).

## Cách hoạt động

```text
Giao diện web ──POST /api/chat/stream──► ChatService ──► LangGraph
                                                         │
             START ──► agent (Gemini + tools) ──có tool_calls──► tools (ToolNode)
                          ▲                                        │
                          └────────────────────────────────────────┘
                          │ không còn tool_calls
                          ▼
                         END   → stream token / tool / giỏ hàng về giao diện (SSE)
```

Mỗi lượt chat:

1. `ChatService` kiểm tra khách và quán, ghi tin nhắn vào `data/messages.json`.
2. Nếu graph chưa có state cho cuộc trò chuyện (vd: server vừa khởi động lại), lịch sử trong `messages.json` được nạp lại để agent vẫn nhớ ngữ cảnh.
3. Graph chạy, các event được stream về giao diện: `tool_start`, `tool_end`, `token`, `cart`, `done`, `error`.

## Cấu trúc thư mục

```text
botbuddy/
├── botbuddy/                 # Code chính
│   ├── config.py             # Đọc configs/config.yaml + .env
│   ├── llm.py                # Tạo ChatGoogleGenerativeAI (Gemini)
│   ├── store.py              # DataStore: đọc/ghi các file JSON trong data/
│   ├── text.py               # Bỏ dấu tiếng Việt, định dạng tiền
│   ├── logger.py
│   ├── search/
│   │   ├── keyword.py        # Tìm món theo từ khoá (mặc định)
│   │   ├── semantic.py       # Tìm theo ngữ nghĩa: Vietnamese_Embedding + Qdrant (tuỳ chọn)
│   │   └── scorer.py         # Chấm điểm chất lượng dữ liệu món trước khi index
│   ├── agent/
│   │   ├── state.py          # State của graph: messages, cart, voucher
│   │   ├── tools.py          # Tất cả tool
│   │   ├── billing.py        # Tính hoá đơn
│   │   ├── prompts.py        # System prompt
│   │   ├── graph.py          # Dựng StateGraph
│   │   └── service.py        # ChatService: stream, lịch sử, giỏ hàng, reset
│   └── api/
│       ├── app.py            # FastAPI + phục vụ giao diện web
│       └── schemas.py
├── web/                      # Giao diện: index.html, style.css, app.js (không cần build)
├── data/                     # Dữ liệu mock (JSON)
├── configs/config.yaml
├── scripts/
│   ├── check_gemini.py       # Kiểm tra API key / model / tool calling / agent
│   └── build_semantic_index.py
├── tests/                    # pytest, dùng model giả lập nên không cần API key
├── notebook.ipynb            # Chạy thử agent từng bước
├── main.py                   # Chạy server
├── langgraph.json            # Dùng với LangGraph Studio (`langgraph dev`)
├── Dockerfile
├── .env.example
└── pyproject.toml
```

## Dữ liệu mock

| File | Nội dung |
|---|---|
| `data/customers.json` | Khách hàng: `username`, `name` |
| `data/restaurants.json` | Quán: tên, loại hình, địa chỉ, giờ mở cửa, `service_charge_rate`, `vat_rate`, danh sách voucher |
| `data/menus/<restaurant_id>.json` | Menu từng quán: `id`, `name`, `category`, `price`, `description`, `ingredients`, `tags`, `available_time`, `best_paired_with`, `is_available` |
| `data/messages.json` | Lịch sử chat: `username`, `restaurant_id`, `role` (user / assistant), `content`, `created_at` |
| `data/orders.json` | Đơn hàng tạo ra khi khách chốt đơn |

Hiện có 3 quán: **Seoul BBQ House** (nướng Hàn Quốc, 21 món, phí phục vụ 5%), **Phở Hà Thành** (16 món) và **Mây Coffee** (15 món). Muốn thêm quán: thêm một mục vào `restaurants.json` và tạo `data/menus/<id>.json`.

## Cấu hình

`configs/config.yaml`:

| Khoá | Mặc định | Ghi chú |
|---|---|---|
| `llm.model` | `gemini-3.5-flash-lite` | Ghi đè bằng biến môi trường `GEMINI_MODEL` |
| `llm.temperature` | `null` | Để Gemini dùng mặc định (Google khuyên vậy với Gemini 3.x) |
| `agent.recursion_limit` | `25` | Số bước tối đa của graph trong một lượt |
| `agent.max_history_messages` | `30` | Số tin nhắn gần nhất gửi cho LLM |
| `search.mode` | `keyword` | `keyword` hoặc `semantic`, ghi đè bằng `BOTBUDDY_SEARCH_MODE` |

### Tìm kiếm theo ngữ nghĩa (tuỳ chọn)

Mặc định dùng keyword search (so khớp không dấu theo tên, tag, danh mục, nguyên liệu, mô tả) để chạy được ngay, không phải tải model. Có thể bật lại luồng embedding cũ trong notebook:

```bash
uv sync --extra semantic                          # sentence-transformers + qdrant-client
BOTBUDDY_SEARCH_MODE=semantic uv run python scripts/build_semantic_index.py
```

Model `AITeamVN/Vietnamese_Embedding` khoảng 2GB, tải lần đầu từ Hugging Face. Index lưu ở `data/.qdrant/`. Món có điểm chất lượng dữ liệu dưới `semantic.quality_threshold` (mặc định 60) sẽ không được index.

## API

Swagger: `http://localhost:8000/docs`

| Method | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/health` | Trạng thái, model, có API key hay chưa |
| POST | `/api/login` | `{"username": "an"}` → thông tin khách |
| GET | `/api/restaurants` | Danh sách quán |
| GET | `/api/restaurants/{id}/menu` | Menu của quán |
| GET | `/api/chat/history?username=&restaurant_id=` | Lịch sử chat |
| POST | `/api/chat/stream` | Chat dạng SSE |
| POST | `/api/chat` | Chat, trả về một lần |
| GET | `/api/cart?username=&restaurant_id=` | Giỏ hàng + hoá đơn |
| DELETE | `/api/chat?username=&restaurant_id=` | Xoá lịch sử, giỏ hàng |
| GET | `/api/orders?username=` | Đơn hàng của khách |

```bash
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"username": "an", "restaurant_id": "seoul-bbq", "message": "Có món gì ngọt ngọt không?"}'
```

## Test

```bash
uv run pytest
```

Test dùng một chat model giả lập (`tests/conftest.py`) để kiểm tra graph, tool, tính tiền và API mà không cần gọi Gemini.

## Chạy bằng Docker

```bash
docker build -t botbuddy .
docker run --env-file .env -p 8000:8000 botbuddy
```

## Giới hạn hiện tại

- State của graph (giỏ hàng, voucher) lưu trong RAM (`InMemorySaver`). Khởi động lại server thì lịch sử chat vẫn còn (nạp từ `messages.json`) nhưng giỏ hàng bị mất.
- Đăng nhập chỉ bằng username, không có mật khẩu: phù hợp để demo, không dùng cho thật.
- Dữ liệu là file JSON, ghi tuần tự bằng khoá trong một tiến trình. Chạy nhiều worker cùng lúc thì nên chuyển `DataStore` sang database.

## Hướng phát triển

- [ ] Lưu state lâu dài (vd: `langgraph-checkpoint-sqlite`).
- [ ] Tìm kiếm hybrid: kết hợp keyword và semantic.
- [ ] Trang quản lý cho chủ quán: sửa menu, xem đơn.
