"""
FastAPI app: API cho giao diện chat + phục vụ giao diện web tĩnh ở `/`.

Chạy:  uv run python main.py   (hoặc: uv run uvicorn botbuddy.api.app:app --reload)
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from botbuddy.agent.service import ChatError, ChatService
from botbuddy.api.schemas import ChatRequest, ChatResponse, LoginRequest
from botbuddy.config import PROJECT_ROOT, get_settings
from botbuddy.logger import setup_logging

logger = logging.getLogger(__name__)
WEB_DIR = PROJECT_ROOT / "web"


def create_app(service: ChatService | None = None) -> FastAPI:
    settings = get_settings()
    setup_logging(settings.logging.level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or ChatService(settings)
        logger.info(
            "botbuddy sẵn sàng: model=%s, search=%s, API key=%s",
            settings.llm.model, settings.search.mode, "có" if settings.google_api_key else "CHƯA CÓ",
        )
        yield

    app = FastAPI(title="botbuddy API", version="0.2.0", lifespan=lifespan)

    def svc(request: Request) -> ChatService:
        return request.app.state.service

    def check(request: Request, username: str, restaurant_id: str | None = None) -> ChatService:
        s = svc(request)
        try:
            if restaurant_id is None:
                if not s.store.get_customer(username):
                    raise ChatError(f"Không tìm thấy khách hàng '{username}'.")
            else:
                s.validate(username, restaurant_id)
        except ChatError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return s

    # ------------------------------ System ------------------------------

    @app.get("/api/health", tags=["System"])
    async def health():
        return {
            "status": "ok",
            "service": "botbuddy",
            "model": settings.llm.model,
            "search_mode": settings.search.mode,
            "api_key_configured": bool(settings.google_api_key),
        }

    # ------------------------------ Khách & quán ------------------------------

    @app.post("/api/login", tags=["Customer"])
    async def login(body: LoginRequest, request: Request):
        customer = svc(request).store.get_customer(body.username)
        if not customer:
            raise HTTPException(status_code=404, detail="Username không tồn tại.")
        return customer

    @app.get("/api/restaurants", tags=["Restaurant"])
    async def restaurants(request: Request):
        return [
            {k: r.get(k) for k in ("id", "name", "cuisine", "description", "address", "opening_hours")}
            for r in svc(request).store.list_restaurants()
        ]

    @app.get("/api/restaurants/{restaurant_id}/menu", tags=["Restaurant"])
    async def menu(restaurant_id: str, request: Request):
        s = svc(request)
        if not s.store.get_restaurant(restaurant_id):
            raise HTTPException(status_code=404, detail="Không tìm thấy quán.")
        return s.store.get_menu(restaurant_id)

    @app.get("/api/orders", tags=["Customer"])
    async def orders(request: Request, username: str = Query(...)):
        return check(request, username).store.list_orders(username)

    # ------------------------------ Chat ------------------------------

    @app.get("/api/chat/history", tags=["Chat"])
    async def history(request: Request, username: str = Query(...), restaurant_id: str = Query(...)):
        return check(request, username, restaurant_id).history(username, restaurant_id)

    @app.delete("/api/chat", tags=["Chat"])
    async def reset(request: Request, username: str = Query(...), restaurant_id: str = Query(...)):
        await check(request, username, restaurant_id).reset(username, restaurant_id)
        return {"status": "ok"}

    @app.get("/api/cart", tags=["Chat"])
    async def cart(request: Request, username: str = Query(...), restaurant_id: str = Query(...)):
        return await check(request, username, restaurant_id).get_cart(username, restaurant_id)

    @app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    async def chat(body: ChatRequest, request: Request):
        s = check(request, body.username, body.restaurant_id)
        try:
            return await s.chat(body.username, body.restaurant_id, body.message)
        except ChatError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e

    @app.post("/api/chat/stream", tags=["Chat"])
    async def chat_stream(body: ChatRequest, request: Request):
        """Server-Sent Events: mỗi dòng `data: {...}` là một event (token, tool_start, tool_end, cart, done, error)."""
        s = check(request, body.username, body.restaurant_id)

        async def events():
            async for event in s.stream(body.username, body.restaurant_id, body.message):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------ Web UI ------------------------------

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(Path(WEB_DIR) / "index.html")

    return app


app = create_app()
