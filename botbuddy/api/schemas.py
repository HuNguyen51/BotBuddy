from __future__ import annotations

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=50, examples=["an"])


class ChatRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=50, examples=["an"])
    restaurant_id: str = Field(..., min_length=1, max_length=100, examples=["seoul-bbq"])
    message: str = Field(..., min_length=1, max_length=4000, examples=["Quán có món gì ngọt ngọt không?"])


class ChatResponse(BaseModel):
    message: str
    cart: dict | None = None
    tools: list[dict] = []
