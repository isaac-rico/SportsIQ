"""User-managed bookmarks via the Supabase Data API and row-level security."""

from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from database import service_settings

router = APIRouter(prefix="/saved", tags=["Saved answers"])
bearer = HTTPBearer()


class Bookmark(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=5000)
    citation_ids: list[str] = Field(min_length=1, max_length=3)


def send(method, auth, **kwargs):
    settings = service_settings("SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY")
    if settings is None:
        raise HTTPException(503, "Saved answers are disabled.")
    url, key = settings
    headers = {"apikey": key, "Authorization": f"Bearer {auth.credentials}"}
    try:
        response = httpx.request(
            method, f"{url}/rest/v1/sportsiq_saved_answers", headers=headers, timeout=10, **kwargs
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            raise HTTPException(401, "Sign in to access saved answers.") from exc
        raise HTTPException(503, "Saved answers unavailable.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, "Saved answers unavailable.") from exc
    return response


@router.post("", status_code=201)
def save(bookmark: Bookmark, auth: HTTPAuthorizationCredentials = Depends(bearer)):
    send("POST", auth, json=bookmark.model_dump())
    return {"saved": True}


@router.get("")
def recent(auth: HTTPAuthorizationCredentials = Depends(bearer)):
    params = {"select": "id,question,answer,citation_ids,created_at", "order": "created_at.desc", "limit": 50}
    return send("GET", auth, params=params).json()


@router.delete("/{item_id}", status_code=204)
def remove(item_id: UUID, auth: HTTPAuthorizationCredentials = Depends(bearer)):
    send("DELETE", auth, params={"id": f"eq.{item_id}"})
