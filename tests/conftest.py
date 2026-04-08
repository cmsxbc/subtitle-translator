from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "srt"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


def make_ok_response(payload: list[dict[str, str]], prefix: str = "翻译") -> str:
    translations = [{"id": p["id"], "text": f"{prefix}{p['id']}"} for p in payload]
    return json.dumps({"translations": translations}, ensure_ascii=False)


def make_ollama_response(content: str) -> httpx.Response:
    body = json.dumps(
        {
            "model": "test",
            "message": {"role": "assistant", "content": content},
            "done": True,
        }
    )
    return httpx.Response(200, json=json.loads(body))


def make_llamacpp_response(content: str) -> httpx.Response:
    body = json.dumps(
        {
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }
    )
    return httpx.Response(200, json=json.loads(body))
