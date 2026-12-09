"""Unit tests with a mocked MIND API (httpx.MockTransport). No network."""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx
import pytest
from pydantic import ValidationError

from langchain_mind import (
    MindApiError,
    MindClient,
    MindContextTool,
    MindCreateTodoTool,
    MindListProjectsTool,
    MindListTodosTool,
    MindQueryTool,
    MindRememberTool,
    MindToolkit,
    aload_mind_context,
    load_mind_context,
    render_context,
)

KEY = "mind_test_key"
Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self.routes = routes
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        body = self.routes.get((request.method, request.url.path))
        if body is None:
            return httpx.Response(404, text="not found")
        if isinstance(body, httpx.Response):
            return body
        return httpx.Response(200, json=body)

    def body(self, i: int = -1) -> Any:
        return json.loads(self.calls[i].content or b"null")


def make_client(rec: Recorder) -> MindClient:
    return MindClient(
        api_key=KEY,
        base_url="https://mind.test/",
        transport=httpx.MockTransport(rec),
        async_transport=httpx.MockTransport(rec),
    )


CONTEXT = {
    "sections": [
        {
            "section": "user",
            "status": "ok",
            "items": [{"text": "Dana is a PM", "date": "2026-12-01"}],
        },
        {"section": "rules", "status": "ok", "items": []},
        {"section": "recent", "status": "ok", "items": [{"text": " Shipped beta "}]},
    ]
}


def test_client_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MIND API key"):
        MindClient()


def test_client_reads_env_and_hides_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_API_KEY", "mind_from_env")
    monkeypatch.setenv("MIND_BASE_URL", "https://example.test/")
    c = MindClient()
    assert c.base_url == "https://example.test"
    assert "mind_from_env" not in repr(c)


def test_headers_and_error() -> None:
    rec = Recorder({("GET", "/developer/v1/todos"): httpx.Response(401, text="bad key")})
    c = make_client(rec)
    with pytest.raises(MindApiError) as exc:
        c.list_todos()
    assert exc.value.status == 401
    req = rec.calls[0]
    assert req.headers["X-API-Key"] == KEY
    assert req.headers["User-Agent"].startswith("langchain-mind/")


def test_remember_posts_entry() -> None:
    rec = Recorder({("POST", "/developer/v1/entries"): {"id": "e1", "title": "Pref"}})
    tool = MindRememberTool(client=make_client(rec), folder="Agents")
    out = tool.invoke({"content": "Dana likes mornings", "tags": ["pref", "langchain"]})
    assert out == {"stored": True, "id": "e1", "title": "Pref"}
    assert rec.body() == {
        "content": "Dana likes mornings",
        "tags": ["langchain", "pref"],
        "folder": "Agents",
    }


async def test_remember_async() -> None:
    rec = Recorder({("POST", "/developer/v1/entries"): {"entry_id": "e2"}})
    tool = MindRememberTool(client=make_client(rec))
    out = await tool.ainvoke({"content": "x", "title": "T"})
    assert out == {"stored": True, "id": "e2", "title": "T"}
    assert rec.body()["title"] == "T"


def test_query_is_retrieve_only() -> None:
    rec = Recorder({("POST", "/developer/v1/query"): {"response": "ctx", "sources": ["[1] a"]}})
    tool = MindQueryTool(client=make_client(rec))
    out = tool.invoke({"query": "What does Dana like?", "mode": "mix"})
    assert out == {"context": "ctx", "sources": ["[1] a"]}
    assert rec.body() == {
        "query": "What does Dana like?",
        "retrieve_only": True,
        "mode": "mix",
        "max_context_tokens": 8000,
    }


async def test_query_async_no_sources() -> None:
    rec = Recorder({("POST", "/developer/v1/query"): {"response": "", "sources": None}})
    out = await MindQueryTool(client=make_client(rec)).ainvoke({"query": "q"})
    assert out == {"context": "", "sources": []}


def test_context_renders_sections() -> None:
    rec = Recorder({("POST", "/developer/v1/context"): CONTEXT})
    out = MindContextTool(client=make_client(rec)).invoke({"sections": ["user", "recent"]})
    assert out["context"] == "## USER\n- Dana is a PM [2026-12-01]\n\n## RECENT\n- Shipped beta"
    assert rec.body() == {"sections": ["user", "recent"]}


def test_render_context_empty() -> None:
    assert render_context(None) == ""
    assert render_context({"sections": []}) == ""


def test_list_todos_filters_and_shapes() -> None:
    todo = {"id": "t1", "title": "Ship", "status": "open", "project_id": "p1", "extra": 1}
    rec = Recorder({("GET", "/developer/v1/todos"): {"todos": [todo]}})
    out = MindListTodosTool(client=make_client(rec)).invoke({"project_id": "p1"})
    assert out["total"] == 1
    assert out["todos"][0]["todo_id"] == "t1"
    assert "extra" not in out["todos"][0]
    assert dict(rec.calls[0].url.params) == {"project_id": "p1", "limit": "25"}


def test_create_todo() -> None:
    rec = Recorder({("POST", "/developer/v1/todos"): {"todo_id": "t9", "title": "New"}})
    out = MindCreateTodoTool(client=make_client(rec)).invoke(
        {"project_id": "p1", "title": "New", "priority": "low", "due_date": "2026-12-31"}
    )
    assert out["created"] is True and out["todo_id"] == "t9"
    assert rec.body() == {
        "project_id": "p1",
        "title": "New",
        "priority": "low",
        "due_date": "2026-12-31",
    }


def test_create_todo_validates_date() -> None:
    rec = Recorder({})
    with pytest.raises(ValidationError):
        MindCreateTodoTool(client=make_client(rec)).invoke(
            {"project_id": "p1", "title": "x", "due_date": "tomorrow"}
        )
    assert rec.calls == []


def test_list_projects_across_workspaces() -> None:
    rec = Recorder(
        {
            ("GET", "/developer/v1/workspaces"): {
                "workspaces": [{"workspace_id": "w1"}, {"workspace_id": "w2"}]
            },
            ("GET", "/developer/v1/workspaces/w1/projects"): {
                "projects": [{"item_id": "p1", "title": "A", "status": "active"}]
            },
            ("GET", "/developer/v1/workspaces/w2/projects"): {"projects": []},
        }
    )
    out = MindListProjectsTool(client=make_client(rec)).invoke({})
    assert out == {
        "projects": [{"project_id": "p1", "title": "A", "status": "active", "workspace_id": "w1"}]
    }


async def test_list_projects_async_single_workspace() -> None:
    rec = Recorder(
        {("GET", "/developer/v1/workspaces/w1/projects"): {"projects": [{"project_id": "p2"}]}}
    )
    out = await MindListProjectsTool(client=make_client(rec)).ainvoke({"workspace_id": "w1"})
    assert out["projects"][0]["project_id"] == "p2"
    assert len(rec.calls) == 1


def test_toolkit_tools_share_client() -> None:
    rec = Recorder({})
    client = make_client(rec)
    tools = MindToolkit(client=client).get_tools()
    assert [t.name for t in tools] == [
        "mind_remember",
        "mind_query",
        "mind_context",
        "mind_list_todos",
        "mind_create_todo",
        "mind_list_projects",
    ]
    assert all(t.client is client for t in tools)  # type: ignore[attr-defined]
    assert len(MindToolkit(client=client, include_todos=False).get_tools()) == 3


def test_toolkit_from_api_key() -> None:
    tk = MindToolkit(api_key="mind_x", base_url="https://b.test")
    assert tk.client.base_url == "https://b.test"


def test_tool_schema_for_model() -> None:
    schema = MindQueryTool(api_key="mind_x").tool_call_schema.model_json_schema()
    assert schema["required"] == ["query"]
    assert "mode" in schema["properties"]


def test_load_mind_context() -> None:
    rec = Recorder({("POST", "/developer/v1/context"): CONTEXT})
    out = load_mind_context("SYS", client=make_client(rec), for_task="plan week")
    assert out.startswith("<mind_context>") and out.endswith("</mind_context>\n\nSYS")
    assert rec.body() == {"for_task": "plan week"}


async def test_aload_mind_context_fail_open_and_closed() -> None:
    rec = Recorder({("POST", "/developer/v1/context"): httpx.Response(500, text="down")})
    assert await aload_mind_context("SYS", client=make_client(rec)) == "SYS"
    with pytest.raises(MindApiError):
        await aload_mind_context("SYS", client=make_client(rec), fail_open=False)
