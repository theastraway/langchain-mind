"""Live smoke test against the real MIND API.

Skipped unless MIND_TEST_API_KEY is set. Use a key for a throwaway test account,
never a personal or admin key. Everything it creates (an entry, a project and a
to-do) is deleted at the end.

    MIND_TEST_API_KEY=mind_... pytest tests/integration_tests -m live
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest

from langchain_mind import MindClient, MindToolkit, aload_mind_context, load_mind_context

API_KEY = os.environ.get("MIND_TEST_API_KEY")
BASE_URL = os.environ.get("MIND_BASE_URL")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="MIND_TEST_API_KEY not set"),
]


@pytest.fixture(scope="module")
def client() -> MindClient:
    return MindClient(api_key=API_KEY, base_url=BASE_URL)


@pytest.fixture(scope="module")
def created(client: MindClient) -> Iterator[dict[str, str]]:
    ids: dict[str, str] = {}
    yield ids
    errors = []
    if ids.get("todo"):
        try:
            client.delete_todo(ids["todo"])
        except Exception as e:  # noqa: BLE001
            errors.append(f"todo: {e}")
    if ids.get("project"):
        try:
            client.request("DELETE", f"/developer/v1/life/items/{ids['project']}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"project: {e}")
    if ids.get("entry"):
        try:
            client.delete_entry(ids["entry"])
        except Exception as e:  # noqa: BLE001
            errors.append(f"entry: {e}")
    assert not errors, f"cleanup failed: {errors}"


@pytest.fixture(scope="module")
def tools(client: MindClient) -> dict:
    tk = MindToolkit(client=client, default_tags=["langchain", "smoke-test"])
    return {t.name: t for t in tk.get_tools()}


MARKER = f"langchain-mind smoke {int(time.time())}"


def test_remember(tools: dict, created: dict) -> None:
    out = tools["mind_remember"].invoke(
        {"content": f"{MARKER}: the test user prefers Neovim.", "title": MARKER}
    )
    assert out["stored"] is True and out["id"]
    created["entry"] = str(out["id"])


async def test_query_async(tools: dict) -> None:
    out = await tools["mind_query"].ainvoke(
        {"query": "Which editor does the test user prefer?", "max_context_tokens": 2000}
    )
    assert isinstance(out["context"], str)
    assert isinstance(out["sources"], list)


async def test_context(tools: dict, client: MindClient) -> None:
    out = tools["mind_context"].invoke({"sections": ["user", "recent"], "max_tokens": 800})
    assert isinstance(out["context"], str)
    system = load_mind_context(
        "SYS", client=client, sections=["recent"], max_tokens=500, fail_open=False
    )
    assert system.endswith("SYS")
    asystem = await aload_mind_context("SYS", client=client, sections=["recent"], fail_open=False)
    assert asystem.endswith("SYS")


def test_projects_and_todos(tools: dict, client: MindClient, created: dict) -> None:
    ws = client.list_workspaces()["workspaces"][0]["workspace_id"]
    project = client.request(
        "POST",
        "/developer/v1/life/items",
        {"title": MARKER, "workspace_id": ws, "item_type": "project"},
    )
    created["project"] = project["item_id"]

    projects = tools["mind_list_projects"].invoke({})
    assert created["project"] in [p["project_id"] for p in projects["projects"]]

    todo = tools["mind_create_todo"].invoke(
        {"project_id": created["project"], "title": f"{MARKER} to-do", "priority": "low"}
    )
    assert todo["created"] is True
    created["todo"] = str(todo["todo_id"])

    listed = tools["mind_list_todos"].invoke({"project_id": created["project"]})
    assert created["todo"] in [t["todo_id"] for t in listed["todos"]]
