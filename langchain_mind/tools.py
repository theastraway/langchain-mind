"""LangChain tools that give an agent MIND as its long-term memory."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from langchain_mind.client import MindClient, render_context

Section = Literal["soul", "user", "rules", "priorities", "recent"]
Mode = Literal["mix", "hybrid", "global", "local", "naive"]
Status = Literal["open", "in_progress", "blocked", "done"]
Priority = Literal["none", "low", "medium", "high", "urgent"]


def _pick_todo(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "todo_id": t.get("todo_id") or t.get("id"),
        "title": t.get("title"),
        "status": t.get("status"),
        "priority": t.get("priority"),
        "due_date": t.get("due_date"),
        "project_id": t.get("project_id"),
        "project_title": t.get("project_title"),
        "workspace_id": t.get("workspace_id"),
    }


class _MindTool(BaseTool):
    """Shared configuration for MIND tools.

    Pass ``client=MindClient(...)``, or ``api_key`` (and optionally
    ``base_url``); with neither, the ``MIND_API_KEY`` environment variable is used.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: MindClient = Field(exclude=True)
    """The MIND API client."""

    @model_validator(mode="before")
    @classmethod
    def _build_client(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.get("client") is None:
            values = dict(values)
            key = values.pop("api_key", None)
            if isinstance(key, SecretStr):
                key = key.get_secret_value()
            values["client"] = MindClient(api_key=key, base_url=values.pop("base_url", None))
        return values


# -- mind_remember -------------------------------------------------------------
class MindRememberInput(BaseModel):
    """Input for MindRememberTool."""

    content: str = Field(
        min_length=1,
        description="What to remember, written as a complete, self-contained note.",
    )
    title: Optional[str] = Field(default=None, description="Short plain-language title.")
    tags: Optional[list[str]] = Field(default=None, description="Optional tags.")


class MindRememberTool(_MindTool):
    """Store a private entry in MIND (what the MCP ``mind_remember`` tool does).

    Setup:
        .. code-block:: bash

            pip install -U langchain-mind
            export MIND_API_KEY="mind_..."

    Instantiate:
        .. code-block:: python

            from langchain_mind import MindRememberTool

            tool = MindRememberTool()

    Invoke:
        .. code-block:: python

            tool.invoke({"content": "Dana prefers morning meetings."})
    """

    name: str = "mind_remember"
    description: str = (
        "Save something worth remembering to MIND, the user's long-term memory: a "
        "fact, preference, decision, or the outcome of a task. Stored as a private "
        "entry. Write a self-contained note with names and dates so it can be found later."
    )
    args_schema: type[BaseModel] = MindRememberInput

    default_tags: list[str] = Field(default_factory=lambda: ["langchain"])
    """Tags added to every entry this tool stores."""
    folder: Optional[str] = None
    """Folder (id, name or "Parent/Child" path) for entries. Omit and MIND files them."""

    def _body(self, title: Optional[str], tags: Optional[list[str]]) -> dict[str, Any]:
        merged = list(dict.fromkeys([*self.default_tags, *(tags or [])]))
        return {"title": title, "tags": merged, "folder": self.folder}

    @staticmethod
    def _out(res: Any, title: Optional[str]) -> dict[str, Any]:
        res = res if isinstance(res, dict) else {}
        return {
            "stored": True,
            "id": res.get("id") or res.get("entry_id"),
            "title": res.get("title") or title,
        }

    def _run(
        self,
        content: str,
        title: Optional[str] = None,
        tags: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = self.client.create_entry(content, **self._body(title, tags))
        return self._out(res, title)

    async def _arun(
        self,
        content: str,
        title: Optional[str] = None,
        tags: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = await self.client.acreate_entry(content, **self._body(title, tags))
        return self._out(res, title)


# -- mind_query ----------------------------------------------------------------
class MindQueryInput(BaseModel):
    """Input for MindQueryTool."""

    query: str = Field(min_length=1, description="A specific, full-sentence question.")
    mode: Optional[Mode] = Field(
        default=None,
        description=(
            "Search mode. Omit for the server default. naive = text passages, "
            "local = one entity, global = themes, mix = most complete."
        ),
    )
    max_context_tokens: Optional[int] = Field(
        default=None, ge=1000, le=30000, description="Ceiling on retrieved context."
    )


class MindQueryTool(_MindTool):
    """Search the MIND knowledge graph. Retrieve-only, so it spends no MIND credits.

    Instantiate:
        .. code-block:: python

            from langchain_mind import MindQueryTool

            tool = MindQueryTool()

    Invoke:
        .. code-block:: python

            tool.invoke({"query": "What does Dana prefer for meetings?"})
    """

    name: str = "mind_query"
    description: str = (
        "Search MIND, the user's long-term memory and knowledge graph (people, "
        "projects, decisions, past outcomes). Call this before answering questions "
        "about the user's world. Ask a specific, full-sentence question. Returns "
        "retrieved context for you to read; an empty result means the query missed, "
        "not that the thing does not exist."
    )
    args_schema: type[BaseModel] = MindQueryInput

    def _body(self, mode: Optional[str], max_context_tokens: Optional[int]) -> dict[str, Any]:
        return {
            "retrieve_only": True,
            "mode": mode,
            "max_context_tokens": max_context_tokens or 8000,
        }

    @staticmethod
    def _out(res: Any) -> dict[str, Any]:
        res = res if isinstance(res, dict) else {"response": res}
        return {"context": res.get("response") or "", "sources": res.get("sources") or []}

    def _run(
        self,
        query: str,
        mode: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        return self._out(self.client.query(query, **self._body(mode, max_context_tokens)))

    async def _arun(
        self,
        query: str,
        mode: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = await self.client.aquery(query, **self._body(mode, max_context_tokens))
        return self._out(res)


# -- mind_context --------------------------------------------------------------
class MindContextInput(BaseModel):
    """Input for MindContextTool."""

    sections: Optional[list[Section]] = Field(
        default=None, description="Sections to load. Defaults to all five."
    )
    for_task: Optional[str] = Field(
        default=None, description="One or two sentences on the task, to steer retrieval."
    )
    max_tokens: Optional[int] = Field(
        default=None, ge=200, le=50000, description="Soft size ceiling (default 6000)."
    )


class MindContextTool(_MindTool):
    """Load the user's identity, rules, priorities and recent activity from MIND.

    Instantiate:
        .. code-block:: python

            from langchain_mind import MindContextTool

            tool = MindContextTool()

    Invoke:
        .. code-block:: python

            tool.invoke({"sections": ["user", "priorities"]})
    """

    name: str = "mind_context"
    description: str = (
        "Load the user's persistent context from MIND: identity, operating rules, "
        "current priorities and recent activity. Call once at the start of a task. "
        "Pass only the sections you need."
    )
    args_schema: type[BaseModel] = MindContextInput

    def _run(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = self.client.context(sections=sections, for_task=for_task, max_tokens=max_tokens)
        return {"context": render_context(res)}

    async def _arun(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = await self.client.acontext(
            sections=sections, for_task=for_task, max_tokens=max_tokens
        )
        return {"context": render_context(res)}


# -- mind_list_todos -----------------------------------------------------------
class MindListTodosInput(BaseModel):
    """Input for MindListTodosTool."""

    project_id: Optional[str] = Field(default=None, description="Filter by project.")
    workspace_id: Optional[str] = Field(default=None, description="Filter by workspace.")
    status: Optional[Status] = Field(default=None, description="Filter by status.")
    q: Optional[str] = Field(default=None, description="Text filter.")
    limit: Optional[int] = Field(default=None, ge=1, le=100, description="Max results.")


class MindListTodosTool(_MindTool):
    """List the user's to-dos in MIND."""

    name: str = "mind_list_todos"
    description: str = (
        "List the user's to-dos in MIND. Filter by project, workspace, status or text."
    )
    args_schema: type[BaseModel] = MindListTodosInput

    @staticmethod
    def _params(**kw: Any) -> dict[str, Any]:
        kw["limit"] = kw.get("limit") or 25
        return kw

    @staticmethod
    def _out(res: Any) -> dict[str, Any]:
        res = res if isinstance(res, dict) else {}
        todos = res.get("todos") or []
        total = res.get("total")
        return {
            "todos": [_pick_todo(t) for t in todos],
            "total": total if total is not None else len(todos),
        }

    def _run(
        self,
        project_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        status: Optional[str] = None,
        q: Optional[str] = None,
        limit: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        params = self._params(
            project_id=project_id, workspace_id=workspace_id, status=status, q=q, limit=limit
        )
        return self._out(self.client.list_todos(**params))

    async def _arun(
        self,
        project_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        status: Optional[str] = None,
        q: Optional[str] = None,
        limit: Optional[int] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        params = self._params(
            project_id=project_id, workspace_id=workspace_id, status=status, q=q, limit=limit
        )
        return self._out(await self.client.alist_todos(**params))


# -- mind_create_todo ----------------------------------------------------------
class MindCreateTodoInput(BaseModel):
    """Input for MindCreateTodoTool."""

    project_id: str = Field(min_length=1, description="Project to add the to-do to.")
    title: str = Field(min_length=1, description="To-do title.")
    description: Optional[str] = Field(default=None, description="Optional details.")
    priority: Optional[Priority] = Field(default=None, description="Priority.")
    due_date: Optional[str] = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Due date, YYYY-MM-DD."
    )


class MindCreateTodoTool(_MindTool):
    """Create a to-do inside a MIND project."""

    name: str = "mind_create_todo"
    description: str = (
        "Create a to-do inside a MIND project. Needs a project_id: get one from "
        "mind_list_projects or mind_list_todos."
    )
    args_schema: type[BaseModel] = MindCreateTodoInput

    def _run(
        self,
        project_id: str,
        title: str,
        description: Optional[str] = None,
        priority: Optional[str] = None,
        due_date: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = self.client.create_todo(
            project_id, title, description=description, priority=priority, due_date=due_date
        )
        return {"created": True, **_pick_todo(res if isinstance(res, dict) else {})}

    async def _arun(
        self,
        project_id: str,
        title: str,
        description: Optional[str] = None,
        priority: Optional[str] = None,
        due_date: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        res = await self.client.acreate_todo(
            project_id, title, description=description, priority=priority, due_date=due_date
        )
        return {"created": True, **_pick_todo(res if isinstance(res, dict) else {})}


# -- mind_list_projects --------------------------------------------------------
class MindListProjectsInput(BaseModel):
    """Input for MindListProjectsTool."""

    workspace_id: Optional[str] = Field(
        default=None, description="Workspace to list. Omit to list across all workspaces."
    )


def _projects(ids: list[str], lists: list[Any]) -> dict[str, Any]:
    out = []
    for ws, lst in zip(ids, lists, strict=True):
        for p in (lst or {}).get("projects") or []:
            out.append(
                {
                    "project_id": p.get("project_id") or p.get("item_id") or p.get("id"),
                    "title": p.get("title"),
                    "status": p.get("status"),
                    "workspace_id": ws,
                }
            )
    return {"projects": out}


def _workspace_ids(res: Any) -> list[str]:
    return [w["workspace_id"] for w in ((res or {}).get("workspaces") or [])[:20]]


class MindListProjectsTool(_MindTool):
    """List projects in the user's MIND workspaces, with their project_id."""

    name: str = "mind_list_projects"
    description: str = (
        "List projects in the user's MIND workspaces, with their project_id. Omit "
        "workspace_id to list across all workspaces."
    )
    args_schema: type[BaseModel] = MindListProjectsInput

    def _run(
        self,
        workspace_id: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        ids = [workspace_id] if workspace_id else _workspace_ids(self.client.list_workspaces())
        return _projects(ids, [self.client.list_projects(i) for i in ids])

    async def _arun(
        self,
        workspace_id: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> dict[str, Any]:
        if workspace_id:
            ids = [workspace_id]
        else:
            ids = _workspace_ids(await self.client.alist_workspaces())
        lists = await asyncio.gather(*(self.client.alist_projects(i) for i in ids))
        return _projects(ids, list(lists))
