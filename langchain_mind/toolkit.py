"""MindToolkit and a helper that puts MIND context into a system prompt."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict, Field, SecretStr, model_validator

from langchain_mind.client import MindClient, render_context
from langchain_mind.tools import (
    MindContextTool,
    MindCreateTodoTool,
    MindListProjectsTool,
    MindListTodosTool,
    MindQueryTool,
    MindRememberTool,
)

_BLOCK = (
    "<mind_context>\nPersistent context from MIND, the user's long-term memory. "
    "Each fact carries a date; newer facts win when two conflict.\n\n{body}\n</mind_context>"
)


class MindToolkit(BaseToolkit):
    """All MIND tools for an agent: remember, query, context, to-dos and projects.

    Setup:
        .. code-block:: bash

            pip install -U langchain-mind
            export MIND_API_KEY="mind_..."

    Instantiate:
        .. code-block:: python

            from langchain_mind import MindToolkit

            tools = MindToolkit().get_tools()
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: MindClient = Field(exclude=True)
    default_tags: list[str] = Field(default_factory=lambda: ["langchain"])
    """Tags added to every entry ``mind_remember`` stores."""
    folder: Optional[str] = None
    """Folder for remembered entries. Omit and MIND files them."""
    include_todos: bool = True
    """Include the to-do and project tools."""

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

    def get_tools(self) -> list[BaseTool]:
        """Return the MIND tools, all sharing this toolkit's client."""
        c = self.client
        tools: list[BaseTool] = [
            MindRememberTool(client=c, default_tags=self.default_tags, folder=self.folder),
            MindQueryTool(client=c),
            MindContextTool(client=c),
        ]
        if self.include_todos:
            tools += [
                MindListTodosTool(client=c),
                MindCreateTodoTool(client=c),
                MindListProjectsTool(client=c),
            ]
        return tools


def _wrap(system: str, rendered: str) -> str:
    if not rendered:
        return system
    block = _BLOCK.format(body=rendered)
    return f"{block}\n\n{system}" if system else block


def load_mind_context(
    system: str = "",
    *,
    client: Optional[MindClient] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    for_task: Optional[str] = None,
    sections: Optional[Sequence[str]] = None,
    max_tokens: Optional[int] = None,
    fail_open: bool = True,
) -> str:
    """Load MIND context and return ``system`` with it prepended.

    If MIND cannot be reached and ``fail_open`` is true (the default), returns
    ``system`` unchanged.
    """
    try:
        c = client or MindClient(api_key=api_key, base_url=base_url)
        res = c.context(
            sections=list(sections) if sections else None,
            for_task=for_task,
            max_tokens=max_tokens,
        )
        rendered = render_context(res)
    except Exception:
        if not fail_open:
            raise
        rendered = ""
    return _wrap(system, rendered)


async def aload_mind_context(
    system: str = "",
    *,
    client: Optional[MindClient] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    for_task: Optional[str] = None,
    sections: Optional[Sequence[str]] = None,
    max_tokens: Optional[int] = None,
    fail_open: bool = True,
) -> str:
    """Async version of :func:`load_mind_context`."""
    try:
        c = client or MindClient(api_key=api_key, base_url=base_url)
        res = await c.acontext(
            sections=list(sections) if sections else None,
            for_task=for_task,
            max_tokens=max_tokens,
        )
        rendered = render_context(res)
    except Exception:
        if not fail_open:
            raise
        rendered = ""
    return _wrap(system, rendered)
