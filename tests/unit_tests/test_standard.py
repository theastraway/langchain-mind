"""LangChain standard unit tests for the MIND tools (langchain-tests)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_mind import MindQueryTool, MindRememberTool

PARAMS = {"api_key": "mind_test_key", "base_url": "https://mind.test"}


class TestMindQueryToolStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return MindQueryTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return PARAMS

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "What does Dana prefer for meetings?"}


class TestMindRememberToolStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return MindRememberTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return PARAMS

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"content": "Dana prefers morning meetings.", "title": "Meeting preference"}


def test_standard_suite_loaded() -> None:
    pytest.importorskip("langchain_tests")
