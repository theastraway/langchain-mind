# langchain-mind

[![CI](https://github.com/theastraway/langchain-mind/actions/workflows/ci.yml/badge.svg)](https://github.com/theastraway/langchain-mind/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/langchain-mind)](https://pypi.org/project/langchain-mind/)

[MIND](https://m-i-n-d.ai) long-term memory tools for [LangChain](https://python.langchain.com) and [LangGraph](https://langchain-ai.github.io/langgraph/) agents.

MIND is a hosted memory and knowledge graph for AI agents: people, projects, decisions and past outcomes that persist across sessions, tools and agents. This package gives a LangChain agent tools to write to it and read from it over the [MIND Developer API](https://m-i-n-d.ai/developer).

This package is maintained by Astra AI, the company that builds MIND.

## Install

```bash
pip install -U langchain-mind
export MIND_API_KEY="mind_..."   # m-i-n-d.ai -> Settings -> Developer -> API Keys
```

## Quick start

```python
from langchain.agents import create_agent
from langchain_mind import MindToolkit, load_mind_context

agent = create_agent(
    model="anthropic:claude-sonnet-5-5",
    tools=MindToolkit().get_tools(),
    system_prompt=load_mind_context("You are a helpful assistant with long-term memory."),
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Remember that I prefer morning meetings."}]}
)
print(result["messages"][-1].content)
```

The same tools work with LangGraph's prebuilt agent:

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent("anthropic:claude-sonnet-5-5", tools=MindToolkit().get_tools())
```

## Tools

| Tool | Class | What it does | API |
|---|---|---|---|
| `mind_remember` | `MindRememberTool` | Stores a private entry (a fact, preference, decision or outcome) | `POST /developer/v1/entries` |
| `mind_query` | `MindQueryTool` | Searches the knowledge graph and returns retrieved context. Retrieve-only, so it spends no MIND credits | `POST /developer/v1/query` |
| `mind_context` | `MindContextTool` | Loads identity, rules, priorities and recent activity | `POST /developer/v1/context` |
| `mind_list_todos` | `MindListTodosTool` | Lists to-dos, filtered by project, workspace, status or text | `GET /developer/v1/todos` |
| `mind_create_todo` | `MindCreateTodoTool` | Creates a to-do in a project | `POST /developer/v1/todos` |
| `mind_list_projects` | `MindListProjectsTool` | Lists projects and their `project_id` across workspaces | `GET /developer/v1/workspaces/{id}/projects` |

Every tool supports sync (`invoke`) and async (`ainvoke`) calls. Use them one at a time or all together:

```python
from langchain_mind import MindQueryTool, MindRememberTool, MindToolkit

memory_only = MindToolkit(include_todos=False).get_tools()  # remember, query, context
query = MindQueryTool()
query.invoke({"query": "What does Dana prefer for meetings?"})
```

## Configuration

| Option | Default | Notes |
|---|---|---|
| `api_key` | `MIND_API_KEY` env var | Pass to any tool, `MindToolkit` or `MindClient` |
| `base_url` | `MIND_BASE_URL` env var, else `https://m-i-n-d.ai` | |
| `client` | built from the two above | Share one `MindClient` across tools |
| `default_tags` | `["langchain"]` | Added to every entry `mind_remember` stores |
| `folder` | none | Folder id, name or `Parent/Child` path for remembered entries; MIND files them when omitted |
| `include_todos` | `True` | `MindToolkit` only: include the to-do and project tools |

`load_mind_context(system, ...)` (and the async `aload_mind_context`) loads MIND context once and prepends it to your system prompt. It takes `for_task`, `sections` (`soul`, `user`, `rules`, `priorities`, `recent`) and `max_tokens`. If MIND cannot be reached it returns your prompt unchanged unless you pass `fail_open=False`.

`MindClient` is a small `httpx` client for the same endpoints if you want to call MIND directly.

## Development

```bash
uv sync --group test --group lint
uv run pytest tests/unit_tests                    # mocked, no network
MIND_TEST_API_KEY=mind_... uv run pytest tests/integration_tests   # live; use a throwaway test account
```

The unit tests include LangChain's standard tool tests (`langchain-tests`). The live test creates an entry, a project and a to-do, then deletes them.

## Related

- MIND MCP server: [theastraway/MIND_mcp](https://github.com/theastraway/MIND_mcp)
- MIND for the Vercel AI SDK: [theastraway/mind-ai-sdk](https://github.com/theastraway/mind-ai-sdk)
- Developer docs: [m-i-n-d.ai/developer](https://m-i-n-d.ai/developer)

## License

MIT

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh langchain-mind` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.
