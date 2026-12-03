"""Shared LangChain building blocks for the local Ollama agents."""

import os
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


@dataclass(frozen=True)
class Progress:
	"""A countable step of an agent run."""

	completed: int
	total: int


class _Agent(Protocol):
	"""The slice of a compiled agent graph this project uses."""

	async def ainvoke(self, input: dict[str, list[HumanMessage]]) -> dict[str, object]:
		"""Run the agent and return its final state."""
		...

	def astream(
		self,
		input: dict[str, list[HumanMessage]],
		*,
		stream_mode: str,
	) -> AsyncIterator[dict[str, object]]:
		"""Stream the agent's state after each step."""
		...


class _CreateAgent(Protocol):
	"""The slice of ``langchain.agents.create_agent`` this project uses."""

	def __call__(
		self,
		model: ChatOpenAI,
		tools: list[BaseTool],
		*,
		system_prompt: str,
		response_format: type[BaseModel],
	) -> _Agent: ...


class _AgentsModule(Protocol):
	"""The LangChain agents module attribute this project uses."""

	create_agent: _CreateAgent


_create_agent = cast(_AgentsModule, import_module("langchain.agents")).create_agent


def chat_model(model: str) -> ChatOpenAI:
	base_url = os.getenv("OPENAI_BASE_URL")
	return ChatOpenAI(model=model, base_url=base_url)


async def run_agent[ResponseT: BaseModel](
	*,
	model: str,
	system_prompt: str,
	tools: Sequence[BaseTool],
	user_message: str,
	response_format: type[ResponseT],
	progress_total: int | None = None,
	on_progress: Callable[[Progress], None] | None = None,
) -> ResponseT:
	agent = _create_agent(
		chat_model(model),
		list(tools),
		system_prompt=system_prompt,
		response_format=response_format,
	)
	if progress_total is not None and on_progress is not None:
		tool_names = {tool.name for tool in tools}
		completed = 0
		async for _state in agent.astream(
			{"messages": [HumanMessage(content=user_message)]},
			stream_mode="values",
		):
			messages = cast(list[object], _state.get("messages", []))
			for msg in messages:
				if isinstance(msg, ToolMessage) and msg.name in tool_names:
					completed += 1
					on_progress(Progress(completed, progress_total))
					break
		on_progress(Progress(progress_total, progress_total))
		result = await agent.ainvoke({"messages": [HumanMessage(content=user_message)]})
	else:
		result = await agent.ainvoke({"messages": [HumanMessage(content=user_message)]})
	structured = result.get("structured_response")
	if structured is None:
		raise RuntimeError("The agent returned no structured response.")
	return response_format.model_validate(structured)
