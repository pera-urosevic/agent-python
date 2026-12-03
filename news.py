"""LangChain news aggregator backed by the local Ollama server."""

import asyncio
import os

from pydantic import BaseModel
from rich.console import Console

from agent.base import run_agent
from agent.tools import web_fetch_batch

console = Console()

MODEL = os.getenv("AGENT_MODEL") or "Gemma4:26b"

SEED_URLS = [
	"https://www.reuters.com/",
	"https://apnews.com/",
	"https://www.bbc.com/news",
	"https://www.theguardian.com/world",
	"https://www.nytimes.com/section/world",
	"https://www.cnn.com/world",
]

SYSTEM_PROMPT = (
	"You are a world-news aggregator.\n\n"
	"Use the web_fetch_batch tool to read the supplied reputable news homepages.\n"
	"Identify from them the 10 most important current world news stories from the last 24 hours.\n\n"
	"Return one entry per story with a 'headline' and a 'summary'. Every summary\n"
	"must be exactly one short sentence. Do not add any other text.\n"
)


class Story(BaseModel):
	"""A single world-news story."""

	headline: str
	summary: str


class NewsReport(BaseModel):
	"""The top world-news stories of the day."""

	stories: list[Story]


async def run_news() -> NewsReport:
	"""Read the seed homepages and return the top 10 world-news stories."""
	urls = "\n".join(f"- {url}" for url in SEED_URLS)
	user_message = (
		"Use the web_fetch_batch tool to read these news homepages, then extract the "
		f"top 10 current world news stories:\n{urls}\n\n"
		"When you have the stories, call the structured response tool with them. "
		"Write the report as plain text."
	)
	report = await run_agent(
		model=MODEL,
		system_prompt=SYSTEM_PROMPT,
		tools=[web_fetch_batch],
		user_message=user_message,
		response_format=NewsReport,
	)
	return report


async def main() -> None:
	console = Console()
	console.print()
	report = await run_news()
	for story in report.stories:
		console.print(f"[blue]{story.headline}[/]")
		console.print(f"[grey50]{story.summary}[/]")
		console.print()


if __name__ == "__main__":
	asyncio.run(main())
