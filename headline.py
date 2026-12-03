"""LangChain headline deep-dive backed by the local Ollama server."""

import argparse
import asyncio
import os

from pydantic import BaseModel
from rich.console import Console

from agent.base import run_agent
from agent.tools import search_news, web_fetch_batch

MODEL = os.getenv("AGENT_MODEL") or "Gemma4:26b"

SYSTEM_PROMPT = (
	"You are a news analyst.\n\n"
	"Use the search_news tool to find current coverage for the supplied headline,\n"
	"then use web_fetch to read the top matching articles. Write a deep, factual\n"
	"insight into the headline using only the fetched coverage: explain the\n"
	"background and context, why the development matters, and its likely\n"
	"implications or the tensions and open questions it leaves behind.\n\n"
	"Write around three paragraphs and about six sentences in total. Use plain\n"
	"prose with no Markdown, bullet points, headings, or preamble. Do not simply\n"
	"restate the headline.\n"
)

MAX_ARTICLES = 3


class Insight(BaseModel):
	"""A three-paragraph analysis of a headline."""

	insight: str


async def run_headline(headline: str) -> Insight:
	"""Search current coverage and return an insight into the headline."""
	cleaned = headline.strip()
	if not cleaned:
		raise ValueError("headline must not be blank")

	user_message = (
		f"Headline: {cleaned}\n\n"
		f"Search for current coverage and read the top {MAX_ARTICLES} matching "
		"articles with web_fetch. Then call the structured response tool with the "
		"insight. Do not write the insight as plain text."
	)
	return await run_agent(
		model=MODEL,
		system_prompt=SYSTEM_PROMPT,
		tools=[search_news, web_fetch_batch],
		user_message=user_message,
		response_format=Insight,
	)


async def main() -> None:
	parser = argparse.ArgumentParser(description="Deep-dive into a news headline.")
	parser.add_argument("headline", help="The headline to analyze.")
	args = parser.parse_args()

	insight = await run_headline(args.headline)
	console = Console()
	console.print(f"[bold]{insight.insight}[/bold]") if False else console.print(insight.insight)


if __name__ == "__main__":
	asyncio.run(main())
