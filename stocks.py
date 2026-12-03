"""LangChain market report backed by the local Ollama server."""

import asyncio
import os

from pydantic import BaseModel, Field
from rich.console import Console

from agent.base import run_agent
from agent.tools import web_fetch

MODEL = os.getenv("AGENT_MODEL") or "lfm3:1.7b"

SEED_URLS = [
	"https://finance.yahoo.com/",
	"https://www.cnbc.com/markets/",
	"https://www.reuters.com/markets/",
	"https://www.marketwatch.com/",
]

SYSTEM_PROMPT = (
	"You are a stock-market analyst.\n\n"
	"Use the web_fetch tool to read the supplied reputable finance pages. Assess\n"
	"the current US and global market state, paying special attention to early\n"
	"warning signs such as excessive valuations, yield-curve or credit stress,\n"
	"liquidity tightening, elevated or spiking volatility, market concentration,\n"
	"weak breadth, policy uncertainty, geopolitical risk, and stretched\n"
	"positioning.\n\n"
	"Return a 'summary' of a few paragraphs of plain text. Ratings are signed\n"
	"one-decimal numbers in the range -1.0 to 1.0, where -1.0 is extremely bad\n"
	"and 1.0 is extremely good. Do not use Markdown or any other formatting in\n"
	"the summary.\n"
)


class StockReport(BaseModel):
	"""A market summary with short- and long-term outlook ratings."""

	summary: str
	short_term_rating: float = Field(ge=-1.0, le=1.0)
	long_term_rating: float = Field(ge=-1.0, le=1.0)


async def run_stocks() -> StockReport:
	"""Read the finance pages and return a market report."""
	urls = "\n".join(f"- {url}" for url in SEED_URLS)
	user_message = (
		f"Use the web_fetch tool to read these finance pages:\n{urls}\n\n"
		"Assess current US and global markets, then call the structured response "
		"tool with the report. Do not write the report as plain text."
	)
	return await run_agent(
		model=MODEL,
		system_prompt=SYSTEM_PROMPT,
		tools=[web_fetch],
		user_message=user_message,
		response_format=StockReport,
	)


async def main() -> None:
	report = await run_stocks()
	console = Console()
	console.print()
	console.print(report.summary)
	console.print()
	console.print(f"Short term rating: [bold]{report.short_term_rating}[/]")
	console.print(f"Long term rating: [bold]{report.long_term_rating}[/]")
	console.print()


if __name__ == "__main__":
	asyncio.run(main())
