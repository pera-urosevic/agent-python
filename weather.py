"""LangChain weather forecast backed by the local Ollama server."""

import asyncio
import os
from datetime import date, timedelta

from pydantic import BaseModel
from rich.console import Console

from agent.base import run_agent
from agent.tools import web_fetch

MODEL = os.getenv("AGENT_MODEL") or "lfm3:1.7b"
CITY = os.getenv("AGENT_CITY") or "New York"
API_URL = f"https://wttr.in/{CITY}?2m"

SYSTEM_PROMPT = (
	"You are a weather-forecast formatter.\n\n"
	"Use the web_fetch tool to read the supplied wttr.in forecast page. Extract\n"
	"today's and tomorrow's overall daily conditions, high/low temperatures, and\n"
	"precipitation (millimeters + chance). Use metric units (°C, millimeters).\n"
	"Keep each condition summary to a few words.\n"
)


class DayForecast(BaseModel):
	"""A single day of forecast data."""

	date: str
	conditions: str
	high: float
	low: float
	precipitation_mm: float
	precipitation_chance: float


class WeatherForecast(BaseModel):
	"""Today's and tomorrow's forecast."""

	today: DayForecast
	tomorrow: DayForecast


def _date_headers() -> tuple[str, str]:
	today = date.today()
	tomorrow = today + timedelta(days=1)
	return today.isoformat(), tomorrow.isoformat()


async def run_weather() -> WeatherForecast:
	"""Read the Weather forecast page and return today and tomorrow."""
	today, tomorrow = _date_headers()
	user_message = (
		f"Use the web_fetch tool to read {API_URL} and extract the {CITY} "
		f"forecast. Label today's entry {today} and tomorrow's entry {tomorrow}. "
		"Then call the structured response tool with the forecast. Do not write "
		"the forecast as plain text."
	)
	return await run_agent(
		model=MODEL,
		system_prompt=SYSTEM_PROMPT,
		tools=[web_fetch],
		user_message=user_message,
		response_format=WeatherForecast,
	)


async def main() -> None:
	report = await run_weather()
	console = Console()
	console.print()
	console.print(f"[bold]Weather forecast for {CITY}:[/bold]")
	console.print()
	console.print(f"Today ({report.today.date}):")
	console.print(f"  Conditions: {report.today.conditions}")
	console.print(f"  High: {report.today.high} °C")
	console.print(f"  Low: {report.today.low} °C")
	console.print(
		f"  Precipitation: {report.today.precipitation_mm}mm ({report.today.precipitation_chance}%)"
	)
	console.print()
	console.print(f"  Tomorrow ({report.tomorrow.date}):")
	console.print(f"  Conditions: {report.tomorrow.conditions}")
	console.print(f"  High: {report.tomorrow.high} °C")
	console.print(f"  Low: {report.tomorrow.low} °C")
	console.print(
		f"  Precipitation: {report.tomorrow.precipitation_mm}mm ({report.tomorrow.precipitation_chance}%)"
	)
	console.print()


if __name__ == "__main__":
	asyncio.run(main())
