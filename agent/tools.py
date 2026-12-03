"""LangChain tool wrappers around the project's web helpers."""

from langchain_core.tools import tool

from tools.web_fetch import web_fetch as _web_fetch
from tools.web_fetch import web_fetch_batch as _web_fetch_batch
from tools.web_search import search_news as _search_news


@tool
def web_fetch(url: str) -> str:
	"""Fetch a URL and return its readable text content."""
	return _web_fetch(url)


@tool
def web_fetch_batch(urls: list[str]) -> list[str]:
	"""Fetch multiple URLs in parallel and return their text content."""
	return _web_fetch_batch(urls)


@tool
def search_news(headline: str) -> str:
	"""Search recent online news coverage for a headline.

	Returns the matching articles with their title, source, date, URL, and
	snippet. An empty query result is reported as plain text.
	"""
	results = _search_news(headline)
	if not results:
		return f"No online news found for: {headline}"
	return "\n\n".join(
		f"{index}. {result.title}\n"
		f"   {result.source} | {result.date}\n"
		f"   {result.url}\n"
		f"   {result.snippet}"
		for index, result in enumerate(results, 1)
	)
