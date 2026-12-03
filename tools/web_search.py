"""Reusable online news search utility backed by the ddgs metasearch library."""

from dataclasses import dataclass

from ddgs.ddgs import DDGS

MAX_RESULTS = 10


@dataclass(frozen=True)
class NewsResult:
	"""A single news search result."""

	title: str
	url: str
	snippet: str
	source: str
	date: str


def search_news(headline: str, max_results: int = MAX_RESULTS) -> list[NewsResult]:
	"""Search recent online news articles matching a headline.

	Args:
	    headline: The headline to search for.
	    max_results: Maximum number of results to request from the backend.

	Returns:
	    list[NewsResult]: Matching articles, or an empty list if the search
	    fails or returns nothing usable.
	"""
	try:
		with DDGS() as ddgs:
			raw_results = ddgs.news(headline, max_results=max_results)
	except Exception:
		return []

	results: list[NewsResult] = []
	for raw in raw_results:
		title = str(raw.get("title") or "").strip()
		url = str(raw.get("url") or "").strip()
		if not title or not url:
			continue
		results.append(
			NewsResult(
				title=title,
				url=url,
				snippet=str(raw.get("body") or "").strip(),
				source=str(raw.get("source") or "").strip(),
				date=str(raw.get("date") or "").strip(),
			)
		)
	return results
