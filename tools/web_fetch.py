"""Reusable web page fetching utility for the news aggregator."""

from concurrent.futures import ThreadPoolExecutor

import httpx
from bs4 import BeautifulSoup

FETCH_TIMEOUT = 20.0
MAX_TEXT_CHARS = 32000
USER_AGENT = (
	"Mozilla/5.0 (X11; Linux x86_64) "
	"AppleWebKit/537.36 (KHTML, like Gecko) "
	"Chrome/124.0.0.0 Safari/537.36"
)


def web_fetch(url: str) -> str:
	"""Fetch a URL and return its readable text content.

	Performs an HTTP GET with a desktop User-Agent and a timeout, extracts
	readable text (stripping scripts and styles, preferring <article>/<main>),
	and truncates the result to a safe limit.

	Args:
	    url: The URL of the page to fetch.

	Returns:
	    str: The extracted (and possibly truncated) page text, or an error
	    message if the fetch or parsing fails.
	"""
	try:
		with httpx.Client(
			headers={"User-Agent": USER_AGENT},
			timeout=FETCH_TIMEOUT,
			follow_redirects=True,
		) as client:
			response = client.get(url)
			response.raise_for_status()
	except Exception as exc:  # network / HTTP / timeout errors
		return f"Error fetching {url}: {exc}"

	try:
		soup = BeautifulSoup(response.text, "html.parser")
		for tag in soup(["script", "style", "noscript", "iframe"]):
			tag.decompose()

		content = soup.find("article") or soup.find("main")
		if content is None:
			content = soup.body if soup.body is not None else soup

		text = content.get_text(separator="\n", strip=True)
		lines = [ln.strip() for ln in text.splitlines()]
		text = "\n".join(ln for ln in lines if ln)
	except Exception as exc:
		return f"Error parsing {url}: {exc}"

	if len(text) > MAX_TEXT_CHARS:
		text = text[:MAX_TEXT_CHARS] + "\n...[truncated]"

	if not text.strip():
		return f"No readable text extracted from {url}."

	return text


def web_fetch_batch(urls: list[str]) -> list[str]:
	"""Fetch multiple URLs in parallel and return their text content."""
	with ThreadPoolExecutor() as executor:
		return list(executor.map(web_fetch, urls))
