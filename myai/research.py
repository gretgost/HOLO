"""Fast Non-AI Web Research: DuckDuckGo + Wikimedia REST API (EN<->BN) + Trafilatura."""

from __future__ import annotations

import ipaddress
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urlparse

from .config import Settings
from .memory import tokenize

_UA = "Mozilla/5.0 (compatible; HOLO-Personal/3.0; non-ai-research)"
_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"}
_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_SENT_SPLIT_RE = re.compile(r"(?<=[।.!?])\s+")


@dataclass
class Source:
    title: str
    url: str
    snippet: str = ""
    text: str = ""
    fetched: bool = False


@dataclass
class ResearchBundle:
    query: str
    sources: list[Source] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def public_sources(self) -> list[dict[str, str]]:
        return [{"title": s.title, "url": s.url, "snippet": s.snippet[:350]} for s in self.sources if s.url]


class _FallbackExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag.lower() in _SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _SKIP_TAGS and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            t = " ".join(data.split())
            if t:
                self.parts.append(t)


def _clean_ws(text: str) -> str:
    return " ".join((text or "").split())


def extract_text_from_html(html_text: str) -> str:
    """Uses adbar/trafilatura first (best non-AI article extractor), then BeautifulSoup, then stdlib."""
    if not html_text:
        return ""
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(html_text, include_comments=False, include_tables=False)
        if extracted and len(extracted.strip()) > 80:
            return _clean_ws(extracted)
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"]):
            tag.decompose()
        return _clean_ws(soup.get_text(" "))
    except Exception:
        p = _FallbackExtractor()
        try:
            p.feed(html_text)
            p.close()
        except Exception:
            return _clean_ws(re.sub(r"<[^>]+>", " ", html_text))
        return _clean_ws(" ".join(p.parts))


def _is_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        host = parsed.hostname.strip().lower().rstrip(".")
        if host in {"localhost", "0.0.0.0"} or host.endswith(".local"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            return not (ip.is_private or ip.is_loopback or ip.is_link_local)
        except ValueError:
            return True
    except Exception:
        return False


def extractive_summarize(query: str, bundle: ResearchBundle, max_sentences: int = 4) -> str:
    """Fast algorithmic extractive summary (zero AI)."""
    if not bundle.sources:
        return ""
    qtoks = set(tokenize(query))
    candidates: list[tuple[float, str, int]] = []
    seen: set[str] = set()
    for idx, src in enumerate(bundle.sources, 1):
        pool = src.text if (src.fetched and len(src.text) > 60) else (src.snippet or "")
        for pos, sent in enumerate(_SENT_SPLIT_RE.split(pool)[:40]):
            s = _clean_ws(sent)
            if len(s) < 30 or len(s) > 340:
                continue
            key = s.lower()[:75]
            if key in seen:
                continue
            seen.add(key)
            stoks = set(tokenize(s))
            overlap = len(qtoks & stoks) / max(1, len(qtoks)) if qtoks else 0.0
            score = overlap * 2.2 + (0.28 if pos < 3 else 0.0) + (0.12 if src.fetched else 0.0)
            if score > 0.05 or len(candidates) < 2:
                candidates.append((score, s, idx))
    if not candidates:
        return bundle.sources[0].snippet[:350] if bundle.sources[0].snippet else ""
    candidates.sort(key=lambda x: x[0], reverse=True)
    return " ".join(f"{sent} [{src_idx}]" for _, sent, src_idx in candidates[:max_sentences])


class WebResearcher:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _search_ddg(self, query: str) -> tuple[list[Source], str | None]:
        DDGS = None
        try:
            from ddgs import DDGS  # type: ignore
        except Exception:
            try:
                from duckduckgo_search import DDGS  # type: ignore
            except Exception:
                return [], "ddgs not installed"
        regions = ["bd-bn", "wt-wt"] if _BENGALI_RE.search(query) else ["wt-wt"]
        try:
            client = DDGS(timeout=max(2, int(self.settings.request_timeout)))
        except TypeError:
            client = DDGS()
        for region in regions:
            try:
                raw = client.text(
                    query,
                    max_results=max(1, int(self.settings.search_max_results)),
                    region=region,
                    safesearch="moderate",
                )
                out: list[Source] = []
                for item in raw or []:
                    if not isinstance(item, dict):
                        continue
                    url = str(item.get("href") or item.get("url") or "").strip()
                    if not url or not _is_public_url(url):
                        continue
                    out.append(Source(
                        title=_clean_ws(str(item.get("title") or url))[:180],
                        url=url,
                        snippet=_clean_ws(str(item.get("body") or item.get("snippet") or ""))[:600],
                    ))
                if out:
                    return out, None
            except Exception as exc:
                last_err = f"{type(exc).__name__}"
        return [], locals().get("last_err", "no ddg results")

    def _search_wikipedia(self, query: str) -> tuple[list[Source], str | None]:
        try:
            import requests  # type: ignore
        except Exception:
            return [], "requests not installed"
        lang = "bn" if _BENGALI_RE.search(query) else "en"
        timeout = max(2, min(int(self.settings.request_timeout), 5))
        try:
            r = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 2},
                headers={"User-Agent": _UA},
                timeout=timeout,
            )
            r.raise_for_status()
            items = (r.json().get("query", {}) or {}).get("search", []) or []
        except Exception as exc:
            return [], f"wiki error: {type(exc).__name__}"
        rows: list[tuple[str, str, str]] = []
        for item in items[:2]:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            url = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            snippet = _clean_ws(re.sub(r"<[^>]+>", " ", str(item.get("snippet") or "")))[:600]
            rows.append((title, url, snippet))
        if not rows:
            return [], "no wiki results"

        # Fetch clean summaries for both results IN PARALLEL so research stays fast.
        def summary(pair: tuple[str, str, str]) -> Source:
            title, url, snippet = pair
            try:
                sr = requests.get(
                    f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
                    headers={"User-Agent": _UA},
                    timeout=min(timeout, 4),
                )
                if sr.status_code == 200:
                    ext = _clean_ws(sr.json().get("extract") or "")
                    if len(ext) > 60:
                        return Source(title=title, url=url, snippet=snippet, text=ext, fetched=True)
            except Exception:
                pass
            return Source(title=title, url=url, snippet=snippet)

        with ThreadPoolExecutor(max_workers=min(2, len(rows))) as pool:
            out = list(pool.map(summary, rows))
        return out, None

    def _fetch_source(self, source: Source) -> Source:
        if source.fetched or not _is_public_url(source.url):
            return source
        try:
            import requests  # type: ignore

            r = requests.get(source.url, headers={"User-Agent": _UA}, timeout=max(2, min(int(self.settings.request_timeout), 5)))
            if r.status_code >= 400:
                return source
            ct = (r.headers.get("content-type") or "").lower()
            if ct and not any(t in ct for t in ("html", "text/plain", "xml")):
                return source
            body = r.text or ""
            txt = extract_text_from_html(body[:400_000]) if ("html" in ct or "<html" in body[:800].lower()) else _clean_ws(body)
            source.text = txt[: self.settings.fetch_max_chars]
            source.fetched = bool(source.text)
        except Exception:
            pass
        return source

    def research(self, query: str) -> ResearchBundle:
        """Runs DuckDuckGo & Wikipedia IN PARALLEL for maximum speed!"""
        q = _clean_ws(query)
        if not q:
            return ResearchBundle(query="", errors=["Empty query."])
        errors: list[str] = []
        results: list[Source] = []
        seen: set[str] = set()

        def add(items: list[Source]) -> None:
            for s in items:
                key = s.url.split("#", 1)[0].rstrip("/").lower()
                if key and key not in seen:
                    seen.add(key)
                    results.append(s)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ddg = pool.submit(self._search_ddg, q)
            f_wiki = pool.submit(self._search_wikipedia, q)
            try:
                ddg_hits, ddg_err = f_ddg.result(timeout=self.settings.request_timeout + 2)
                add(ddg_hits)
                if ddg_err and not ddg_hits:
                    errors.append(ddg_err)
            except Exception:
                pass
            try:
                wiki_hits, wiki_err = f_wiki.result(timeout=self.settings.request_timeout + 2)
                add(wiki_hits)
                if wiki_err and not wiki_hits:
                    errors.append(wiki_err)
            except Exception:
                pass

        results = results[: max(1, int(self.settings.search_max_results))]
        to_fetch = [s for s in results[: max(1, int(self.settings.fetch_max_sources))] if not s.fetched]
        if to_fetch:
            with ThreadPoolExecutor(max_workers=min(2, len(to_fetch))) as pool:
                list(pool.map(self._fetch_source, to_fetch))
        return ResearchBundle(query=q, sources=results, errors=errors)
