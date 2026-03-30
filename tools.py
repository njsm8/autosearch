"""
tools.py — FIXED TOOLBOX. Do NOT modify this file.

This is the equivalent of prepare.py in autoresearch.
The agent (researcher.py) calls these functions but never edits them.

Provides:
  - websearch()       DuckDuckGo search with time filtering
  - webfetch()        Fetch and clean a web page
  - ollama_extract()  Call local Ollama/Qwen for extraction
  - score_dossier()   Compute completeness score (the metric)
  - load_dossier()    Load a company dossier from disk
  - save_dossier()    Save a company dossier to disk
  - log_summary()     Print the end-of-loop summary block
"""

import json
import time
import hashlib
import re
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify
from ddgs import DDGS

# ---------------------------------------------------------------------------
# Constants (fixed — do not change)
# ---------------------------------------------------------------------------

OLLAMA_URL     = "http://localhost:11434/api/generate"
OLLAMA_MODEL   = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M")
JOBS_DIR       = Path("jobs")
# Default when no benchmark file exists (seconds)
OLLAMA_TIMEOUT_DEFAULT = int(os.environ.get("OLLAMA_TIMEOUT_DEFAULT", "120"))
# Written by: uv run python benchmark_ollama.py
OLLAMA_BENCHMARK_FILE = JOBS_DIR / "ollama_model_benchmark.json"

_ollama_timeout_cache: Optional[dict[str, int]] = None


def load_ollama_timeouts() -> dict[str, int]:
    """
    Load per-model recommended timeouts (seconds) from jobs/ollama_model_benchmark.json.
    Returns {} if missing or invalid.
    """
    if not OLLAMA_BENCHMARK_FILE.exists():
        return {}
    try:
        data = json.loads(OLLAMA_BENCHMARK_FILE.read_text(encoding="utf-8"))
        out: dict[str, int] = {}
        for name, meta in data.get("models", {}).items():
            t = meta.get("recommended_timeout_sec")
            if isinstance(t, (int, float)) and t > 0:
                out[name] = int(t)
        return out
    except Exception:
        return {}


def get_ollama_timeout(model: str) -> int:
    """Seconds to wait for this model — from benchmark file, else OLLAMA_TIMEOUT_DEFAULT."""
    global _ollama_timeout_cache
    if _ollama_timeout_cache is None:
        _ollama_timeout_cache = load_ollama_timeouts()
    return _ollama_timeout_cache.get(model, OLLAMA_TIMEOUT_DEFAULT)


def refresh_ollama_timeout_cache() -> None:
    """Call after running benchmark_ollama.py so new timeouts apply without restart."""
    global _ollama_timeout_cache
    _ollama_timeout_cache = None
MAX_PAGE_CHARS = 4000       # truncate fetched pages before sending to Qwen
FETCH_TIMEOUT  = 15         # seconds before giving up on a URL
RATE_LIMIT_N   = 5          # sleep after every N fetches
RATE_LIMIT_SEC = 3          # seconds to sleep
DDG_TIMELIMIT  = "m"        # default: last 1 month ("d"=day, "w"=week, "m"=month, "y"=year)

# Section weights — must sum to 1.0
SECTION_WEIGHTS = {
    "funding_and_news":   0.20,
    "interview_process":  0.20,
    "recruiter_contacts": 0.15,
    "past_hires":         0.10,
    "company_product":    0.10,
    "visa_and_location":  0.25,   # highest — is this role reachable from India?
}

# Minimum facts needed for a section to count as "filled"
MIN_FACTS_PER_SECTION = 3

# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

def websearch(
    query: str,
    max_results: int = 10,
    timelimit: str = DDG_TIMELIMIT,
    retries: int = 3,
) -> list[dict]:
    """
    Search the web via DuckDuckGo, filtered to a time window.

    Args:
        query:       Search string.
        max_results: Max number of results to return.
        timelimit:   DuckDuckGo time filter. "m1" = last month, "m3" = last 3 months,
                     "w1" = last week. Always default to "m1" unless you have a good
                     reason to go wider.
        retries:     How many times to retry on rate-limit errors.

    Returns:
        List of dicts: [{title, href, body}, ...]
        Returns [] on failure.
    """
    for attempt in range(retries):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query,
                    timelimit=timelimit,
                    max_results=max_results,
                ))
            return results
        except Exception as e:
            wait = 10 * (attempt + 1)
            print(f"[websearch] attempt {attempt+1} failed: {e}. Sleeping {wait}s...")
            time.sleep(wait)
    print(f"[websearch] all retries failed for query: {query!r}")
    return []


# ---------------------------------------------------------------------------
# Web fetch
# ---------------------------------------------------------------------------

_fetch_counter = 0  # module-level counter for rate limiting


def webfetch(url: str, max_chars: int = MAX_PAGE_CHARS) -> tuple[str, bool]:
    """
    Fetch a URL and return cleaned text content.

    Converts HTML → Markdown via markdownify, strips nav/footer boilerplate,
    truncates to max_chars. Auto-rate-limits every RATE_LIMIT_N calls.

    Args:
        url:       The URL to fetch.
        max_chars: Maximum characters to return (for Qwen context window safety).

    Returns:
        (content: str, success: bool)
        On failure: (error_message, False)
    """
    global _fetch_counter

    _fetch_counter += 1
    if _fetch_counter % RATE_LIMIT_N == 0:
        time.sleep(RATE_LIMIT_SEC)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        resp = httpx.get(
            url,
            timeout=FETCH_TIMEOUT,
            follow_redirects=True,
            headers=headers,
        )
        resp.raise_for_status()
    except httpx.TimeoutException:
        return f"ERROR: Timeout fetching {url}", False
    except httpx.HTTPStatusError as e:
        return f"ERROR: HTTP {e.response.status_code} for {url}", False
    except Exception as e:
        return f"ERROR: {e}", False

    # Parse and clean HTML
    try:
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove boilerplate tags
        for tag in soup(["nav", "footer", "header", "script", "style",
                          "aside", "form", "noscript", "iframe"]):
            tag.decompose()

        # Try to find the main content block
        main = (
            soup.find("main")
            or soup.find("article")
            or soup.find(id=re.compile(r"(content|main|article)", re.I))
            or soup.find(class_=re.compile(r"(content|main|article|post|body)", re.I))
            or soup.body
        )

        html_content = str(main) if main else resp.text
        text = markdownify(html_content, heading_style="ATX", strip=["a", "img"])

        # Collapse excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = text.strip()

        return text[:max_chars], True

    except Exception as e:
        return f"ERROR: Failed to parse page content: {e}", False


# ---------------------------------------------------------------------------
# Ollama / Qwen extraction
# ---------------------------------------------------------------------------

def ollama_extract(
    prompt: str,
    model: str = OLLAMA_MODEL,
    timeout: Optional[int] = None,
) -> str:
    """
    Call the local Ollama server to run an extraction prompt.

    Args:
        prompt: The full prompt string (system + user combined).
        model:  The Ollama model tag. Defaults to OLLAMA_MODEL env var or qwen2.5:14b.
        timeout: Seconds before giving up. If None, uses get_ollama_timeout(model)
                 (from jobs/ollama_model_benchmark.json after running benchmark_ollama.py),
                 else OLLAMA_TIMEOUT_DEFAULT.

    Returns:
        The model's raw text response.
        On failure: returns a JSON string {"error": "..."} so callers can detect it.
    """
    if timeout is None:
        timeout = get_ollama_timeout(model)
    try:
        resp = httpx.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # low temp for structured extraction
                    "num_predict": 1024,
                },
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()
    except httpx.TimeoutException:
        return json.dumps({"error": "Ollama timeout"})
    except Exception as e:
        return json.dumps({"error": str(e)})


def safe_json_parse(raw: str) -> Optional[dict]:
    """
    Attempt to parse a JSON string from Qwen output.
    Handles common issues: markdown fences, leading text before {, trailing text after }.

    Returns parsed dict or None on failure.
    """
    # Strip markdown code fences
    raw = re.sub(r"```(?:json)?", "", raw).strip()

    # Find the first { and last } — extract just the JSON object
    start = raw.find("{")
    end   = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = raw[start:end+1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Dossier I/O
# ---------------------------------------------------------------------------

def company_slug(name: str) -> str:
    """Convert company name to a filesystem-safe slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_dossier(company: str) -> dict:
    """
    Load an existing dossier from disk, or return a fresh empty one.

    The dossier structure:
    {
        "company": str,
        "last_updated": ISO timestamp,
        "funding_and_news": {},
        "interview_process": {},
        "recruiter_contacts": {},
        "past_hires": {},
        "company_product": {},
        "_visited_urls": [],
        "_blocked_urls": [],
        "_research_notes": [],
        "_raw_extractions": {}
    }
    """
    JOBS_DIR.mkdir(exist_ok=True)
    path = JOBS_DIR / f"{company_slug(company)}.json"

    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[load_dossier] Failed to load {path}: {e}. Starting fresh.")

    # Fresh dossier
    return {
        "company":            company,
        "last_updated":       None,
        "funding_and_news":   {},
        "interview_process":  {},
        "recruiter_contacts": {},
        "past_hires":         {},
        "company_product":    {},
        "visa_and_location":  {},   # offices, remote policy, visa sponsorship, relocation
        "_visited_urls":      [],
        "_blocked_urls":      [],
        "_research_notes":    [],
        "_raw_extractions":   {},
    }


def save_dossier(company: str, dossier: dict) -> None:
    """Save a dossier to disk and regenerate the markdown summary."""
    JOBS_DIR.mkdir(exist_ok=True)
    dossier["last_updated"] = datetime.utcnow().isoformat()

    slug = company_slug(company)
    json_path = JOBS_DIR / f"{slug}.json"
    json_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also write the human-readable markdown summary
    _write_markdown_summary(company, dossier)


def _write_markdown_summary(company: str, dossier: dict) -> None:
    """Generate jobs/{slug}_summary.md from the dossier."""
    slug    = company_slug(company)
    score   = score_dossier(dossier)
    updated = dossier.get("last_updated", "unknown")

    lines = [
        f"# {company} — Intelligence Dossier",
        f"Last updated: {updated}",
        f"Completeness: {score:.1f}/100",
        "",
    ]

    section_labels = {
        "visa_and_location":  "Visa & Location (India / Bengaluru)",
        "funding_and_news":   "Funding & News",
        "interview_process":  "Interview Process",
        "recruiter_contacts": "Recruiter Contacts",
        "past_hires":         "Past Hires (Recent)",
        "company_product":    "Company & Product",
    }

    for key, label in section_labels.items():
        data = dossier.get(key, {})
        lines.append(f"## {label}")
        if not data:
            lines.append("_No data yet._")
        else:
            for field, value in data.items():
                if field.startswith("_"):
                    continue
                if isinstance(value, list):
                    for item in value:
                        lines.append(f"- {item}")
                elif isinstance(value, dict):
                    for k, v in value.items():
                        lines.append(f"- **{k}**: {v}")
                elif value:
                    lines.append(f"- **{field}**: {value}")
        lines.append("")

    # Sources
    visited = dossier.get("_visited_urls", [])
    if visited:
        lines.append("## Sources")
        for url in visited[-30:]:   # last 30 only
            lines.append(f"- {url}")
        lines.append("")

    md_path = JOBS_DIR / f"{slug}_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Scoring (the metric — fixed, do not change)
# ---------------------------------------------------------------------------

def score_section(section_data: dict) -> float:
    """
    Score a single section 0-100.

    A section score is based on:
    1. Count of non-empty, non-null, non-placeholder values (fact count)
    2. Normalised against MIN_FACTS_PER_SECTION

    Returns a float 0-100.
    """
    if not section_data:
        return 0.0

    def is_real_value(v) -> bool:
        if v is None:
            return False
        if isinstance(v, str) and v.strip().lower() in ("", "unknown", "n/a", "null", "none", "tbd"):
            return False
        if isinstance(v, list):
            return len([x for x in v if x]) > 0
        if isinstance(v, dict):
            return any(is_real_value(vv) for vv in v.values())
        return bool(v)

    # Only count non-private keys
    public_values = [v for k, v in section_data.items() if not k.startswith("_")]
    fact_count    = sum(1 for v in public_values if is_real_value(v))

    # Score: reaches 100 at MIN_FACTS_PER_SECTION facts, bonus points beyond
    base_score = min(fact_count / MIN_FACTS_PER_SECTION, 1.0) * 80.0

    # Bonus: extra facts above minimum (up to +20)
    extra       = max(fact_count - MIN_FACTS_PER_SECTION, 0)
    bonus_score = min(extra / (MIN_FACTS_PER_SECTION * 2), 1.0) * 20.0

    return round(base_score + bonus_score, 2)


def score_dossier(dossier: dict) -> float:
    """
    Compute the overall completeness score for a single company dossier.

    Returns a float 0-100. This is the per-company metric.
    This function is fixed — do not modify it in researcher.py.
    """
    total = 0.0
    for section, weight in SECTION_WEIGHTS.items():
        section_data  = dossier.get(section, {})
        section_score = score_section(section_data)
        total        += section_score * weight
    return round(total, 2)


def score_all(companies: list[str]) -> dict[str, float]:
    """Load and score all company dossiers. Returns {company: score}."""
    scores = {}
    for company in companies:
        dossier = load_dossier(company)
        scores[company] = score_dossier(dossier)
    return scores


# ---------------------------------------------------------------------------
# Loop summary printer
# ---------------------------------------------------------------------------

def log_summary(
    scores_before: dict[str, float],
    scores_after:  dict[str, float],
    new_facts:     int,
    urls_visited:  int,
    loop_start:    float,
) -> None:
    """
    Print the end-of-loop summary block.
    grep-friendly: each key line starts with the key name followed by a colon.

    This is the output format the program.md tells you to grep for.
    """
    duration   = time.time() - loop_start
    avg_before = sum(scores_before.values()) / max(len(scores_before), 1)
    avg_after  = sum(scores_after.values())  / max(len(scores_after),  1)
    delta      = avg_after - avg_before

    print("\n---")
    print(f"avg_completeness:    {avg_after:.2f}")
    print(f"delta:               {delta:+.2f}")
    for company, score in scores_after.items():
        slug = company_slug(company).replace("_", "") + "_score"
        print(f"{slug}:   {score:.2f}")
    print(f"new_facts_found:     {new_facts}")
    print(f"urls_visited:        {urls_visited}")
    print(f"loop_duration_sec:   {duration:.1f}")
    print(f"model:               {OLLAMA_MODEL}")
    print(f"timestamp:           {datetime.utcnow().isoformat()}")


# ---------------------------------------------------------------------------
# URL utilities
# ---------------------------------------------------------------------------

def url_hash(url: str) -> str:
    """Short hash of a URL for use as a storage key."""
    return hashlib.md5(url.encode()).hexdigest()[:8]


def is_visited(url: str, dossier: dict) -> bool:
    """Check if a URL has already been fetched in this dossier."""
    return url in dossier.get("_visited_urls", [])


def is_blocked(url: str, dossier: dict) -> bool:
    """Check if a URL previously returned a 403/block."""
    return url in dossier.get("_blocked_urls", [])


def mark_visited(url: str, dossier: dict) -> None:
    dossier.setdefault("_visited_urls", [])
    if url not in dossier["_visited_urls"]:
        dossier["_visited_urls"].append(url)


def mark_blocked(url: str, dossier: dict) -> None:
    dossier.setdefault("_blocked_urls", [])
    if url not in dossier["_blocked_urls"]:
        dossier["_blocked_urls"].append(url)


def add_note(note: str, dossier: dict) -> None:
    """Add a research note to the dossier."""
    dossier.setdefault("_research_notes", [])
    entry = f"[{datetime.utcnow().strftime('%H:%M')}] {note}"
    dossier["_research_notes"].append(entry)
    print(f"[note] {entry}")


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------

def merge_facts(section_data: dict, new_facts: dict) -> int:
    """
    Merge new extracted facts into an existing section dict.

    Rules:
    - Existing non-null values are NOT overwritten (first-write wins for stability).
    - New keys are added freely.
    - Lists are extended (deduped).
    - Returns count of genuinely new facts added.

    This prevents a bad Qwen extraction from overwriting good previously found data.
    """
    added = 0
    for key, new_val in new_facts.items():
        if key.startswith("_") or key == "confidence":
            continue

        existing = section_data.get(key)

        # Null / empty existing → write new value
        if existing is None or existing == "" or existing == [] or existing == {}:
            if new_val not in (None, "", [], {}):
                section_data[key] = new_val
                added += 1

        # List: extend and dedup
        elif isinstance(existing, list) and isinstance(new_val, list):
            before = len(existing)
            for item in new_val:
                if item and item not in existing:
                    existing.append(item)
            added += len(existing) - before

        # Existing value already present — do not overwrite
        else:
            pass

    return added