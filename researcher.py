"""
researcher.py — THE FILE THE AGENT EDITS.

This is the equivalent of train.py in autoresearch.
Everything here is fair game: search queries, extraction prompts,
source priority, section strategy, number of results, etc.

The only constraint: call tools.py functions. Never modify tools.py.

Current hypothesis:
  Adaptive strategy — the agent learns from every loop:
  1. Dead queries (2+ runs, 0 facts) are skipped automatically.
  2. Low-scoring sections get more URL budget; near-complete ones get less.
  3. After the normal query pass, gap analysis generates targeted follow-up
     queries for specific null fields still missing in the dossier.
  4. Sections scoring 95+ are skipped entirely (already complete).
"""

import json
import time
import sys
from pathlib import Path
from tools import (
    websearch,
    webfetch,
    ollama_extract,
    refresh_ollama_timeout_cache,
    safe_json_parse,
    load_dossier,
    save_dossier,
    score_dossier,
    score_all,
    log_summary,
    merge_facts,
    mark_visited,
    mark_blocked,
    is_visited,
    is_blocked,
    add_note,
    url_hash,
    SECTION_WEIGHTS,
    JOBS_DIR,
)

# ---------------------------------------------------------------------------
# Config (import from config.py — do not hardcode here)
# ---------------------------------------------------------------------------

from config import (
    CANDIDATE_LOCATION,
    CANDIDATE_COUNTRY,
    CANDIDATE_NEEDS_VISA,
    COMPANY_LOCATIONS,
    INDIA_JOB_BOARDS,
    VISA_TYPES_OF_INTEREST,
    OVERSEAS_VISA_SOURCES,
    JOB_ROLES,
    MAX_COMPANIES,
    DISCOVERY_MODEL,
    EXTRACTION_MODEL,
    FALLBACK_MODEL,
)

# ---------------------------------------------------------------------------
# Model stats — persists across loops in jobs/model_stats.json
# Tracks per-model success/failure counts so smart_extract() can learn
# which model is healthy and route calls accordingly.
# ---------------------------------------------------------------------------

_MODEL_STATS: dict = {}          # loaded in main(), mutated in smart_extract()
_MODEL_STATS_FILE = JOBS_DIR / "model_stats.json"


def _load_model_stats() -> None:
    """Load historical model performance from disk into _MODEL_STATS."""
    global _MODEL_STATS
    if _MODEL_STATS_FILE.exists():
        try:
            _MODEL_STATS = json.loads(_MODEL_STATS_FILE.read_text(encoding="utf-8"))
            return
        except Exception:
            pass
    _MODEL_STATS = {}


def _save_model_stats() -> None:
    """Flush current model stats to disk."""
    JOBS_DIR.mkdir(exist_ok=True)
    _MODEL_STATS_FILE.write_text(
        json.dumps(_MODEL_STATS, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _record(model: str, success: bool) -> None:
    """Update in-memory stats for one model call outcome."""
    from datetime import datetime
    s = _MODEL_STATS.setdefault(model, {"successes": 0, "failures": 0, "consecutive_fails": 0})
    if success:
        s["successes"]        += 1
        s["consecutive_fails"]  = 0
        s["last_success"]       = datetime.utcnow().isoformat()
    else:
        s["failures"]          += 1
        s["consecutive_fails"] += 1
        s["last_fail"]          = datetime.utcnow().isoformat()


def _is_degraded(model: str, threshold: int = 3) -> bool:
    """Return True if model has failed consecutively enough to be considered unreliable."""
    return _MODEL_STATS.get(model, {}).get("consecutive_fails", 0) >= threshold


def smart_extract(prompt: str) -> str:
    """
    Extract structured data using EXTRACTION_MODEL (cloud) with automatic
    fallback to FALLBACK_MODEL (local) when the cloud model fails.

    Learning behaviour:
    - If cloud fails 3+ times in a row → marked degraded, fallback used directly.
    - Every 10 fallback calls, cloud is retried once as a recovery check.
    - If cloud recovers → degraded flag resets, cloud is used again.
    - All outcomes are persisted to jobs/model_stats.json across loops.

    Returns the raw Ollama response string (same as ollama_extract).
    """
    primary  = EXTRACTION_MODEL
    fallback = FALLBACK_MODEL

    primary_degraded = _is_degraded(primary)

    # Periodically retry cloud even when degraded to detect recovery
    fallback_total = sum(
        _MODEL_STATS.get(fallback, {}).get(k, 0) for k in ("successes", "failures")
    )
    recovery_check = primary_degraded and (fallback_total % 10 == 0)

    if not primary_degraded or recovery_check:
        if recovery_check:
            print(f"    [model] recovery check: trying {primary}...")

        raw    = ollama_extract(prompt, model=primary)
        parsed = safe_json_parse(raw)
        valid  = parsed is not None and "error" not in parsed

        if valid:
            _record(primary, True)
            if recovery_check:
                print(f"    [model] {primary} recovered — resuming cloud extraction")
            return raw

        # Cloud failed
        cf = _MODEL_STATS.get(primary, {}).get("consecutive_fails", 0) + 1
        _record(primary, False)
        if _is_degraded(primary):
            print(f"    [model] {primary} degraded ({cf} consecutive fails) → {fallback}")
        else:
            print(f"    [model] {primary} failed (attempt {cf}) → {fallback}")

    else:
        cf = _MODEL_STATS.get(primary, {}).get("consecutive_fails", 0)
        print(f"    [model] {primary} degraded ({cf} fails) → {fallback}")

    # Fallback
    raw    = ollama_extract(prompt, model=fallback)
    parsed = safe_json_parse(raw)
    _record(fallback, parsed is not None and "error" not in parsed)
    return raw


def print_model_health() -> None:
    """Print a one-line model health summary at loop start."""
    for model in (EXTRACTION_MODEL, FALLBACK_MODEL):
        s  = _MODEL_STATS.get(model, {})
        ok = s.get("successes", 0)
        ko = s.get("failures",  0)
        cf = s.get("consecutive_fails", 0)
        tag = " [DEGRADED]" if _is_degraded(model) else ""
        print(f"  {model}: {ok} ok / {ko} fail / {cf} consecutive{tag}")


# ---------------------------------------------------------------------------
# Search query bank
# Agent: tune these queries each loop to improve scores.
# Add new queries, remove noisy ones, adjust site: operators.
# ---------------------------------------------------------------------------

QUERIES = {

    "funding_and_news": [
        '"{company}" funding round 2025',
        '"{company}" raised million 2025',
        '"{company}" valuation investors 2025',
        '"{company}" series site:techcrunch.com',
        '"{company}" investment announcement site:venturebeat.com',
        '"{company}" funding site:crunchbase.com',
        '"{company}" AI product launch 2025',
        '"{company}" partnership enterprise 2025',
        '"{company}" revenue ARR growth 2025',
    ],

    "interview_process": [
        '"{company}" AI engineer interview experience 2024 2025',
        '"{company}" ML engineer interview process Glassdoor',
        '"{company}" software engineer interview site:glassdoor.com',
        '"{company}" interview questions site:leetcode.com',
        '"{company}" interview experience site:reddit.com',
        '"{company}" onsite interview rounds system design',
        '"{company}" hiring process timeline offer',
        '"{company}" interview blind site:teamblind.com',
    ],

    "recruiter_contacts": [
        '"{company}" technical recruiter AI engineer LinkedIn 2025',
        '"{company}" talent acquisition ML hiring',
        '"{company}" recruiter "open to" AI roles',
        '"{company}" hiring manager engineering LinkedIn',
        '"{company}" careers AI engineer apply',
    ],

    "past_hires": [
        '"{company}" "excited to join" OR "starting at" AI engineer 2024 2025',
        '"{company}" "joined" ML researcher engineer site:linkedin.com',
        '"{company}" new hire research scientist 2025',
        '"{company}" "previously at Google" OR "ex-Meta" OR "ex-DeepMind" engineer',
        '"{company}" team engineering blog new member 2025',
    ],

    "company_product": [
        '"{company}" engineering blog 2025',
        '"{company}" tech stack infrastructure architecture',
        '"{company}" open source github 2025',
        '"{company}" AI model product release 2025',
        '"{company}" arxiv paper research 2025',
        '"{company}" engineering culture values',
        '"{company}" job description AI engineer requirements',
    ],

    # NEW — visa, office location, remote policy, India presence
    # These are split at runtime into India-specific vs overseas by build_location_queries()
    "visa_and_location": [
        '"{company}" office Bengaluru India AI engineer',
        '"{company}" remote work India AI engineer 2025',
        '"{company}" hiring India 2025',
        '"{company}" India engineer jobs site:naukri.com',
        '"{company}" India jobs site:linkedin.com',
        '"{company}" visa sponsorship H-1B AI engineer 2025',
        '"{company}" visa sponsorship software engineer site:glassdoor.com',
        '"{company}" relocation package engineer India 2025',
        '"{company}" sponsor visa "AI engineer" OR "ML engineer"',
        '"{company}" H1B sponsorship site:myvisajobs.com',
        '"{company}" "Global Talent" OR "Tier 2" visa engineer UK',
        '"{company}" "Tech Visa" France engineer',
        '"{company}" relocation Bengaluru engineer Reddit',
        '"{company}" Indian engineer hired visa Reddit',
        '"from India" "{company}" engineer visa sponsorship site:teamblind.com',
    ],
}


# ---------------------------------------------------------------------------
# Company discovery
# Replaces the fixed COMPANIES list. Each loop the agent searches live job
# postings, extracts company names with Qwen, and builds the research list.
# The registry (jobs/discovered_companies.json) accumulates across loops so
# previously found companies are never lost.
# ---------------------------------------------------------------------------

DISCOVERED_FILE = JOBS_DIR / "discovered_companies.json"

# Companies to always exclude from discovery (outsourcing, consulting, generic enterprise)
DISCOVERY_BLOCKLIST = {
    "cognizant", "infosys", "tcs", "wipro", "accenture", "pwc", "deloitte",
    "kpmg", "ey", "ernst & young", "tech mahindra", "capgemini", "hcl",
    "ibm", "oracle", "sap", "salesforce", "servicenow", "vmware",
    "gainwell", "asal technologies", "quest global", "swiss re",
    "jpmorgan", "goldman sachs", "morgan stanley", "barclays", "hsbc",
    "amazon", "google", "meta", "apple", "microsoft",   # too large — not relevant
}

DISCOVERY_QUERIES = [
    '"{role}" "we are hiring" OR "open role" OR "apply now" 2025',
    '"{role}" job opening AI startup 2025',
    'site:wellfound.com "{role}" 2025',
    'site:news.ycombinator.com "who is hiring" "{role}" 2025',
    'site:ycombinator.com/jobs "{role}" AI 2025',
    '"{role}" AI company hiring remote 2025',
    '"{role}" startup hiring March 2025',
    '"we are looking for" "{role}" AI company 2025',
]

DISCOVERY_PROMPT = """You are extracting company names from job search results.

Each result has a Title, URL, and Snippet. Extract the names of companies that appear to be hiring AI or ML engineers.

IMPORTANT — company names are often in the URL, not just the snippet text. Examples:
- "careers.anthropic.com/..." → company is "Anthropic"
- "openai.com/careers/..." → company is "OpenAI"
- "jobs.lever.co/cohere/..." → company is "Cohere"
- "mistral.ai/careers/..." → company is "Mistral AI"
- "wellfound.com/jobs/at/scale-ai/..." → company is "Scale AI"
- "greenhouse.io/jobs/huggingface/..." → company is "Hugging Face"

Return ONLY a valid JSON object — no preamble, no markdown fences:
{{
  "companies": [
    {{
      "name": "official company name",
      "role": "job title or null",
      "location": "city/country/remote or null"
    }}
  ]
}}

Rules:
- Extract from URLs first — they are more reliable than snippets.
- ONLY include companies that are AI-native or have a strong AI research/product focus.
  GOOD examples: Anthropic, OpenAI, Mistral AI, Cohere, Hugging Face, Scale AI, Together AI,
                 Stability AI, Perplexity, Character.ai, Inflection AI, Runway, Adept, xAI.
  BAD examples (exclude these types):
    - IT outsourcing / consulting: Cognizant, Infosys, TCS, Wipro, Accenture, PwC, Deloitte, Tech Mahindra
    - Generic enterprise tech: IBM, Oracle, SAP, Capgemini
    - Staffing agencies or job boards: Naukri, Wellfound, Lever, Greenhouse, Indeed
    - Banks, insurance, healthcare companies using AI as a tool (Swiss Re, JPMorgan, etc.)
- Use clean official names: "Anthropic" not "Anthropic Inc", "Hugging Face" not "huggingface".
- If unsure whether a company qualifies, exclude it — precision over recall.
- Return an empty companies list if no clearly AI-native companies are found.

SEARCH RESULTS:
{content}"""


def load_discovered_companies() -> dict:
    """Load the accumulated company registry from disk."""
    if DISCOVERED_FILE.exists():
        try:
            return json.loads(DISCOVERED_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"companies": {}, "last_updated": None}


def save_discovered_companies(registry: dict) -> None:
    """Persist the company registry to disk."""
    from datetime import datetime
    JOBS_DIR.mkdir(exist_ok=True)
    registry["last_updated"] = datetime.utcnow().isoformat()
    DISCOVERED_FILE.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def discover_companies() -> list[str]:
    """
    Search live job postings for companies hiring for JOB_ROLES and return a
    deduplicated list of company names to research this loop.

    Strategy:
    - Rotate through JOB_ROLES and DISCOVERY_QUERIES.
    - Use DuckDuckGo search snippets directly (no full page fetch) for speed.
    - Extract company names with Qwen using DISCOVERY_PROMPT.
    - Accumulate into the registry (jobs/discovered_companies.json).
    - Sort by times-seen (more sightings = more credible hiring signal).
    - Return the top MAX_COMPANIES for this loop.
    """
    from datetime import datetime

    registry = load_discovered_companies()
    known    = registry.get("companies", {})

    print(f"\n{'='*60}")
    print(f"  [discovery] Searching live job postings for AI/ML roles")
    print(f"  [discovery] Tracking {len(known)} companies from previous loops")
    print(f"{'='*60}")

    new_count  = 0
    query_num  = 0
    total_queries = len(JOB_ROLES) * len(DISCOVERY_QUERIES)

    for role in JOB_ROLES:
        for query_template in DISCOVERY_QUERIES:
            query_num += 1
            query = query_template.replace("{role}", role)

            print(f"  [{query_num}/{total_queries}] searching: {query[:70]}")
            results = websearch(query, max_results=10, timelimit="m")

            if not results:
                print(f"           → no results")
                continue

            print(f"           → {len(results)} results — extracting company names...")

            # Build structured result text — URLs first (most reliable for company names)
            combined = "\n\n".join(
                f"Result {i+1}:\n"
                f"  Title:   {r.get('title', '')}\n"
                f"  URL:     {r.get('href', '')}\n"
                f"  Snippet: {r.get('body', '')}"
                for i, r in enumerate(results)
            )[:4000]

            prompt = DISCOVERY_PROMPT.format(content=combined)
            raw    = ollama_extract(prompt, model=DISCOVERY_MODEL)
            parsed = safe_json_parse(raw)

            if not parsed:
                print(f"           → Qwen parse failed: {raw[:120]!r}")
                continue

            # Collect URLs from this search to store as evidence
            source_urls = [r.get("href", "") for r in results if r.get("href")]

            found_this_query = []
            for entry in parsed.get("companies", []):
                name = (entry.get("name") or "").strip()
                if not name or len(name) < 2:
                    continue

                # Block known low-quality companies
                if name.lower() in DISCOVERY_BLOCKLIST:
                    continue

                # Case-insensitive dedup
                existing = next((k for k in known if k.lower() == name.lower()), None)
                if existing:
                    known[existing]["loops_seen"] = known[existing].get("loops_seen", 0) + 1
                    # Accumulate new source URLs (deduped)
                    existing_urls = known[existing].setdefault("source_urls", [])
                    for u in source_urls:
                        if u and u not in existing_urls:
                            existing_urls.append(u)
                    found_this_query.append(f"{name} (seen before)")
                else:
                    known[name] = {
                        "role":        entry.get("role"),
                        "location":    entry.get("location"),
                        "loops_seen":  1,
                        "discovered":  datetime.utcnow().strftime("%Y-%m-%d"),
                        "source_urls": source_urls[:5],   # store up to 5 source links
                    }
                    new_count += 1
                    found_this_query.append(f"+ {name}")

            if found_this_query:
                print(f"           → {', '.join(found_this_query)}")
            else:
                raw_peek = raw.strip()[:160].replace("\n", " ")
                print(f"           → no companies extracted  [qwen said: {raw_peek!r}]")

    registry["companies"] = known
    save_discovered_companies(registry)

    # Prioritise by times seen (companies appearing in more postings are more active hirers)
    sorted_names = sorted(
        known.keys(),
        key=lambda n: known[n].get("loops_seen", 0),
        reverse=True,
    )
    selected = sorted_names[:MAX_COMPANIES]

    print(f"\n  [discovery] {new_count} new companies found this loop")
    print(f"  [discovery] Researching {len(selected)}: {', '.join(selected)}")
    return selected


def build_location_queries(company: str, dossier: dict | None = None) -> list[str]:
    """
    Build location-specific queries based on where the company operates.

    Detection order:
    1. Use dossier["visa_and_location"] if already researched (avoids redundant searches).
    2. Fall back to COMPANY_LOCATIONS config (empty by default for dynamic discovery).
    3. Default to "unknown" — search both India boards and overseas visa intel.

    - "india"    → search Indian job boards (Naukri, Instahyre, etc.)
    - "overseas" → search visa sponsorship + relocation intel
    - "both"     → search both
    - "unknown"  → search both and let the agent figure it out
    """
    # Infer location from previously gathered dossier data
    location_type = "unknown"
    if dossier:
        visa_data  = dossier.get("visa_and_location", {})
        has_india  = visa_data.get("has_india_office")
        sponsors   = visa_data.get("sponsors_visa")
        if has_india is True:
            location_type = "india"
        elif has_india is False and sponsors is not None:
            location_type = "overseas"

    # Fall back to static config (empty dict by default)
    if location_type == "unknown":
        location_type = COMPANY_LOCATIONS.get(company, "unknown")

    queries = []

    if location_type in ("india", "both", "unknown"):
        for board in INDIA_JOB_BOARDS:
            queries.append(f'"{company}" AI engineer {board}')
        queries += [
            f'"{company}" Bengaluru office AI engineer jobs',
            f'"{company}" India remote work policy engineer',
            f'"{company}" hiring Bengaluru 2025',
        ]

    if location_type in ("overseas", "both", "unknown") and CANDIDATE_NEEDS_VISA:
        for visa in VISA_TYPES_OF_INTEREST:
            queries.append(f'"{company}" "{visa}" visa sponsorship engineer')
        for source in OVERSEAS_VISA_SOURCES:
            queries.append(f'"{company}" India engineer visa sponsored {source}')
        queries += [
            f'"{company}" relocation assistance India engineer',
            f'"{company}" sponsor work visa international hire 2025',
            f'"I got sponsored" OR "they sponsored" "{company}" India engineer',
        ]

    return queries

# Direct URLs to always fetch (high-value primary sources)
# Agent: add company-specific career pages, blog URLs here as you discover them
DIRECT_URLS = {
    "Anthropic": [
        "https://www.anthropic.com/news",
        "https://www.anthropic.com/careers",
        "https://www.crunchbase.com/organization/anthropic",
    ],
    "OpenAI": [
        "https://openai.com/news",
        "https://openai.com/careers",
        "https://www.crunchbase.com/organization/openai",
    ],
    "Mistral AI": [
        "https://mistral.ai/news",
        "https://mistral.ai/careers",
        "https://www.crunchbase.com/organization/mistral-ai",
    ],
    "Cohere": [
        "https://cohere.com/blog",
        "https://cohere.com/careers",
        "https://www.crunchbase.com/organization/cohere-inc",
    ],
}

# ---------------------------------------------------------------------------
# Extraction prompt templates
# Agent: tune these prompts to improve extraction quality from Qwen.
# Key levers: specificity of schema, examples, instruction clarity.
# ---------------------------------------------------------------------------

EXTRACTION_PROMPTS = {

    "funding_and_news": """You are a financial intelligence analyst extracting data about {company}.

Read the web page below and extract FUNDING and RECENT NEWS information.

Return ONLY a valid JSON object — no preamble, no markdown fences, starting with {{ ending with }}:
{{
  "funding_round": "Series A/B/C/D/E or Seed or null",
  "amount_usd_millions": number or null,
  "announced_date": "YYYY-MM or YYYY or null",
  "lead_investor": "investor name or null",
  "other_investors": ["name1", "name2"] or [],
  "valuation_usd_billions": number or null,
  "total_funding_usd_millions": number or null,
  "recent_news": ["one-line summary of news item", ...],
  "product_launches": ["product name or feature announced", ...],
  "key_partnerships": ["partner name or deal description", ...],
  "confidence": "high or medium or low"
}}

Only include information explicitly stated. Return null for missing fields. Do not guess.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",

    "interview_process": """You are a career intelligence analyst extracting interview process data about {company}.

Read the web page below. Extract information about their AI/ML/Software Engineer INTERVIEW PROCESS.

Return ONLY a valid JSON object — no preamble, no markdown fences:
{{
  "num_rounds": number or null,
  "round_types": ["phone screen", "technical", "system design", "hiring manager", ...] or [],
  "coding_difficulty": "leetcode easy/medium/hard or null",
  "topics_covered": ["LLM internals", "MLSys", "system design", "DSA", ...] or [],
  "take_home_assignment": true or false or null,
  "timeline_weeks": number or null,
  "interviewers": ["IC engineers", "hiring manager", "cross-functional", ...] or [],
  "positive_signals": ["what candidates said went well", ...] or [],
  "negative_signals": ["complaints or red flags", ...] or [],
  "offer_details": "notes on comp structure, negotiation, equity or null",
  "role_level": "L3/L4/L5/senior/staff or null",
  "confidence": "high or medium or low"
}}

Only include information explicitly stated. Return null for missing fields.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",

    "recruiter_contacts": """You are a talent intelligence analyst extracting recruiter and hiring contact data about {company}.

Read the web page below and extract RECRUITER and HIRING MANAGER contact information.

Return ONLY a valid JSON object — no preamble, no markdown fences:
{{
  "recruiters": [
    {{
      "name": "full name or null",
      "title": "job title or null",
      "linkedin_url": "URL or null",
      "focus_area": "AI/ML roles, engineering, etc. or null"
    }}
  ],
  "hiring_managers": [
    {{
      "name": "full name or null",
      "title": "VP Eng, Director ML, etc. or null",
      "linkedin_url": "URL or null",
      "team": "team name or null"
    }}
  ],
  "contact_tips": ["best way to reach them", ...] or [],
  "open_roles": ["role title", ...] or [],
  "confidence": "high or medium or low"
}}

Only include information explicitly stated. Return null for missing fields.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",

    "past_hires": """You are a talent intelligence analyst identifying recent hires at {company}.

Read the web page below and extract information about PEOPLE WHO RECENTLY JOINED {company}.

Return ONLY a valid JSON object — no preamble, no markdown fences:
{{
  "recent_hires": [
    {{
      "name": "full name or null",
      "role": "job title or null",
      "prior_company": "previous employer or null",
      "prior_role": "previous job title or null",
      "education": "university or degree or null",
      "join_date": "YYYY-MM or YYYY or null",
      "research_focus": "LLMs, RLHF, MLSys, etc. or null"
    }}
  ],
  "hiring_patterns": ["observations about where they hire from", ...] or [],
  "preferred_backgrounds": ["ex-Google", "PhD Stanford", "ex-DeepMind", ...] or [],
  "confidence": "high or medium or low"
}}

Only include people explicitly confirmed as recently joining {company}. Do not guess.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",

    "company_product": """You are a technology intelligence analyst researching {company}.

Read the web page below and extract COMPANY, PRODUCT, and TECHNOLOGY STACK information.

Return ONLY a valid JSON object — no preamble, no markdown fences:
{{
  "core_product": "one sentence description or null",
  "target_customers": "enterprise, developers, consumers, etc. or null",
  "tech_stack": ["Python", "PyTorch", "Kubernetes", "Rust", ...] or [],
  "infrastructure": "cloud provider, GPU clusters, etc. or null",
  "open_source_repos": ["repo name", ...] or [],
  "recent_blog_topics": ["topic or title of recent post", ...] or [],
  "engineering_values": ["what they emphasize in eng culture", ...] or [],
  "research_areas": ["RLHF", "interpretability", "multimodal", ...] or [],
  "required_skills_in_jds": ["skills seen in job descriptions", ...] or [],
  "confidence": "high or medium or low"
}}

Only include information explicitly stated. Return null for missing fields.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",

    "visa_and_location": """You are a relocation and immigration intelligence analyst.
The candidate is based in Bengaluru, India and is researching {company} for job opportunities.

Read the web page below and extract LOCATION, OFFICE, REMOTE WORK, VISA SPONSORSHIP,
and RELOCATION information relevant to an Indian software/AI engineer.

Return ONLY a valid JSON object — no preamble, no markdown fences, starting with {{ ending with }}:
{{
  "has_india_office": true or false or null,
  "india_office_cities": ["Bengaluru", "Hyderabad", "Mumbai", ...] or [],
  "has_bengaluru_office": true or false or null,
  "remote_ok_from_india": true or false or null,
  "remote_policy": "fully remote / hybrid / in-office or null",
  "overseas_offices": ["San Francisco", "London", "Paris", "Toronto", ...] or [],
  "sponsors_visa": true or false or null,
  "visa_types_sponsored": ["H-1B", "O-1", "Tier 2", "Global Talent", "Tech Visa", ...] or [],
  "relocation_support": true or false or null,
  "relocation_details": "what they cover: flights, housing stipend, moving costs or null",
  "indian_engineers_hired": true or false or null,
  "evidence_of_india_hires": ["name, post, or article confirming an Indian hire", ...] or [],
  "salary_india_inr": "salary range in INR if found or null",
  "salary_overseas_usd": "salary range in USD if found or null",
  "notes_for_indian_candidate": "any other useful info for someone applying from India or null",
  "confidence": "high or medium or low"
}}

Only include information explicitly stated. Return null for fields not mentioned. Do not guess.

PAGE TITLE: {title}
PAGE URL: {url}
PAGE CONTENT:
{content}""",
}

# ---------------------------------------------------------------------------
# Section-to-dossier key mapping
# Agent: restructure this if you change the dossier schema
# ---------------------------------------------------------------------------

SECTION_MERGE_KEYS = {
    "funding_and_news":   ["funding_round", "amount_usd_millions", "announced_date",
                           "lead_investor", "other_investors", "valuation_usd_billions",
                           "total_funding_usd_millions", "recent_news",
                           "product_launches", "key_partnerships"],
    "interview_process":  ["num_rounds", "round_types", "coding_difficulty",
                           "topics_covered", "take_home_assignment", "timeline_weeks",
                           "interviewers", "positive_signals", "negative_signals",
                           "offer_details", "role_level"],
    "recruiter_contacts": ["recruiters", "hiring_managers", "contact_tips", "open_roles"],
    "past_hires":         ["recent_hires", "hiring_patterns", "preferred_backgrounds"],
    "company_product":    ["core_product", "target_customers", "tech_stack",
                           "infrastructure", "open_source_repos", "recent_blog_topics",
                           "engineering_values", "research_areas", "required_skills_in_jds"],
    "visa_and_location":  ["has_india_office", "india_office_cities", "has_bengaluru_office",
                           "remote_ok_from_india", "remote_policy", "overseas_offices",
                           "sponsors_visa", "visa_types_sponsored", "relocation_support",
                           "relocation_details", "indian_engineers_hired",
                           "evidence_of_india_hires", "salary_india_inr",
                           "salary_overseas_usd", "notes_for_indian_candidate"],
}

# ---------------------------------------------------------------------------
# Section priority logic
# Agent: change this to focus effort on the weakest sections
# ---------------------------------------------------------------------------

def pick_section_order(dossier: dict) -> list[str]:
    """
    Return sections in priority order for this company.
    Current strategy:
      1. visa_and_location FIRST — no point researching a company you can't work at
      2. funding_and_news second — is the company healthy?
      3. Remaining sections sorted weakest-first
    Agent: tune this ordering strategy each loop.
    """
    from tools import score_section

    # Gate-check sections first — answer "can I even work here?" before anything else
    priority_first = ["visa_and_location", "funding_and_news"]

    remaining = [s for s in SECTION_WEIGHTS if s not in priority_first]
    remaining_scored = sorted(
        remaining,
        key=lambda s: score_section(dossier.get(s, {}))
    )
    return priority_first + remaining_scored


# ---------------------------------------------------------------------------
# Low-level fetch + extract helper
# Centralises the fetch → extract → merge pipeline so it can be reused
# by both the normal query pass and the gap-fill pass.
# ---------------------------------------------------------------------------

def _fetch_and_extract(
    url:     str,
    title:   str,
    section: str,
    company: str,
    dossier: dict,
) -> int:
    """
    Fetch one URL, run Qwen extraction for the given section, merge into dossier.

    Returns the number of new facts added (0 on any failure or already-visited URL).
    Increments the internal fetch counter (rate limiting) via webfetch().
    """
    if is_visited(url, dossier) or is_blocked(url, dossier):
        return -1   # sentinel: caller should not count this against url budget

    content, ok = webfetch(url)
    mark_visited(url, dossier)

    if not ok:
        if "403" in content or "Cloudflare" in content:
            mark_blocked(url, dossier)
        print(f"    [fetch fail] {url[:60]}")
        return 0

    print(f"    [fetched] {url[:70]}")
    print(f"    [qwen]    extracting {section}...")

    prompt_template = EXTRACTION_PROMPTS[section]
    prompt = prompt_template.format(
        company = company,
        title   = title,
        url     = url,
        content = content,
    )

    raw    = smart_extract(prompt)
    parsed = safe_json_parse(raw)

    if parsed is None or "error" in parsed:
        retry_prompt = (
            prompt
            + "\n\nIMPORTANT: Your response must be ONLY valid JSON."
              " Start with { and end with }. No other text."
        )
        parsed = safe_json_parse(smart_extract(retry_prompt))

    # Reject if still None, has an error key, or is just an error wrapper
    if parsed is None or "error" in parsed:
        key = f"_raw_{url_hash(url)}"
        dossier["_raw_extractions"][key] = raw[:500]
        print(f"    [parse fail] stored raw under {key}")
        return 0

    confidence = parsed.get("confidence", "medium")
    if confidence == "low":
        add_note(f"Skipped low-confidence extraction from {url[:50]}", dossier)
        return 0

    section_data = dossier.setdefault(section, {})
    added        = merge_facts(section_data, parsed)

    if added > 0:
        print(f"    [+{added} facts] confidence={confidence}")
    else:
        print(f"    [no new facts] confidence={confidence}")

    return added


# ---------------------------------------------------------------------------
# Query performance memory
# Tracks per-(section, query_template) fact yield across loops.
# Queries that have been tried 2+ times and never produced a fact are skipped.
# ---------------------------------------------------------------------------

def _query_key(section: str, query_template: str) -> str:
    """Stable key identifying a (section, query_template) pair in dossier stats."""
    return f"{section}::{query_template[:80]}"


def record_query_result(section: str, query_template: str, facts: int, dossier: dict) -> None:
    """Accumulate lifetime fact count and run count for one query template."""
    stats = dossier.setdefault("_query_stats", {})
    key   = _query_key(section, query_template)
    entry = stats.get(key, {"runs": 0, "facts": 0})
    entry["runs"]  += 1
    entry["facts"] += facts
    stats[key]      = entry


def should_skip_query(section: str, query_template: str, dossier: dict, min_runs: int = 2) -> bool:
    """
    Return True when a query has been run enough times and never found anything.
    Prevents wasting URL budget on permanently empty queries.
    """
    stats = dossier.get("_query_stats", {})
    entry = stats.get(_query_key(section, query_template))
    if not entry:
        return False
    return entry["runs"] >= min_runs and entry["facts"] == 0


# ---------------------------------------------------------------------------
# Adaptive URL budget
# Low-scoring sections get more fetch attempts; near-complete ones get fewer.
# ---------------------------------------------------------------------------

def adaptive_max_urls(dossier: dict, section: str, base: int = 6) -> int:
    """
    Return how many URLs to fetch for a section based on its current score.

    Score bands:
      >=95  → 2   (nearly done, just a quick freshness check)
      >=70  → 4   (decent, modest investment)
      >=40  → base (normal)
      <40   → base + 4 (low score — invest harder)
    """
    from tools import score_section
    score = score_section(dossier.get(section, {}))
    if score >= 95:
        return 2
    if score >= 70:
        return 4
    if score >= 40:
        return base
    return base + 4


# ---------------------------------------------------------------------------
# Gap-fill query generator
# After the normal query pass, inspect dossier for null fields and generate
# targeted follow-up queries that directly address what's still missing.
# ---------------------------------------------------------------------------

def generate_gap_queries(company: str, section: str, dossier: dict) -> list[str]:
    """
    Analyse the current dossier section and return targeted search queries
    for fields that are still null or empty.

    These are appended to the search queue if URL budget remains after the
    normal query pass — so they only run when there is spare capacity.
    """
    data    = dossier.get(section, {})
    queries = []

    if section == "funding_and_news":
        if not data.get("funding_round") and not data.get("amount_usd_millions"):
            queries.append(f'"{company}" funding raised 2024 OR 2025 million')
            queries.append(f'"{company}" investment round announcement site:techcrunch.com')
        if not data.get("lead_investor"):
            queries.append(f'"{company}" lead investor who funded')
        if not data.get("valuation_usd_billions"):
            queries.append(f'"{company}" valuation billion 2024 OR 2025')
        if not data.get("recent_news"):
            queries.append(f'"{company}" news announcement March 2025')
        # Use known investor to find more details about the deal
        inv = data.get("lead_investor")
        if inv:
            queries.append(f'"{company}" "{inv}" investment partnership')

    elif section == "interview_process":
        if not data.get("num_rounds"):
            queries.append(f'"{company}" AI engineer how many interview rounds')
        if not data.get("topics_covered"):
            queries.append(f'"{company}" ML engineer interview LLM coding system design topics')
        if not data.get("timeline_weeks"):
            queries.append(f'"{company}" offer timeline weeks engineer 2024 2025')
        if not data.get("coding_difficulty"):
            queries.append(f'"{company}" leetcode difficulty interview easy medium hard')
        if not data.get("offer_details"):
            queries.append(f'"{company}" software engineer offer compensation equity negotiation')

    elif section == "recruiter_contacts":
        if not data.get("recruiters"):
            queries.append(f'"{company}" technical recruiter AI ML LinkedIn name 2025')
            queries.append(f'"{company}" talent acquisition engineering recruiter')
        if not data.get("open_roles"):
            queries.append(f'"{company}" open positions AI engineer apply 2025')
        if not data.get("hiring_managers"):
            queries.append(f'"{company}" director engineering ML team hiring manager LinkedIn')

    elif section == "past_hires":
        if not data.get("recent_hires"):
            queries.append(f'"joined {company}" AI engineer researcher 2025')
            queries.append(f'"excited to join" OR "starting at" "{company}" engineer 2025')
        if not data.get("hiring_patterns"):
            queries.append(f'"{company}" where do they hire engineers background alma mater')
        if not data.get("preferred_backgrounds"):
            queries.append(f'"{company}" ex-Google OR ex-DeepMind OR ex-OpenAI engineer hired')

    elif section == "company_product":
        if not data.get("tech_stack"):
            queries.append(f'"{company}" tech stack Python PyTorch Kubernetes infrastructure 2025')
        if not data.get("open_source_repos"):
            queries.append(f'"{company}" github open source repositories 2025')
        if not data.get("research_areas"):
            queries.append(f'"{company}" research focus RLHF interpretability multimodal 2025')
        if not data.get("required_skills_in_jds"):
            queries.append(f'"{company}" job description AI engineer required skills qualifications')

    elif section == "visa_and_location":
        if data.get("has_india_office") is None:
            queries.append(f'"{company}" India office Bengaluru Hyderabad engineer')
        if data.get("sponsors_visa") is None:
            queries.append(f'"{company}" H-1B visa sponsorship AI engineer 2025')
        if not data.get("evidence_of_india_hires"):
            queries.append(f'"hired from India" OR "India hire" "{company}" engineer')
        if data.get("relocation_support") is None:
            queries.append(f'"{company}" relocation assistance package engineer international')

    return queries


# ---------------------------------------------------------------------------
# Core research function for a single (company, section)
# ---------------------------------------------------------------------------

def research_section(
    company:  str,
    section:  str,
    dossier:  dict,
    max_urls: int = 6,
) -> int:
    """
    Research one section for one company.

    Pass 1 — normal query bank: runs through QUERIES[section], skipping any
    query templates that have been run 2+ times and never produced a fact.

    Pass 2 — gap-fill: if URL budget remains after pass 1, calls
    generate_gap_queries() to build targeted queries for fields still null
    in the dossier, then runs those with the leftover budget.

    Returns: number of new facts added across both passes.
    """
    new_facts_total = 0
    urls_tried      = 0

    # For visa_and_location, use the dynamically built location queries
    if section == "visa_and_location":
        normal_queries = build_location_queries(company, dossier)
    else:
        normal_queries = QUERIES[section]

    print(f"\n  [{company}] [{section}] searching...")

    def _run_query_list(query_list: list[str], label: str = "") -> None:
        """Inner loop: search → fetch → extract for a list of query templates."""
        nonlocal new_facts_total, urls_tried

        for query_template in query_list:
            if urls_tried >= max_urls:
                break

            # Skip queries that have consistently returned nothing
            if should_skip_query(section, query_template, dossier):
                print(f"    [skip dead query] {query_template[:55]}")
                continue

            query   = query_template.replace("{company}", company)
            results = websearch(query, max_results=8)
            query_facts = 0

            if not results:
                print(f"    [no results] {query[:60]}")
                record_query_result(section, query_template, 0, dossier)
                continue

            for result in results:
                if urls_tried >= max_urls:
                    break

                url   = result.get("href", "")
                title = result.get("title", "")
                if not url:
                    continue

                added = _fetch_and_extract(url, title, section, company, dossier)
                if added == -1:
                    continue    # already visited/blocked — don't count against budget
                urls_tried  += 1
                query_facts += added
                new_facts_total += added

            record_query_result(section, query_template, query_facts, dossier)

    # --- Pass 1: normal queries ---
    _run_query_list(normal_queries, label="normal")

    # --- Pass 2: gap-fill with remaining budget ---
    if urls_tried < max_urls:
        gap_queries = generate_gap_queries(company, section, dossier)
        if gap_queries:
            remaining = max_urls - urls_tried
            print(f"  [{company}] [{section}] gap-fill: {len(gap_queries)} targeted queries"
                  f" ({remaining} URL slots left)")
            _run_query_list(gap_queries, label="gap")

    return new_facts_total


# ---------------------------------------------------------------------------
# Direct URL fetch (for known high-value pages)
# ---------------------------------------------------------------------------

def research_direct_urls(company: str, dossier: dict) -> int:
    """
    Fetch the known high-value direct URLs for a company (careers page,
    news page, Crunchbase profile) and run extraction across all sections.

    Returns: number of new facts added.
    """
    urls       = DIRECT_URLS.get(company, [])
    new_facts  = 0

    for url in urls:
        if is_visited(url, dossier) or is_blocked(url, dossier):
            continue

        content, ok = webfetch(url)
        mark_visited(url, dossier)

        if not ok:
            if "403" in content:
                mark_blocked(url, dossier)
            continue

        print(f"  [direct] {url[:70]}")

        # Run extraction for the two most relevant sections per URL type
        if "crunchbase" in url or "funding" in url or "news" in url:
            target_sections = ["funding_and_news", "company_product"]
        elif "careers" in url or "jobs" in url:
            target_sections = ["recruiter_contacts", "company_product"]
        elif "blog" in url or "engineering" in url:
            target_sections = ["company_product", "past_hires"]
        else:
            target_sections = ["funding_and_news", "company_product"]

        for section in target_sections:
            prompt_template = EXTRACTION_PROMPTS[section]
            prompt = prompt_template.format(
                company = company,
                title   = url,
                url     = url,
                content = content,
            )
            raw    = smart_extract(prompt)
            parsed = safe_json_parse(raw)

            if parsed and "error" not in parsed and parsed.get("confidence", "medium") != "low":
                section_data = dossier.setdefault(section, {})
                added        = merge_facts(section_data, parsed)
                new_facts   += added
                if added > 0:
                    print(f"    [direct +{added} facts] section={section}")

    return new_facts


# ---------------------------------------------------------------------------
# Research one company (all sections)
# ---------------------------------------------------------------------------

def research_company(company: str, max_urls_per_section: int = 6) -> tuple[dict, int]:
    """
    Run a full research pass on one company across all sections.

    Improvements over baseline:
    - Sections scoring 95+ are skipped (already complete).
    - URL budget per section scales with the section's current score via
      adaptive_max_urls() — weak sections get more fetches, strong ones fewer.

    Returns: (updated_dossier, total_new_facts)
    """
    from tools import score_section

    print(f"\n{'='*60}")
    print(f"  Researching: {company}")
    location_type = COMPANY_LOCATIONS.get(company, "unknown")
    if location_type == "india":
        print(f"  Location mode: INDIA — searching Indian job boards")
    elif location_type == "overseas":
        print(f"  Location mode: OVERSEAS — searching visa/relocation intel")
    elif location_type == "both":
        print(f"  Location mode: BOTH — India boards + visa intel")
    else:
        print(f"  Location mode: UNKNOWN — will detect from postings")
    print(f"{'='*60}")

    dossier   = load_dossier(company)
    new_facts = 0

    # Resolve location type from dossier state (smarter than static config alone)
    visa_data     = dossier.get("visa_and_location", {})
    has_india     = visa_data.get("has_india_office")
    sponsors_visa = visa_data.get("sponsors_visa")
    if has_india is True:
        location_type = "india"
    elif has_india is False and sponsors_visa is not None:
        location_type = "overseas"
    else:
        location_type = COMPANY_LOCATIONS.get(company, "unknown")

    # Step 1: Direct URLs first (high-value, always fresh)
    new_facts += research_direct_urls(company, dossier)

    # Step 2: Search-driven research for each section
    section_order = pick_section_order(dossier)

    for section in section_order:
        current_score = score_section(dossier.get(section, {}))

        # Skip sections that are already essentially complete
        if current_score >= 95:
            print(f"\n  [{company}] [{section}] score={current_score:.0f} — skipping (complete)")
            continue

        # Scale URL budget to the section's weakness
        budget = adaptive_max_urls(dossier, section, base=max_urls_per_section)
        if budget != max_urls_per_section:
            print(f"\n  [{company}] [{section}] score={current_score:.0f}"
                  f" → adaptive budget={budget} URLs")

        new_facts += research_section(
            company,
            section,
            dossier,
            max_urls=budget,
        )

    save_dossier(company, dossier)

    score = score_dossier(dossier)
    print(f"\n  {company} score: {score:.1f}/100  (+{new_facts} new facts this loop)")

    return dossier, new_facts


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

SLEEP_BETWEEN_LOOPS = 10   # seconds to pause between loops

def _run_one_loop(loop_num: int) -> None:
    """Execute one full research loop: discover → research → summarise."""
    from datetime import datetime

    refresh_ollama_timeout_cache()  # pick up new timeouts if benchmark_ollama.py was run

    loop_start  = time.time()
    total_facts = 0
    total_urls  = 0

    print(f"\nJob Research Agent — loop {loop_num}")
    print(f"Roles: {', '.join(JOB_ROLES[:3])}...")
    print(f"Discovery model:  {DISCOVERY_MODEL}")
    print(f"Extraction model: {EXTRACTION_MODEL}  →  fallback: {FALLBACK_MODEL}")
    print(f"Time: {datetime.utcnow().isoformat()}")
    print(f"Model health:")
    print_model_health()

    # Phase 1: Discover which companies are actively hiring this loop
    companies = discover_companies()

    if not companies:
        print("\n[warn] No companies discovered this loop. Skipping research phase.")
        return

    # Scores before this loop (for delta calculation)
    scores_before = score_all(companies)

    # Phase 2: Research each discovered company
    for company in companies:
        dossier, new_facts = research_company(
            company,
            max_urls_per_section=6,
        )
        total_facts += new_facts
        total_urls  += len(dossier.get("_visited_urls", []))
        _save_model_stats()   # persist model health after each company

    # Scores after this loop
    scores_after = score_all(companies)

    log_summary(
        scores_before = scores_before,
        scores_after  = scores_after,
        new_facts     = total_facts,
        urls_visited  = total_urls,
        loop_start    = loop_start,
    )


def main():
    _load_model_stats()

    print(f"\n{'#'*60}")
    print(f"  Job Research Agent — continuous mode")
    print(f"  Ctrl+C to stop at any time.")
    print(f"  All data saves after every company — safe to interrupt.")
    print(f"{'#'*60}")

    loop_num = 0
    while True:
        loop_num += 1
        try:
            _run_one_loop(loop_num)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            import traceback
            print(f"\n[loop {loop_num} ERROR] {e}")
            traceback.print_exc()
            print(f"[loop {loop_num}] Sleeping 30s before retrying...")
            time.sleep(30)
            continue

        print(f"\n[loop {loop_num} complete] sleeping {SLEEP_BETWEEN_LOOPS}s...")
        time.sleep(SLEEP_BETWEEN_LOOPS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupted] All data already saved. Goodbye.")
        sys.exit(0)