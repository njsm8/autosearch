"""
config.py — Candidate location, visa configuration, and job search settings.

The agent discovers target companies dynamically from live job postings —
there is no fixed company list. Configure what roles you want and the agent
builds the research list automatically each loop.

Do NOT change SECTION_WEIGHTS — those are fixed in tools.py.
"""

# ---------------------------------------------------------------------------
# Your location
# ---------------------------------------------------------------------------

CANDIDATE_LOCATION   = "Bengaluru"   # Your city
CANDIDATE_COUNTRY    = "India"       # Your country
CANDIDATE_NEEDS_VISA = True          # Set False if you already have work auth abroad

# ---------------------------------------------------------------------------
# Job search configuration
# The agent searches for companies actively hiring for these roles.
# Add or remove roles to widen/narrow the discovery net.
# ---------------------------------------------------------------------------

JOB_ROLES = [
    "AI engineer",
    "ML engineer",
    "machine learning engineer",
    "LLM engineer",
    "research engineer AI",
    "research scientist AI",
    "AI research scientist",
]

# Maximum number of companies to actively research per loop.
# Higher = more thorough but slower loops. Recommended: 6-10.
MAX_COMPANIES = 8

# ---------------------------------------------------------------------------
# Model configuration
# Two-model strategy: fast model for simple discovery, capable model for
# deep structured extraction from web pages.
#
# DISCOVERY_MODEL — extracts company names from search snippets.
#   Simple task → use the smallest/fastest model you have.
#   qwen2.5:7b is ideal. qwen2.5-coder:7b also works (coder models handle JSON well).
#
# EXTRACTION_MODEL — extracts complex structured JSON from full web pages.
#   More demanding → use a more capable model.
#   qwen2.5:14b or qwen3.5:9b (or qwen3.5:9b-q4_K_M for local speed).
# ---------------------------------------------------------------------------

DISCOVERY_MODEL  = "qwen2.5-coder:7b"   # fast local — just finding company names from snippets

# Primary extraction model (cloud). Used for all deep structured extraction.
# Falls back to FALLBACK_MODEL automatically if this fails or hits rate limits.
EXTRACTION_MODEL = "qwen3.5:cloud"

# Local fallback when cloud fails or is degraded.
# Use the Q4_K_M GGUF tag if you pulled the quantized build — much faster / less VRAM
# than full-precision qwen3.5:9b on the same GPU. Quality is usually very close.
FALLBACK_MODEL   = "qwen3.5:9b-q4_K_M"

# ---------------------------------------------------------------------------
# Company locations — left empty; the agent detects this from job postings.
# You can pre-fill entries here to skip the detection step for known companies:
#   "india"    = has India office — search Indian job boards
#   "overseas" = no India presence — search visa/relocation intel
#   "both"     = India office + overseas roles
#   "unknown"  = agent detects from postings (default for all new companies)
# ---------------------------------------------------------------------------

COMPANY_LOCATIONS: dict[str, str] = {}

# ---------------------------------------------------------------------------
# Indian job boards — searched when company location is "india" or "both"
# ---------------------------------------------------------------------------

INDIA_JOB_BOARDS = [
    "site:naukri.com",
    "site:linkedin.com/in",
    "site:instahyre.com",
    "site:cutshort.io",
    "site:wellfound.com",      # AngelList India
    "site:iimjobs.com",
]

# ---------------------------------------------------------------------------
# Visa types to research for overseas companies
# ---------------------------------------------------------------------------

VISA_TYPES_OF_INTEREST = [
    "H-1B",           # USA
    "O-1",            # USA (extraordinary ability — faster path)
    "Tier 2",         # UK Skilled Worker
    "Global Talent",  # UK (for AI researchers)
    "EU Blue Card",   # Europe
    "Tech Visa",      # France (Mistral is Paris-based)
    "Canadian PR",    # Cohere is Toronto-based
]

# ---------------------------------------------------------------------------
# Community sources for visa + relocation intel
# ---------------------------------------------------------------------------

OVERSEAS_VISA_SOURCES = [
    "site:reddit.com/r/immigration",
    "site:reddit.com/r/IWantOut",         # Indians moving abroad
    "site:reddit.com/r/cscareerquestions",
    "site:reddit.com/r/MachineLearning",
    "site:teamblind.com",
    "site:levels.fyi",
    "site:glassdoor.com",
]