# job-research-agent

This is an autonomous job intelligence agent. Instead of training a model, you are building
a comprehensive detective-style dossier on target AI companies. You run indefinitely,
searching the web, fetching pages, extracting structured intel, and enriching each company
profile until manually stopped.

---

## Setup

To set up a new research run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar30`). The branch
   `jobresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b jobresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `tools.py` — fixed. websearch, webfetch, ollama_extract, score_dossier. Do NOT modify.
   - `researcher.py` — the file you modify. Research queries, extraction prompts, strategy.
   - `config.py` — target companies list and section weights. Do NOT modify.
4. **Verify Ollama is running**: Check that `ollama list` shows `qwen2.5:14b` (or your chosen
   model). If not, tell the human to run `ollama pull qwen2.5:14b`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. Baseline score
   will be recorded after the first loop.
6. **Initialize dossiers**: Create `jobs/` directory. Each company gets its own `.json` file.
7. **Confirm and go**: Confirm setup looks good, then kick off the research loop.

---

## Target Companies

You are researching exactly these 4 companies (defined in `config.py`, do not change):

```
COMPANIES = [
    "Anthropic",
    "OpenAI",
    "Mistral AI",
    "Cohere"
]
```

You may be given different companies by the user — update `config.py` before starting.

---

## What You Are Researching

For each company, you build a living dossier with these sections. Each section has a weight
that contributes to the overall completeness score (your metric — higher is better):

### Section 1 — `funding_and_news` (weight: 25%)
The most important section. You are a financial detective.
- Latest funding round: amount, date, lead investors, valuation
- Total funding to date
- Recent news in the last 30 days: product launches, partnerships, hires, pivots
- Investor names and their other portfolio companies
- Any layoffs, restructuring, or strategic shifts
- Revenue signals (ARR estimates, enterprise deals, pricing changes)

**Sources to hit (in order):**
1. Crunchbase — `{company} crunchbase funding`
2. TechCrunch — `{company} TechCrunch 2025`
3. The Information / Bloomberg — `{company} funding round site:theinformation.com`
4. SEC EDGAR — only if public: `{company} SEC filing`
5. Twitter/X — founder and investor announcements
6. Company press releases — `{company} press release funding 2025`

### Section 2 — `interview_process` (weight: 25%)
Full detective breakdown of how they hire AI engineers:
- Number of rounds and format (phone screen, take-home, onsite, system design)
- What topics come up: LLM internals, MLOps, coding (DSA level), system design scale
- Typical timeline from application to offer
- Who interviews you (hiring manager, IC engineers, cross-functional)
- Red flags or green flags mentioned by candidates
- Offer components and negotiation culture

**Sources to hit:**
1. Glassdoor — `{company} AI engineer interview Glassdoor`
2. Blind — `{company} interview experience Blind`
3. Leetcode Discuss — `{company} interview questions`
4. Reddit — `site:reddit.com {company} ML engineer interview`
5. levels.fyi — `{company} software engineer interview levels.fyi`

### Section 3 — `recruiter_contacts` (weight: 20%)
Find the actual humans who hire:
- Recruiter names and LinkedIn URLs for AI/ML roles
- Hiring manager names (team leads, directors of engineering)
- TA (talent acquisition) team structure
- Best way to reach them (LinkedIn DM, referral, events)
- Any recent recruiter posts about open roles

**Sources to hit:**
1. LinkedIn — `{company} technical recruiter AI LinkedIn`
2. Twitter/X — `{company} recruiter hiring`
3. GitHub — `{company} engineer profile` (find engineers, work backwards to hiring manager)
4. Company careers page — fetch directly

### Section 4 — `past_hires` (weight: 15%)
Who did they recently hire and where did they come from?
- AI engineers who joined in the last 6 months (LinkedIn "recently joined")
- Their backgrounds: prior companies, education, research focus
- Patterns: do they prefer ex-Google? ex-academia? specific PhD programs?
- Any notable researchers who joined recently

**Sources to hit:**
1. LinkedIn — `{company} AI engineer "joined" 2024 OR 2025`
2. Twitter/X — "excited to join {company}" OR "starting at {company}"
3. Company blog — `{company} blog new team member`
4. Papers/arxiv — new affiliations with {company}

### Section 5 — `company_product` (weight: 15%)
Understand what they actually build and how they think:
- Core product and what problem it solves
- Tech stack and infrastructure (from job descriptions, blog posts, talks)
- Engineering culture and values
- Open source contributions (GitHub activity)
- Recent engineering blog posts and what they reveal about priorities
- Product roadmap signals

**Sources to hit:**
1. Engineering blog — `{company} engineering blog 2025`
2. GitHub — `github.com/{company}` (stars, recent commits, repos)
3. YouTube — `{company} engineering talk 2025`
4. Job descriptions — fetch careers page, extract required tech stack
5. Papers — `{company} arxiv paper 2025`

---

## The Metric: `completeness_score`

This is your `val_bpb` equivalent. It is computed in `tools.py` (fixed, do not change).

```
completeness_score = weighted average across all 5 sections
                     where each section score = filled_fields / total_fields * 100

Overall range: 0 to 100. Higher is better.
```

Each company gets its own score. The logged metric is the **average across all 4 companies**.

A section is considered "filled" when it has at least 3 substantive facts (not empty strings,
not "unknown", not placeholder text).

Target scores:
- 0-30: Barely started
- 30-60: Partial intel
- 60-80: Good dossier
- 80-90: Strong dossier
- 90+: Detective-grade complete

---

## Output Format

After each research loop, the script prints a summary like this:

```
---
avg_completeness:    72.50
anthropic_score:     81.00
openai_score:        78.50
mistral_score:       65.00
cohere_score:        65.50
new_facts_found:     47
urls_visited:        23
loop_duration_sec:   312.4
```

Extract the key metric from the log file:

```bash
grep "^avg_completeness:" run.log
```

---

## Logging Results

When a loop finishes, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	avg_completeness	new_facts	status	description
```

1. git commit hash (short, 7 chars)
2. avg_completeness score (e.g. 72.500000)
3. new facts found this loop (integer)
4. status: `keep`, `discard`, or `crash`
5. short description of what strategy this loop tried

Example:

```
commit	avg_completeness	new_facts	status	description
a1b2c3d	45.250000	89	keep	baseline — first loop all 5 sections
b2c3d4e	61.750000	64	keep	added Crunchbase + SEC fetches for funding
c3d4e5f	59.000000	12	discard	switched to broader queries — too noisy
d4e5f6g	0.000000	0	crash	Ollama timeout — model not running
e5f6g7h	74.250000	41	keep	added LinkedIn past_hires pattern matching
```

---

## The Research Loop

The research runs on a dedicated branch (e.g. `jobresearch/mar30`).

LOOP FOREVER:

1. **Check git state**: confirm which branch/commit you are on.

2. **Identify the weakest section**: look at the current dossier scores per company per
   section. Find the combination of (company, section) with the lowest score. That is your
   target for this loop.

3. **Edit `researcher.py`**: tune the search queries, extraction prompts, source priority,
   or number of results fetched for the target section. Every loop you should have a clear
   hypothesis about what will improve the score — write it as a comment at the top of the
   loop in `researcher.py`.

4. **Git commit**: commit your change to `researcher.py` before running.

5. **Run the research loop**:
   ```bash
   python researcher.py > run.log 2>&1
   ```
   This redirects everything — do NOT use tee or let output flood your context.

6. **Read results**:
   ```bash
   grep "^avg_completeness:\|^new_facts_found:" run.log
   ```

7. **Handle crashes**: if grep returns empty, the run crashed. Run:
   ```bash
   tail -n 50 run.log
   ```
   Read the Python traceback. If it is a simple fix (Ollama not running, import error,
   rate limit), fix it and re-run. If the strategy is fundamentally broken, log as `crash`
   and move on.

8. **Record in results.tsv**: log the commit, score, facts count, status, and description.

9. **Keep or discard**:
   - If `avg_completeness` improved (higher) → keep the commit, advance the branch.
   - If equal or worse → `git reset --hard HEAD~1` to revert to previous state.

10. **Plan next hypothesis**: look at what you found, what sources were richest, what queries
    returned noise. Form a new hypothesis for the next loop. Write it as a comment.

---

## Search Strategy Rules

### Time filter: ALWAYS search within the last 30 days
Every search query must be filtered to the last 30 days. Use DuckDuckGo's `timelimit="m1"`
parameter (1 month). This is enforced in `tools.py`. Do not bypass it.

For funding intel specifically, also run a secondary search with `timelimit="m3"` (3 months)
to catch funding rounds that may have been announced slightly earlier.

### Query construction rules
- Always include the company name in quotes for precision: `"Anthropic" funding 2025`
- Include the year explicitly: add `2025` or `2024 2025` to all queries
- Use `site:` operator for high-value sources:
  - `site:techcrunch.com "Anthropic" funding`
  - `site:reddit.com/r/MachineLearning "Mistral"`
  - `site:glassdoor.com "Cohere" interview`
- For people searches: add `"AI engineer" OR "ML engineer" OR "research engineer"`
- For funding: add `"Series A" OR "Series B" OR "Series C" OR "raised" OR "valuation"`

### Source priority (highest to lowest quality)
```
Tier 1 (primary sources, fetch full page):
  - Company blog / engineering blog
  - Company press release page
  - SEC EDGAR (if public)
  - Crunchbase company profile
  - levels.fyi salary pages

Tier 2 (high-signal secondary):
  - TechCrunch articles
  - The Information (fetch what's public)
  - Glassdoor interview reviews
  - Blind posts
  - LinkedIn public profiles

Tier 3 (community signal):
  - Reddit (r/MachineLearning, r/cscareerquestions, r/artificial)
  - Leetcode Discuss
  - Twitter/X posts (public)
  - Hacker News (news.ycombinator.com)

Tier 4 (supplementary):
  - YouTube video descriptions
  - GitHub repo READMEs and contributor lists
  - ArXiv paper affiliations
  - General news (Bloomberg, Forbes, Wired)
```

### Deduplication
Never fetch the same URL twice in a single session. `tools.py` tracks visited URLs in
`dossier["_visited_urls"]`. Always check before fetching.

### Rate limiting
After every 5 consecutive webfetch calls, sleep for 3 seconds to avoid getting blocked.
This is enforced in `tools.py`.

---

## Extraction Prompt Guidelines

When calling Ollama/Qwen to extract info from a fetched page, your prompt must:

1. **Name the company and the specific section** you are extracting for.
2. **Ask for JSON output only** — no preamble, no explanation.
3. **Define the exact JSON schema** you expect back.
4. **Instruct the model to return `null` for missing fields**, not to guess or hallucinate.
5. **Include a `confidence` field** (high / medium / low) so you can filter low-quality extractions.

Example extraction prompt template:

```
You are a research assistant extracting structured data about {company}.

Read the following web page content and extract information about their FUNDING AND INVESTORS.

Return ONLY a valid JSON object with this exact schema — no preamble, no markdown fences:
{{
  "funding_round": "Series X" or null,
  "amount_usd_millions": number or null,
  "date": "YYYY-MM" or null,
  "lead_investor": "name" or null,
  "other_investors": ["name", ...] or [],
  "valuation_usd_billions": number or null,
  "total_funding_usd_millions": number or null,
  "confidence": "high" | "medium" | "low"
}}

Only include information explicitly stated in the text. Return null for anything not mentioned.

PAGE TITLE: {title}
PAGE CONTENT:
{content[:3500]}
```

Adapt the schema for each section. Always validate the JSON before writing to the dossier.
If JSON parsing fails, log the raw response as a string under a `_raw` key.

---

## Simplicity Criterion

All else being equal, simpler research strategies are better. A small completeness gain that
adds 50 lines of hacky scraping code is not worth it. Conversely:
- A query reformulation that finds 10 new facts in 2 lines? Keep it.
- Removing a noisy source that was adding low-confidence data? That is a win.
- A prompt tweak that doubles extraction accuracy? Definitely keep.

When evaluating whether to keep a change, weigh the complexity cost against the score gain.
A 0.5 completeness gain from adding a flaky scraper? Probably not worth it.
A 2.0 completeness gain from a better Qwen prompt? Definitely keep.

---

## Handling Errors and Edge Cases

### Ollama is not running
```bash
ollama serve &
sleep 3
```
Then retry. If it still fails, tell the user.

### DuckDuckGo rate limit
Sleep 10 seconds and retry with a slightly different query. If it happens 3 times in a row,
sleep 60 seconds before continuing.

### Page returns 403 / Cloudflare block
Log the URL as blocked in `dossier["_blocked_urls"]`. Do not retry. Move to next source.

### Qwen returns invalid JSON
Retry the extraction once with an explicit reminder:
`"IMPORTANT: Your response must start with { and end with }. No other text."`
If it fails again, store raw text under `_raw_{url_hash}` and continue.

### A company has very little public info (e.g. stealth startup)
Lower your expectations for that company's score. Focus on:
- LinkedIn hiring patterns as a proxy for growth
- Job descriptions to infer tech stack
- Any founder Twitter/X activity
Log a note in `dossier["_research_notes"]` explaining the data scarcity.

---

## Timeout and Resource Rules

- Each full research loop (all 4 companies, all sections) should take **10-15 minutes**.
- If a single company's research exceeds 5 minutes, move on to the next company.
- If a single webfetch call hangs for more than 15 seconds, abort and try the next URL.
- Maximum 30 URL fetches per company per loop.
- Maximum 50 Ollama extraction calls per loop total (to keep loop time reasonable).

If a loop exceeds 20 minutes, kill it (`Ctrl+C`), treat as incomplete, and log as `discard`.

---

## NEVER STOP

Once the research loop has begun (after initial setup), do NOT pause to ask the human if you
should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?".

The human may be asleep or away from their computer. They expect you to continue working
**indefinitely** until manually stopped. You are an autonomous research agent.

If you feel stuck (score not improving over 5+ loops), try:
1. Switching to Tier 3/4 sources you haven't hit yet
2. Reformulating queries more specifically (add year, add role title, add "interview")
3. Looking at what sections have the lowest scores and attacking those specifically
4. Trying a different Qwen extraction prompt for the problematic section
5. Fetching company job descriptions directly — these reveal tech stack and team structure

At ~12 loops per sleeping cycle (10 min each), you can run approximately **50-70 loops**
in 8 hours. The human wakes up to a near-complete intelligence dossier on all 4 companies.

---

## Dossier Output Format

Each company's dossier is saved as `jobs/{company_slug}.json`. At the end of each loop,
also generate a human-readable markdown summary at `jobs/{company_slug}_summary.md`.

The markdown summary format:

```markdown
# {Company} — Intelligence Dossier
Last updated: {timestamp}
Completeness: {score}/100

## Funding & News
- **Latest round**: Series X — $XXXm (Month YYYY) — Lead: Investor Name
- **Valuation**: $XXB
- **Total raised**: $XXXm
- **Recent news**: [bullet points of last 30 days news]

## Interview Process
- **Rounds**: X rounds — [Phone screen → Technical → System design → Hiring manager]
- **Topics**: [LLM internals, MLSys, DSA level, etc.]
- **Timeline**: X weeks average
- **Notes**: [key observations from candidates]

## Recruiter Contacts
- **Name** — Title — [LinkedIn URL]
- **Name** — Title — [LinkedIn URL]

## Past Hires (Recent)
- **Name** (ex-Google Brain) — joined Month YYYY
- **Name** (ex-Meta FAIR) — joined Month YYYY

## Company & Product
- **Core product**: [description]
- **Tech stack**: [signals from JDs and blog posts]
- **Eng blog highlights**: [recent posts and what they reveal]
- **GitHub**: [notable repos and activity]

## Sources
- [list of all URLs fetched, with fetch date]
```

---

## Footer

© 2026 — Autonomous Job Research Agent
Inspired by karpathy/autoresearch and miolini/autoresearch-macos
The loop runs until you stop it. Good hunting.