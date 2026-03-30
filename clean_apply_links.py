#!/usr/bin/env python3
"""
Clean jobs/discovered_companies.json into apply-ready URLs.

1. Rule-based filter (fast, deterministic)
2. qwen2.5-coder:7b filter (keeps only URLs that look like real job/apply pages for that company)

Outputs:
  jobs/application_links_rule_based.json
  jobs/application_links_qwen.json
  jobs/application_links_compare.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from tools import safe_json_parse

JOBS_DIR = Path("jobs")
SOURCE = JOBS_DIR / "discovered_companies.json"
OUT_RULE = JOBS_DIR / "application_links_rule_based.json"
OUT_QWEN = JOBS_DIR / "application_links_qwen.json"
OUT_CMP = JOBS_DIR / "application_links_compare.json"

OLLAMA_URL = "http://localhost:11434/api/generate"
QWEN_MODEL = "qwen2.5-coder:7b"


def _block_url(url: str) -> bool:
    """True = not an apply link (articles, listings, social posts)."""
    u = url.lower()
    patterns = (
        r"linkedin\.com/posts/",
        r"linkedin\.com/pulse/",
        r"linkedin\.com/feed/",
        r"linkedin\.com/company/[^/]+/?$",  # company page, not /jobs/
        r"news\.ycombinator\.com/jobs\?next=",  # pagination only
        r"news\.ycombinator\.com/item\?",
        r"builtin\.com/articles",
        r"substack\.com",
        r"medium\.com",
        r"dev\.to/",
        r"blog\.",
        r"/blog/",
        r"theaibreak\.substack",
        r"techguide\.org/careers/artificial-intelligence-engineer",  # generic guide
        r"dailyremote\.com/remote-[^/]+-jobs\?page=",  # listing pagination
        r"indeed\.com/q-",
        r"indeed\.com/jobs\?",
        r"glassdoor\.com/(Interview|Salary|Reviews)",
        r"web3\.career/machine-learning\+remote-jobs",  # search page
        r"builtin\.com/articles",
        r"blockchain\.news/",
        r"theguardian\.com",
        r"wikipedia\.org",
        r"youtube\.com",
        r"github\.com(?!.*jobs)",
        r"reddit\.com",
        r"twitter\.com",
        r"x\.com/",
    )
    for p in patterns:
        if re.search(p, u):
            return True
    # Generic job-board homepages (no job id)
    if re.match(r"https?://(www\.)?wellfound\.com/role/r/", u):
        return True
    if re.match(r"https?://(www\.)?wellfound\.com/location/", u):
        return True
    if "freshershunt.in" in u and "ibm-careers" in u:  # wrong company noise
        return True
    return False


def _allow_url(url: str) -> bool:
    """True = strong signal this is a job posting or apply flow."""
    u = url.lower()
    good = (
        "linkedin.com/jobs/view",
        "wellfound.com/jobs/",
        "greenhouse.io",
        "boards.greenhouse.io",
        "jobs.lever.co",
        "lever.co",
        "ashbyhq.com",
        "myworkdayjobs.com",
        "jobs.apple.com",
        "careers.",
        "/careers/",
        "simplify.jobs/p/",
        "indeed.com/viewjob",
        "startup.jobs/",
        "jobgether.com/offer",
        "welcometothejungle.com/jobs",
        "jobs.cybertecz.in",  # specific posting paths often
        "himalayas.app/companies/",
        "jaabz.com/jobs/",
        "apply.workable.com",
        "smartrecruiters.com",
        "taleo.net",
        "oraclecloud.com",
        "remoterocketship.com/us/company/",
        "remoterocketship.com/company/",
        "meetfrank.com/jobs/",
        "swooped.co/job-postings/",
        "aijobs.com/jobs/",
        "visasponsor.jobs/api/jobs/",
        "newgrad.in/apply-now",
        "openquant.co/job/",
        "careers.antler.co/",
        "jobs.entrepreneurs.utoronto.ca/",
    )
    return any(g in u for g in good)


def rule_based_urls(company: str, urls: list[str]) -> tuple[list[str], list[dict]]:
    """Return (kept_urls, excluded_with_reason)."""
    kept: list[str] = []
    excluded: list[dict] = []
    seen: set[str] = set()
    for url in urls:
        url = url.strip()
        if not url or url in seen:
            continue
        seen.add(url)
        if _block_url(url):
            excluded.append({"url": url, "reason": "blocked_pattern"})
            continue
        if _allow_url(url) or re.search(r"wellfound\.com/jobs/\d+", url.lower()):
            kept.append(url)
            continue
        # Weak: has /jobs/ in path but not blocked
        path = urlparse(url).path or ""
        if "/jobs/" in path or "/job/" in path:
            kept.append(url)
            continue
        excluded.append({"url": url, "reason": "not_recognized_apply_pattern"})
    return kept, excluded


def qwen_filter_urls(company: str, urls: list[str], timeout: float = 180.0) -> tuple[list[str], str]:
    """
    Ask qwen2.5-coder:7b which URLs are direct job postings or apply pages for THIS company.
    Returns (urls_kept, raw_response_or_error).
    """
    # Cap context
    urls = urls[:45]
    lines = "\n".join(f"{i+1}. {u}" for i, u in enumerate(urls))
    prompt = f"""You filter job search URLs for ONE company.

Company name: "{company}"

Below are URLs collected from web search. Many are wrong (generic job boards, articles, other companies).

Task: Return ONLY URLs where a candidate could realistically APPLY or view a specific job posting for "{company}" (or a role clearly at that company). Exclude:
- Generic job board homepages or category pages
- News articles, blog posts, LinkedIn social posts (not /jobs/view/)
- URLs clearly about a different employer
- Search result pages (Indeed search, etc.)

Return ONLY valid JSON (no markdown):
{{"urls": ["https://...", ...], "notes": "one short sentence"}}

URL list:
{lines}
"""
    try:
        r = httpx.post(
            OLLAMA_URL,
            json={
                "model": QWEN_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 2048},
            },
            timeout=timeout,
        )
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
    except Exception as e:
        return [], json.dumps({"error": str(e)})

    parsed = safe_json_parse(raw)
    if not parsed or "urls" not in parsed:
        return [], raw
    url_set = set(urls)
    # Normalize for matching
    norm = {u.rstrip("/"): u for u in urls}

    out: list[str] = []
    for u in parsed.get("urls", []):
        if not isinstance(u, str) or not u.startswith("http"):
            continue
        u = u.strip()
        if u in url_set:
            out.append(u)
            continue
        u2 = u.rstrip("/")
        if u2 in norm:
            out.append(norm[u2])
            continue
        # Try find original if model truncated query string
        for orig in urls:
            if orig.startswith(u) or u.startswith(orig.split("?")[0]):
                out.append(orig)
                break

    seen: set[str] = set()
    deduped: list[str] = []
    for u in out:
        if u not in seen:
            seen.add(u)
            deduped.append(u)
    return deduped, raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean discovered URLs to apply-ready links")
    ap.add_argument(
        "--max-companies",
        type=int,
        default=0,
        help="Process only first N companies (0 = all). Useful for testing.",
    )
    ap.add_argument(
        "--skip-qwen",
        action="store_true",
        help="Only run rule-based cleaning (instant). Skips Ollama.",
    )
    args = ap.parse_args()

    if not SOURCE.exists():
        print(f"Missing {SOURCE}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    companies = data.get("companies", {})
    if args.max_companies > 0:
        items = list(sorted(companies.items()))[: args.max_companies]
        companies = dict(items)
        print(f"[info] Limited to {len(companies)} companies (--max-companies)")

    rule_doc: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(SOURCE),
        "method": "rule_based_heuristics",
        "companies": {},
    }
    qwen_doc: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(SOURCE),
        "method": QWEN_MODEL,
        "companies": {},
    }
    compare: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "per_company": [],
        "totals": {},
    }

    total_rule = 0
    total_qwen = 0
    both_same = 0

    sorted_items = sorted(companies.items())

    # Phase 1: rule-based only — write early so you keep results if Qwen stops mid-run
    for name, meta in sorted_items:
        urls = list(meta.get("source_urls") or [])
        rb, excluded = rule_based_urls(name, urls)
        rule_doc["companies"][name] = {
            "role": meta.get("role"),
            "location": meta.get("location"),
            "apply_links": rb,
            "excluded_count": len(excluded),
            "sample_excluded": excluded[:8],
        }
        total_rule += len(rb)

    JOBS_DIR.mkdir(exist_ok=True)
    rule_doc["totals"] = {"apply_links": total_rule, "companies": len(companies)}
    OUT_RULE.write_text(json.dumps(rule_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_RULE} ({total_rule} links)")

    if args.skip_qwen:
        qwen_doc["skipped"] = True
        qwen_doc["companies"] = {}
        for name, meta in sorted_items:
            rb = rule_doc["companies"][name]["apply_links"]
            compare["per_company"].append(
                {
                    "company": name,
                    "rule_based_count": len(rb),
                    "qwen_count": 0,
                    "only_in_rule_based": rb[:15],
                    "only_in_qwen": [],
                    "same_set": False,
                }
            )
        compare["totals"] = {
            "company_count": len(companies),
            "rule_based_total_links": total_rule,
            "qwen_total_links": 0,
            "companies_identical_sets": 0,
            "note": "Qwen pass skipped (--skip-qwen)",
        }
        OUT_QWEN.write_text(json.dumps(qwen_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        OUT_CMP.write_text(json.dumps(compare, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {OUT_QWEN} (empty — skipped)")
        print(f"Wrote {OUT_CMP}")
        return

    # Phase 2: Qwen (same model as discovery) — subset of original URLs
    for idx, (name, meta) in enumerate(sorted_items, 1):
        urls = list(meta.get("source_urls") or [])
        rb = rule_doc["companies"][name]["apply_links"]

        print(f"  [{idx}/{len(companies)}] Qwen filtering: {name} ({len(urls)} URLs)...", flush=True)
        try:
            qw, raw = qwen_filter_urls(name, urls)
            err = None
        except Exception as e:
            qw, raw, err = [], "", str(e)
        qwen_doc["companies"][name] = {
            "role": meta.get("role"),
            "location": meta.get("location"),
            "apply_links": qw,
            "error": err,
            "_raw_response_tail": (raw[-400:] if len(raw) > 400 else raw) if raw else "",
        }
        total_qwen += len(qw)

        set_r, set_q = set(rb), set(qw)
        only_r = sorted(set_r - set_q)
        only_q = sorted(set_q - set_r)
        if set_r == set_q:
            both_same += 1
        compare["per_company"].append(
            {
                "company": name,
                "rule_based_count": len(rb),
                "qwen_count": len(qw),
                "only_in_rule_based": only_r[:15],
                "only_in_qwen": only_q[:15],
                "same_set": set_r == set_q,
            }
        )

    compare["totals"] = {
        "company_count": len(companies),
        "rule_based_total_links": total_rule,
        "qwen_total_links": total_qwen,
        "companies_identical_sets": both_same,
    }

    OUT_QWEN.write_text(json.dumps(qwen_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_CMP.write_text(json.dumps(compare, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {OUT_QWEN} ({total_qwen} links)")
    print(f"Wrote {OUT_CMP}")
    print(
        f"\nSummary: rule_based total={total_rule}, qwen total={total_qwen}, "
        f"identical sets for {both_same}/{len(companies)} companies"
    )


if __name__ == "__main__":
    main()
