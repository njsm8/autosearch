#!/usr/bin/env python3
"""
Measure latency and JSON extraction quality for each Ollama model you use,
then write jobs/ollama_model_benchmark.json. The research agent reads that file
to set per-model HTTP timeouts (via tools.get_ollama_timeout).

Run:
  uv run python benchmark_ollama.py
  uv run python benchmark_ollama.py --models qwen2.5:7b qwen3:14b
  uv run python benchmark_ollama.py --runs 5  # more trials per prompt (slower)

Requires: Ollama running locally (ollama serve).

Why quality was 0.0 before:
  - num_predict=512 often cut off the model mid-JSON on the long prompt → invalid JSON → parse failure.
  - The parser was stricter than researcher.py (which uses tools.safe_json_parse).
  - Models may add markdown fences or prose; safe_json_parse handles those better.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from tools import safe_json_parse

OLLAMA_URL = "http://localhost:11434/api/generate"
JOBS_DIR = Path("jobs")
OUT_FILE = JOBS_DIR / "ollama_model_benchmark.json"

# Short prompt — similar to discovery (company extraction from snippets)
PROMPT_SHORT = """Return ONLY valid JSON, no markdown:
{"companies": [{"name": "Acme Corp", "role": "AI engineer"}]}"""

# Long prompt — similar to extraction (full page text)
FAKE_PAGE = """
Acme Corp is hiring AI engineers in San Francisco. They raised $50M Series B in 2025.
Lead investor: Example Ventures. Tech stack: Python, PyTorch, Kubernetes.
"""
PROMPT_LONG = f"""Extract structured data. Return ONLY JSON starting with {{ and ending with }}.
{{
  "company": "string",
  "funding_usd_millions": number or null,
  "tech_stack": ["string"],
  "confidence": "high" or "medium" or "low"
}}

PAGE:
{FAKE_PAGE * 4}
"""


def _ollama_generate(
    model: str,
    prompt: str,
    timeout: float,
    num_predict: int = 512,
) -> tuple[str, float, bool]:
    """Returns (raw_response, latency_sec, http_ok)."""
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": num_predict},
                },
            )
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        return raw, time.perf_counter() - t0, True
    except Exception as e:
        return json.dumps({"error": str(e)}), time.perf_counter() - t0, False


def _quality_long(parsed: dict | None) -> float:
    """0..1 score for extraction-like JSON."""
    if not parsed or "error" in parsed:
        return 0.0
    score = 0.0
    if "company" in parsed or "companies" in parsed:
        score += 0.3
    if "confidence" in parsed:
        score += 0.3
    if "tech_stack" in parsed or "funding" in str(parsed).lower():
        score += 0.2
    if score >= 0.5:
        score += 0.2
    return min(score, 1.0)


def _quality_short(parsed: dict | None) -> float:
    if not parsed or "error" in parsed:
        return 0.0
    if "companies" in parsed and isinstance(parsed["companies"], list):
        return 1.0
    return 0.3


def _list_models_from_cli() -> list[str]:
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, timeout=15)
    except Exception:
        return []
    names: list[str] = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if parts:
            names.append(parts[0].strip())
    return names


def benchmark_model(model: str, runs: int, warmup: bool) -> dict:
    """Return stats dict for one model."""
    long_timeout = 900.0  # generous ceiling for measurement

    # Short: 512 tokens is enough for a tiny JSON object.
    # Long: need headroom — 512 often truncates mid-JSON → parse fails → quality 0.
    num_predict_short = 512
    num_predict_long = 1536

    if warmup:
        _ollama_generate(model, PROMPT_SHORT[:200], 120.0, num_predict=256)

    lat_short: list[float] = []
    lat_long: list[float] = []
    ok_short = 0
    ok_long = 0
    q_short: list[float] = []
    q_long: list[float] = []

    for _ in range(runs):
        raw, sec, ok = _ollama_generate(
            model, PROMPT_SHORT, long_timeout, num_predict=num_predict_short
        )
        lat_short.append(sec)
        if ok:
            ok_short += 1
        p = safe_json_parse(raw)
        q_short.append(_quality_short(p))

    for _ in range(runs):
        raw, sec, ok = _ollama_generate(
            model, PROMPT_LONG, long_timeout, num_predict=num_predict_long
        )
        lat_long.append(sec)
        if ok:
            ok_long += 1
        p = safe_json_parse(raw)
        q_long.append(_quality_long(p))

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        i = min(len(s) - 1, max(0, int(round(0.95 * (len(s) - 1)))))
        return s[i]

    ms_short = [x * 1000 for x in lat_short]
    ms_long = [x * 1000 for x in lat_long]
    worst_ms = max(_p95(ms_short), _p95(ms_long), statistics.median(ms_long) if ms_long else 0)

    # Timeout = headroom over worst observed p95; cap for sanity
    recommended = int(min(900, max(45, worst_ms / 1000.0 * 2.5 + 20)))

    return {
        "median_latency_short_ms": round(statistics.median(ms_short) if ms_short else 0, 1),
        "median_latency_long_ms": round(statistics.median(ms_long) if ms_long else 0, 1),
        "p95_latency_ms": round(worst_ms, 1),
        "http_success_rate": round((ok_short + ok_long) / (2 * runs), 3),
        "quality_short_avg": round(statistics.mean(q_short) if q_short else 0, 3),
        "quality_long_avg": round(statistics.mean(q_long) if q_long else 0, 3),
        "quality_combined": round(
            0.35 * (statistics.mean(q_short) if q_short else 0)
            + 0.65 * (statistics.mean(q_long) if q_long else 0),
            3,
        ),
        "recommended_timeout_sec": recommended,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Ollama models for autoresearch timeouts")
    ap.add_argument("--models", nargs="*", help="Model tags (default: from config + ollama list)")
    ap.add_argument("--runs", type=int, default=3, help="Trials per prompt type (default 3)")
    ap.add_argument("--no-warmup", action="store_true", help="Skip first warmup call")
    args = ap.parse_args()

    if args.models:
        models = list(dict.fromkeys(args.models))
    else:
        try:
            from config import DISCOVERY_MODEL, EXTRACTION_MODEL, FALLBACK_MODEL

            models = list(dict.fromkeys([DISCOVERY_MODEL, EXTRACTION_MODEL, FALLBACK_MODEL]))
        except Exception:
            models = []
        cli = _list_models_from_cli()
        for m in cli:
            if m not in models:
                models.append(m)

    if not models:
        print("No models to benchmark. Run: ollama list", file=sys.stderr)
        sys.exit(1)

    print(f"Benchmarking {len(models)} model(s), {args.runs} runs per prompt (short + long)\n")

    warmup = not args.no_warmup
    out: dict = {"models": {}, "generated_at": None}

    from datetime import datetime

    out["generated_at"] = datetime.utcnow().isoformat() + "Z"

    for model in models:
        print(f"=== {model} ===")
        try:
            meta = benchmark_model(model, args.runs, warmup)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"  FAILED: {e}\n")
            out["models"][model] = {"error": str(e)}
            continue
        out["models"][model] = meta
        print(
            f"  short median: {meta['median_latency_short_ms']} ms"
            f" | long median: {meta['median_latency_long_ms']} ms"
            f" | p95 (worst): {meta['p95_latency_ms']} ms"
        )
        print(
            f"  quality (short/long/combined): {meta['quality_short_avg']}"
            f" / {meta['quality_long_avg']} / {meta['quality_combined']}"
        )
        print(f"  recommended_timeout_sec: {meta['recommended_timeout_sec']}\n")

    JOBS_DIR.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_FILE}")
    print("The research agent will use these timeouts on the next loop (cache refreshed each loop).")


if __name__ == "__main__":
    main()
