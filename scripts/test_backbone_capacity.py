"""Probe model availability, long-response headroom, and API concurrency.

The probe is intentionally separate from formal experiment results. It never
prints or stores credentials. Models are tested sequentially; concurrency is
applied within one model so provider limits remain attributable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_store import atomic_json, text_hash, utc_now
from scripts.test_api import _base_url
from static.src.config import CONFIG
from static.src.utils.llm_client import get_response_chatgpt


COMPLEX_PROMPT = """You are validating a model for a long-running algorithm-engineering experiment.
Produce a self-contained technical proposal for an online fulfillment policy with a presolve stage and
a per-order dispatch stage. Include: mathematical notation and assumptions; artifact schema; at least
three candidate presolve methods; dispatch pseudocode; failure handling; computational complexity;
an ablation plan; and two complete Python code examples that use only numpy/scipy-compatible ideas.
Explain subtle inventory, time-indexing, fallback-cost, and reproducibility pitfalls. Be concrete and
detailed. Target at least 2500 English words. Do not call tools and do not refer to this request.
"""


def _route(model: str):
    return CONFIG.deepseek if model.lower().startswith("deepseek") else CONFIG.api


def _sanitized_endpoint(base_url: str) -> str:
    parsed = urlsplit(base_url)
    return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))


def _usage(details) -> dict:
    usage = details.usage if isinstance(details.usage, dict) else {}
    allowed = ("prompt_tokens", "completion_tokens", "total_tokens",
               "input_tokens", "output_tokens")
    return {key: usage[key] for key in allowed if key in usage}


def _call(model: str, prompt: str, *, max_tokens: int, timeout: float,
          max_retries: int, sequence: int | None = None,
          barrier: threading.Barrier | None = None) -> dict:
    route = _route(model)
    if barrier is not None:
        barrier.wait()
    started = time.perf_counter()
    try:
        extra = {}
        if model.lower().startswith(("gpt-5.5", "gpt-6")):
            extra["reasoning_effort"] = "low"
        details = get_response_chatgpt(
            prompt,
            url=route.url,
            api_key=route.api_key,
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            return_details=True,
            **extra,
        )
        content = details.content.strip()
        return {
            "sequence": sequence,
            "ok": bool(content),
            "elapsed_seconds": time.perf_counter() - started,
            "content_chars": len(content),
            "reasoning_chars": len(details.reasoning_content),
            "finish_reason": details.finish_reason,
            "usage": _usage(details),
            "response_id": details.raw.get("id") if isinstance(details.raw, dict) else None,
            "error": None if content else "empty final content",
            "content": content,
        }
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        return {
            "sequence": sequence,
            "ok": False,
            "elapsed_seconds": time.perf_counter() - started,
            "content_chars": 0,
            "reasoning_chars": 0,
            "finish_reason": None,
            "usage": {},
            "response_id": None,
            "error": f"{type(exc).__name__}" + (f" (HTTP {status})" if status else ""),
            "content": "",
        }


def _model_listing(model: str, base_url: str, key: str, timeout: float) -> dict:
    url = base_url.rstrip("/") + "/models"
    started = time.perf_counter()
    try:
        response = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
        elapsed = time.perf_counter() - started
        if response.status_code >= 400:
            return {"available": None, "status_code": response.status_code,
                    "elapsed_seconds": elapsed, "listed_count": None,
                    "note": "models endpoint unavailable; chat probe is authoritative"}
        body = response.json()
        identifiers = [str(item.get("id")) for item in body.get("data", [])
                       if isinstance(item, dict) and item.get("id")]
        return {"available": model in identifiers, "status_code": response.status_code,
                "elapsed_seconds": elapsed, "listed_count": len(identifiers),
                "note": None}
    except Exception as exc:
        return {"available": None, "status_code": None,
                "elapsed_seconds": time.perf_counter() - started,
                "listed_count": None, "note": f"{type(exc).__name__}; chat probe is authoritative"}


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _concurrency_stage(model: str, concurrency: int, *, max_tokens: int,
                       timeout: float) -> dict:
    barrier = threading.Barrier(concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(
            _call,
            model,
            f"Connectivity probe {index}. Reply with exactly READY-{index}.",
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=1,
            sequence=index,
            barrier=barrier,
        ) for index in range(concurrency)]
        rows = [future.result() for future in concurrent.futures.as_completed(futures)]
    rows.sort(key=lambda item: item["sequence"])
    latencies = [row["elapsed_seconds"] for row in rows if row["ok"]]
    errors: dict[str, int] = {}
    for row in rows:
        if row["error"]:
            errors[row["error"]] = errors.get(row["error"], 0) + 1
        row.pop("content", None)
    return {
        "concurrency": concurrency,
        "requests": concurrency,
        "successes": sum(row["ok"] for row in rows),
        "success_rate": sum(row["ok"] for row in rows) / concurrency,
        "latency_seconds": {
            "median": statistics.median(latencies) if latencies else None,
            "p95": _percentile(latencies, 0.95),
            "max": max(latencies) if latencies else None,
        },
        "errors": errors,
        "results": rows,
    }


def probe_model(model: str, out: Path, args) -> dict:
    route = _route(model)
    if not route.url or not route.api_key:
        raise ValueError(f"{model}: matching API URL/key is not configured")
    base_url = _base_url(route.url)
    print(f"[{model}] endpoint={_sanitized_endpoint(base_url)}", flush=True)

    listing = _model_listing(model, base_url, route.api_key, min(args.short_timeout, 90.0))
    print(f"[{model}] model listing: {listing}", flush=True)
    support = _call(model, "Reply with exactly MODEL_SUPPORTED", max_tokens=1024,
                    timeout=args.short_timeout, max_retries=2)
    support.pop("content", None)
    print(f"[{model}] chat support: ok={support['ok']} elapsed={support['elapsed_seconds']:.2f}s", flush=True)
    if not support["ok"]:
        return {"model": model, "endpoint": _sanitized_endpoint(base_url),
                "model_listing": listing, "support_probe": support,
                "complex_probe": None, "concurrency": [], "ok": False}

    complex_result = _call(model, COMPLEX_PROMPT, max_tokens=args.complex_max_tokens,
                           timeout=args.complex_timeout, max_retries=3)
    content = complex_result.pop("content")
    response_path = out / f"{model.replace('/', '_')}.complex.txt"
    response_path.write_text(content, encoding="utf-8")
    complex_result["response_path"] = str(response_path)
    complex_result["response_sha256"] = text_hash(content)
    complex_result["min_chars_required"] = args.complex_min_chars
    complex_result["length_passed"] = len(content) >= args.complex_min_chars
    print(
        f"[{model}] complex: ok={complex_result['ok']} chars={len(content)} "
        f"finish={complex_result['finish_reason']} elapsed={complex_result['elapsed_seconds']:.2f}s",
        flush=True,
    )

    stages = []
    for concurrency in args.concurrency:
        stage = _concurrency_stage(model, concurrency,
                                   max_tokens=args.concurrency_max_tokens,
                                   timeout=args.short_timeout)
        stages.append(stage)
        print(
            f"[{model}] concurrency={concurrency}: {stage['successes']}/{concurrency} "
            f"p95={stage['latency_seconds']['p95']} errors={stage['errors']}",
            flush=True,
        )
    return {
        "model": model,
        "endpoint": _sanitized_endpoint(base_url),
        "model_listing": listing,
        "support_probe": support,
        "complex_probe": complex_result,
        "concurrency": stages,
        "ok": support["ok"] and complex_result["ok"] and complex_result["length_passed"]
              and all(stage["success_rate"] == 1.0 for stage in stages),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["gpt-5.5", "claude-sonnet-5-5"])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--complex-max-tokens", type=int, default=40000)
    parser.add_argument("--complex-timeout", type=float, default=1200.0)
    parser.add_argument("--complex-min-chars", type=int, default=6000)
    parser.add_argument("--concurrency-max-tokens", type=int, default=1024)
    parser.add_argument("--short-timeout", type=float, default=300.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (not args.models or not args.concurrency or any(v < 1 for v in args.concurrency)
            or args.complex_max_tokens < 1 or args.concurrency_max_tokens < 1
            or args.complex_timeout <= 0 or args.short_timeout <= 0
            or args.complex_min_chars < 1):
        raise SystemExit("models, concurrency, token, timeout and length values must be positive")
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "started_at": utc_now(),
        "settings": {
            "models": args.models,
            "concurrency": args.concurrency,
            "complex_max_tokens": args.complex_max_tokens,
            "complex_timeout": args.complex_timeout,
            "complex_min_chars": args.complex_min_chars,
            "concurrency_max_tokens": args.concurrency_max_tokens,
            "short_timeout": args.short_timeout,
            "complex_prompt_sha256": text_hash(COMPLEX_PROMPT),
        },
        "models": [],
    }
    atomic_json(out / "config.json", report["settings"], exclusive=True)
    for model in args.models:
        try:
            result = probe_model(model, out, args)
        except Exception as exc:
            result = {"model": model, "ok": False,
                      "configuration_error": f"{type(exc).__name__}: {exc}"}
            print(f"[{model}] blocked: {result['configuration_error']}", file=sys.stderr, flush=True)
        report["models"].append(result)
        atomic_json(out / "report.partial.json", report)
    report["finished_at"] = utc_now()
    report["ok"] = all(model.get("ok") for model in report["models"])
    atomic_json(out / "report.json", report, exclusive=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
