"""Sequential per-model concurrency sweep using ordinary questions."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, utc_now
from scripts.test_backbone_capacity import _call, _percentile

QUESTIONS = [
    "Explain how to organize a productive weekly team meeting. Give practical steps.",
    "Explain the difference between a Python list and a dictionary, with examples.",
    "How should a small online shop handle a sudden increase in orders?",
    "Explain mean and median with a small numerical example and when to use each.",
    "Suggest a simple method to prioritize several tasks with competing deadlines.",
]


def stage(model, concurrency, timeout, max_tokens):
    barrier = threading.Barrier(concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(
            _call, model,
            f"Request {i}. {QUESTIONS[i % len(QUESTIONS)]} Answer in 120–180 English words.",
            max_tokens=max_tokens, timeout=timeout, max_retries=1,
            sequence=i, barrier=barrier,
        ) for i in range(concurrency)]
        rows = [f.result() for f in concurrent.futures.as_completed(futures)]
    rows.sort(key=lambda r: r['sequence'])
    errors = {}
    for row in rows:
        row['word_count'] = len(row['content'].split())
        if row['ok'] and (row['finish_reason'] == 'length' or row['word_count'] < 50):
            row['ok'] = False
            row['error'] = 'truncated or abnormally short answer'
        if row['error']:
            errors[row['error']] = errors.get(row['error'], 0) + 1
    latencies = [r['elapsed_seconds'] for r in rows]
    return dict(concurrency=concurrency, requests=len(rows),
                successes=sum(r['ok'] for r in rows),
                latency_seconds=dict(median=statistics.median(latencies),
                                     p95=_percentile(latencies, .95), max=max(latencies)),
                errors=errors, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['gpt-5.5', 'gemini-3.1-pro-preview', 'grok-4'])
    parser.add_argument('--levels', nargs='+', type=int, default=[5, 10, 20, 30, 40, 60])
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--max-tokens', type=int, default=4096)
    args = parser.parse_args()
    if not args.levels or min(args.levels) < 1 or args.timeout <= 0 or args.max_tokens <= 0:
        parser.error('levels, timeout and max-tokens must be positive')
    levels = sorted(set(args.levels))
    out = ROOT / 'runs/pilot' / ('api-concurrency-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(started_at=utc_now(), settings=vars(args), questions=QUESTIONS,
                  policy='One synchronized batch per level; stop on any failed answer; confirm highest passed level with another batch; no retries.',
                  models=[])
    print(f'OUTPUT: {out}', flush=True)
    for model in args.models:
        entry = dict(model=model, stages=[], highest_passed=0, confirmed_concurrency=0)
        report['models'].append(entry)
        for n in levels:
            print(f'START {model} concurrency={n}', flush=True)
            result = stage(model, n, args.timeout, args.max_tokens)
            entry['stages'].append(result)
            atomic_json(out / 'report.json', report)
            print(json.dumps(dict(model=model, **{k:v for k,v in result.items() if k != 'results'})), flush=True)
            if result['successes'] != n:
                break
            entry['highest_passed'] = n
        # If the first level fails, also check whether serial requests work.
        candidates = [entry['highest_passed']] if entry['highest_passed'] else [1]
        # Fall back through tested lower levels if a confirmation fails.
        candidates += [n for n in reversed(levels) if n < entry['highest_passed']]
        entry['confirmations'] = []
        for n in candidates:
            print(f'CONFIRM {model} concurrency={n}', flush=True)
            result = stage(model, n, args.timeout, args.max_tokens)
            entry['confirmations'].append(result)
            print(json.dumps(dict(model=model, confirmation=True, **{k:v for k,v in result.items() if k != 'results'})), flush=True)
            atomic_json(out / 'report.json', report)
            if result['successes'] == n:
                entry['confirmed_concurrency'] = n
                break
        atomic_json(out / 'report.json', report)
    report['finished_at'] = utc_now()
    atomic_json(out / 'report.json', report)
    print(f'REPORT: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
