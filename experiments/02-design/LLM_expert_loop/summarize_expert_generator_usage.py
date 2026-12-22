"""Count generator calls and reported tokens in the reciprocal expert runs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_test_populations import write_csv


HERE = Path(__file__).resolve().parent
ASTRA = HERE / "reverse_astra_deepseek-001"
DEFAULT_OUTPUT = ASTRA / "analysis/cross-model-study"
TRIALS = [
    ("astra_deepseek_001", ASTRA / "runs/astra-deepseek-001", "gpt-6-astra", 5),
    ("deepseek_astra_g005", HERE / "runs/human-astra-high-001-g005", "deepseek-v4-pro", 5),
    ("deepseek_astra_g011", HERE / "runs/human-astra-high-001-g011", "deepseek-v4-pro", 11),
    ("deepseek_astra_g015", HERE / "runs/human-astra-high-001-g015", "deepseek-v4-pro", 15),
]


def read(path):
    return json.loads(path.read_text())


def parse_usage(raw):
    incoming = raw.get("input_tokens", raw.get("prompt_tokens"))
    outgoing = raw.get("output_tokens", raw.get("completion_tokens"))
    direct = raw.get("total_tokens")
    if incoming is None or outgoing is None:
        return None
    if direct is not None and incoming + outgoing != direct:
        raise ValueError(f"provider reported inconsistent token totals: {incoming}, {outgoing}, {direct}")
    details = raw.get("output_tokens_details") or raw.get("completion_tokens_details") or {}
    return incoming, outgoing, incoming + outgoing, details.get("reasoning_tokens")


def load_calls(run, model):
    rows = []
    ids = set()
    for path in sorted((run / "llm_raw").glob("*/meta.json")):
        data = read(path)
        call_id = data["call_id"]
        if call_id in ids or data["model"] != model:
            raise ValueError(f"unexpected generator/id in {path}")
        ids.add(call_id)
        raw_response = path.parent / "raw_response.json"
        from_meta = parse_usage(data.get("usage") or {})
        from_raw = parse_usage(read(raw_response).get("usage") or {}) if raw_response.is_file() else None
        if from_meta and from_raw and from_meta != from_raw:
            raise ValueError(f"response and ledger usage differ for {path}")
        transport = path.parent / "transport.jsonl"
        events = Counter(json.loads(line)["type"] for line in transport.read_text().splitlines()) if transport.is_file() else Counter()
        rows.append(dict(call_id=call_id, generation=data["iteration"], status=data.get("status", "completed"),
                         usage=from_meta or from_raw, raw=raw_response.is_file(), traced=transport.is_file(),
                         http=events["http_started"], directed=bool(data.get("expert_directed"))))
    return rows


def summarize(rows):
    used = [row["usage"] for row in rows if row["usage"] is not None]
    return dict(logical_calls=len(rows), calls_with_usage=len(used),
                failed_calls=sum(row["status"] == "failed" for row in rows),
                calls_without_usage=len(rows)-len(used), raw_response_files=sum(row["raw"] for row in rows),
                calls_with_transport=sum(row["traced"] for row in rows),
                logged_http_attempts=sum(row["http"] for row in rows),
                expert_directed_calls=sum(row["directed"] for row in rows),
                input_tokens=sum(u[0] for u in used), output_tokens=sum(u[1] for u in used),
                total_tokens=sum(u[2] for u in used),
                calls_with_reasoning_tokens=sum(u[3] is not None for u in used),
                reasoning_tokens_within_output=sum(u[3] or 0 for u in used))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--calls", type=Path, help="use the reviewed per-call ledger instead of local API logs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary, generations = [], []
    archived = {}
    if args.calls:
        for line in args.calls.read_text().splitlines():
            call = json.loads(line)
            archived.setdefault(call.pop("trial"), []).append(call)
    for label, run, model, start in TRIALS:
        if args.calls:
            calls = archived[label]
            last = max(c["generation"] for c in calls)
            if len({call["call_id"] for call in calls}) != len(calls):
                raise ValueError(f"duplicate call in {label}")
        else:
            calls = load_calls(run, model)
            final = read(run / "summary.json")
            last = final["iteration"]
            if len(calls) != final["api_calls"] or max(c["generation"] for c in calls) != last:
                raise ValueError(f"generator ledger does not match completed run {label}")
        common = dict(trial=label, generator=model, expert_start=start, run=str(run))
        for g in range(last+1):
            generations.append(dict(**common, generation=g,
                                    **summarize([row for row in calls if row["generation"] == g])))
        windows = [("whole_stored_line", 0, last), ("initialization", 0, 0),
                   ("evolution_excluding_init", 1, last), ("through_fork_excluding_init", 1, start),
                   ("after_fork", start+1, last)]
        if start == 5:
            windows.append(("matched_expert_window", 6, 18))
        for phase, a, b in windows:
            row = summarize([c for c in calls if a <= c["generation"] <= b])
            n = b-a+1
            summary.append(dict(**common, window=phase, first_generation=a, last_generation=b, generations=n,
                                **row, tokens_per_generation=row["total_tokens"]/n,
                                calls_per_generation=row["logical_calls"]/n))
    write_csv(args.output / "generator_usage_summary.csv", summary, list(summary[0]))
    write_csv(args.output / "generator_usage_by_generation.csv", generations, list(generations[0]))
    for row in summary:
        print(row["trial"], row["window"], row["logical_calls"], row["total_tokens"],
              round(row["tokens_per_generation"], 1), "missing usage", row["calls_without_usage"])


if __name__ == "__main__":
    main()
