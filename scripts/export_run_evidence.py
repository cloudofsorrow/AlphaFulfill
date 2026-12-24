"""Export audited experiment runs as indexed archives and source snapshots."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile


TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".log", ".md", ".py", ".txt", ".yaml", ".yml"}
RECORD_ROOTS = {"attempts", "checker_calls", "consistency", "extracted", "historical",
                "human_review", "individuals", "inputs", "parent_evidence", "provenance"}
PRIVATE_OUTPUT = {"reasoning.txt", "raw_response.json"}
PRIVATE_DIRS = {"__pycache__", "cache", "dispatch-cache", "presolve_cache", "validation_cache"}
TOKEN = re.compile(
    rb"(?i)(?:sk-(?:proj-|ant-|svcacct-)?|gh[pousr]_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{18,}"
    rb"|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
    rb"|(?:authorization|api[_-]?key|access[_-]?token|secret[_-]?key)\s*['\"]?\s*[:=]\s*['\"][A-Za-z0-9_+=./-]{28,}['\"]"
    rb"|bearer\s+(?:eyJ|sk-)[A-Za-z0-9_.-]{18,}"
)
THINK = re.compile(rb"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
REVIEW_ROOTS = {"rounds", "human_review"}


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_content(data, known_secrets):
    content, replaced = TOKEN.subn(b"[redacted credential]", data)
    for secret in known_secrets:
        if secret in content:
            replaced += content.count(secret)
            content = content.replace(secret, b"[redacted credential]")
    content, thinking = THINK.subn(b"[private reasoning omitted]", content)
    return content, replaced, thinking


def selected_files(folder, roots):
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(folder)
        if not any(part in PRIVATE_DIRS or part.startswith(".") for part in relative.parts):
            if path.name not in PRIVATE_OUTPUT and (path.suffix in TEXT_SUFFIXES or
                    path.suffix == ".npz" or path.name == "source.tar.gz"):
                if roots is None or len(relative.parts) == 1 or relative.parts[0] in roots:
                    yield path, relative


def source_content(path, data, known_secrets):
    # Source snapshots may already be gzipped. Review every member before publishing.
    if path.name != "source.tar.gz":
        return safe_content(data, known_secrets)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as source:
        for member in source:
            if not member.isfile():
                continue
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(member.name)
            contents = stream.read()
            _, redactions, reasoning = safe_content(contents, known_secrets)
            if redactions or reasoning:
                raise ValueError(f"review source archive member {member.name} before publishing")
    return data, 0, 0


def archive(target, files, known_secrets, identical):
    entries = []
    with tarfile.open(target, mode="w:gz", compresslevel=3) as output:
        for path, relative in files:
            data = path.read_bytes()
            contents, replaced, reasoning = source_content(path, data, known_secrets)
            member = tarfile.TarInfo(str(relative))
            member.mtime = int(path.stat().st_mtime)
            member.mode = 0o644
            checksum = digest(contents)
            previous = identical.setdefault(checksum, str(relative))
            entry = dict(path=str(relative), bytes=len(contents), sha256=checksum,
                         source_sha256=digest(data), credential_redactions=replaced,
                         reasoning_blocks_omitted=reasoning)
            if previous != str(relative):
                member.type = tarfile.LNKTYPE
                member.linkname = previous
                output.addfile(member)
                entry["same_bytes_as"] = previous
            else:
                member.size = len(contents)
                output.addfile(member, io.BytesIO(contents))
            entries.append(entry)
    if target.stat().st_size > 48 * 1024**2:
        raise ValueError(f"split archive into smaller bundles: {target}")
    return entries


def archive_parts(destination, stem, files, known_secrets):
    limit = 36 * 1024**2
    parts, batch, size = [], [], 0
    for path, relative in files:
        amount = path.stat().st_size + 1024
        if batch and size + amount > limit:
            parts.append(batch)
            batch, size = [], 0
        batch.append((path, relative))
        size += amount
    if batch:
        parts.append(batch)
    index, identical = {}, {}
    for number, batch in enumerate(parts, 1):
        name = f"{stem}-{number:02d}.tar.gz" if len(parts) > 1 else f"{stem}.tar.gz"
        index[name] = archive(destination/name, batch, known_secrets, identical)
    return index


def policy_inventory(run, destination):
    with (destination / "candidate_index.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "generation", "parent_ids", "origin", "training_cost",
                         "presolve_sha256", "dispatch_sha256", "source_call_ids", "record_path"))
        for path in sorted((run / "individuals").glob("*/result.json")):
            result = read(path)
            metrics = result.get("result") or {}
            hashes = []
            for stage in ("presolve", "dispatch"):
                source = path.with_name(f"{stage}.py")
                hashes.append(digest(source.read_bytes()) if source.is_file() else "")
            writer.writerow((result["id"], result.get("generation"), json.dumps(result.get("parent_ids")),
                             result.get("origin"), metrics.get("cost_real"), *hashes,
                             json.dumps(result.get("source_call_ids_by_code") or {}),
                             str(path.relative_to(run))))


def run_summary(run, destination):
    summary = read(run / "summary.json")
    event_path = run / "events.jsonl"
    checkpoints = []
    if event_path.is_file():
        for line in event_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("type") == "checkpoint_committed":
                checkpoints.append(row["payload"])
    fields = ("iteration", "api_calls", "budget_api_calls", "generation_stats", "early_stopping")
    write(destination / "run_summary.json", dict(
        **{field: summary[field] for field in fields if field in summary},
        population_ids=[r["id"] for r in summary.get("population", [])],
        checkpoint_index=checkpoints,
        status=read(run/"status.json") if (run/"status.json").is_file() else None,
    ))


def export(run, destination, review, known_secrets):
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    root_files = sorted(p for p in run.iterdir() if p.is_file() and not p.is_symlink() and
                        p.suffix in TEXT_SUFFIXES)
    files.extend((p, Path(p.name)) for p in root_files)
    for name in sorted(RECORD_ROOTS):
        root = run / name
        if root.is_dir():
            files.extend((p, Path(name)/relative) for p, relative in selected_files(root, None))
    if review and review.is_dir():
        files.extend((p, Path("expert_session")/relative) for p, relative in selected_files(review, REVIEW_ROOTS))
    files = [(p, r) for p,r in files if not p.name.endswith(".local.json")]
    index = archive_parts(destination, "records", files, known_secrets)
    calls = run/"llm_raw"
    if calls.is_dir():
        allowed = {"prompt.txt", "response.txt", "meta.json", "reservation.json", "transport.jsonl"}
        entries = [(p, Path("llm_raw")/relative) for p, relative in selected_files(calls, None)
                   if p.name in allowed]
        if entries:
            index.update(archive_parts(destination, "model_calls", entries, known_secrets))
    policy_inventory(run, destination)
    run_summary(run, destination)
    write(destination/"archive_index.json", dict(
        run_name=run.name, source=str(run), source_review=str(review) if review else None,
        original_model_call_metadata=len(list(calls.glob("*/meta.json"))),
        files=index,
    ))
    print(run.name, {key: len(value) for key,value in index.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-key-file", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    secrets = [
        key.strip().encode() for path in args.local_key_file
        for key in read(path).get("api_keys", []) if isinstance(key, str) and len(key.strip()) >= 12
    ]
    plan = read(args.plan)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = []
        for row in plan:
            run = Path(row["run"])
            review = Path(row["review"]) if row.get("review") else None
            tasks.append(pool.submit(export, run, args.output/row.get("name",run.name), review,secrets))
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
