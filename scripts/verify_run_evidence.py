"""Verify the contents and source-code references of archived experiment runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import tarfile

from export_run_evidence import safe_content, source_content


def verify_run(index_path):
    folder = index_path.parent
    index = json.loads(index_path.read_text())
    seen = {}
    calls, policy_records = 0, 0
    for filename, entries in sorted(index["files"].items()):
        path = folder / filename
        with tarfile.open(path, "r:gz") as archive:
            for entry, member in zip(entries, archive, strict=True):
                assert member.name == entry["path"] and member.name not in seen
                assert not member.name.startswith("/") and ".." not in Path(member.name).parts
                if member.islnk():
                    assert member.linkname == entry["same_bytes_as"]
                    assert seen[member.linkname] == (entry["sha256"], entry["bytes"])
                else:
                    assert member.isfile()
                    data = archive.extractfile(member).read()
                    assert len(data) == entry["bytes"]
                    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
                    if Path(member.name).name == "source.tar.gz":
                        source_content(Path(member.name), data, [])
                    else:
                        assert safe_content(data, [])[0] == data
                seen[member.name] = entry["sha256"], entry["bytes"]
                path = Path(member.name)
                if path.parts[0] == "llm_raw" and path.name == "meta.json":
                    calls += 1
                if path.parts[0] == "individuals" and path.name == "result.json":
                    policy_records += 1
    assert calls == index["original_model_call_metadata"]
    rows = list(csv.DictReader((folder / "candidate_index.csv").open(newline="")))
    assert len(rows) == policy_records
    for row in rows:
        path = Path(row["record_path"])
        assert str(path) in seen
        for stage in ("presolve", "dispatch"):
            if row[f"{stage}_sha256"]:
                file = str(path.with_name(f"{stage}.py"))
                assert seen[file][0] == row[f"{stage}_sha256"], file
    return dict(directory=str(folder), files=len(seen), candidates=policy_records, model_call_metadata=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    indexes = sorted(args.root.rglob("archive_index.json"))
    if not indexes:
        parser.error("no archive indexes found")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(verify_run, indexes))
    totals = {key: sum(row[key] for row in results)
              for key in ("files", "candidates", "model_call_metadata")}
    summary = dict(runs=len(results), **totals, details=results)
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(results)} runs, {totals['files']} files, {totals['candidates']} candidate records, "
          f"and {totals['model_call_metadata']} call metadata records.")


if __name__ == "__main__":
    main()
