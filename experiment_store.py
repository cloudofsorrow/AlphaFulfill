"""Durable experiment records shared by runners and analysis tools.

Snapshots and checkpoint commits are immutable. JSON projections may be replaced
atomically; the append-only, hash-linked event journal records their history.
No credentials, environment dump, or solver licenses are collected.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import socket
import sys
import tarfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 1
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    """fsync + atomic replace. Engine checkpoint JSON preserves infinity values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(tmp, path)  # atomic create, fails if another writer won
            tmp.unlink()
        else:
            os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(json_safe({"time": utc_now(), **record}), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream, fcntl.LOCK_UN)


class RunLock:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.stream = None

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stream = (self.run_dir / ".run.lock").open("a+")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise RuntimeError(f"another process owns this run: {self.run_dir}") from None
        return self

    def __exit__(self, *exc):
        if self.stream:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()


class EventLog:
    def __init__(self, root: Path):
        self.path = Path(root) / "events.jsonl"
        with _LOCKS_GUARD:
            self.lock = _LOCKS.setdefault(str(self.path.resolve()), threading.RLock())

    def append(self, kind: str, **payload) -> dict:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # flock also protects writers in forked evaluation workers/tools.
            with self.path.open("a+b") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0, os.SEEK_END)
                end = stream.tell()
                tail = b""
                position = end
                while position > 0 and tail.count(b"\n") < 2:
                    size = min(position, 8192)
                    position -= size
                    stream.seek(position)
                    tail = stream.read(size) + tail
                if tail and not tail.endswith(b"\n"):
                    raise ValueError("incomplete event journal tail; resume the run to recover it")
                last = json.loads(tail.rstrip(b"\n").rsplit(b"\n", 1)[-1]) if tail else None
                status_path = self.path.parent / "status.json"
                status = read_json(status_path) if status_path.is_file() else {}
                item = {"seq": last["seq"] + 1 if last else 1,
                        "time": utc_now(), "type": kind,
                        "attempt_id": payload.get("attempt_id", status.get("attempt_id")),
                        "previous_sha256": last["sha256"] if last else None,
                        "payload": json_safe(payload)}
                item["sha256"] = text_hash(json.dumps(item, sort_keys=True, ensure_ascii=False))
                stream.seek(0, os.SEEK_END)
                stream.write((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                fcntl.flock(stream, fcntl.LOCK_UN)
                return item


def recover_journal_tail(root: Path) -> bool:
    """Archive an unterminated write, then restore the last fsynced line boundary.

    Call only while holding the run lock. Interior corruption is never repaired.
    """
    path = root / "events.jsonl"
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    end = data.rfind(b"\n") + 1
    incomplete = data[end:]
    archive = root / "recovery" / f"journal-tail-{uuid.uuid4().hex}.bin"
    archive.parent.mkdir(exist_ok=True)
    with archive.open("xb") as stream:
        stream.write(incomplete)
        stream.flush()
        os.fsync(stream.fileno())
    with path.open("r+b") as stream:
        stream.truncate(end)
        stream.flush()
        os.fsync(stream.fileno())
    EventLog(root).append("journal_tail_recovered", archive=str(archive.relative_to(root)),
                          sha256=sha256(archive), bytes=len(incomplete))
    return True


def verify_events(root: Path) -> list[dict]:
    path = Path(root) / "events.jsonl"
    previous = None
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        item = json.loads(line)
        digest = item.pop("sha256")
        if item["seq"] != n or item["previous_sha256"] != previous:
            raise ValueError(f"event chain/order mismatch at line {n}")
        if text_hash(json.dumps(item, sort_keys=True, ensure_ascii=False)) != digest:
            raise ValueError(f"event checksum mismatch at line {n}")
        item["sha256"] = digest
        items.append(item)
        previous = digest
    return items


def source_files(root: Path = ROOT) -> list[Path]:
    paths = [*root.glob("*.py"), *root.glob("requirements*.txt"), root / "pytest.ini"]
    for base in ("static/src", "static/scripts", "dynamic/src", "dynamic/scripts", "scripts", "tests"):
        paths.extend(p for p in (root / base).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".md", ".txt"}
                     and "__pycache__" not in p.parts)
    paths.extend(root / name for name in ("static/requirements.txt", "dynamic/requirements.txt"))
    return sorted({p for p in paths if p.is_file()})


def environment_record() -> dict:
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "hostname": socket.gethostname(),
            "packages": dict(sorted((d.metadata["Name"], d.version)
                                     for d in importlib.metadata.distributions()
                                     if d.metadata["Name"])),
            "threads": {k: os.environ[k] for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED") if k in os.environ}}


def panel_fingerprint(path: Path) -> dict:
    path = Path(path)
    rows = []
    for sub in sorted(path.iterdir()):
        if sub.is_dir() and (sub / "meta.json").is_file():
            row = {"name": sub.name,
                         "meta_sha256": sha256(sub / "meta.json"),
                         "arrays_sha256": sha256(sub / "arrays.npz")}
            extra = {name: sha256(sub / name) for name in ("changes.json", "dynamic_meta.json")
                     if (sub / name).is_file()}
            if extra:
                row["extra_sha256"] = extra
            rows.append(row)
    if not rows:
        raise ValueError(f"no instances under {path}")
    return {"n_instances": len(rows), "instances": rows}


def snapshot_panel(source: Path | None, dest: Path, instances=None, *, names=None) -> dict:
    dest.mkdir(parents=True, exist_ok=False)
    if source is not None:
        for sub in sorted(Path(source).iterdir()):
            if names is not None and sub.name not in names:
                continue
            if sub.is_dir() and (sub / "meta.json").is_file():
                target = dest / sub.name
                target.mkdir()
                for name in ("meta.json", "arrays.npz"):
                    shutil.copyfile(sub / name, target / name)
                for name in ("changes.json", "dynamic_meta.json"):
                    if (sub / name).is_file():
                        shutil.copyfile(sub / name, target / name)
    else:
        for i, inst in enumerate(instances or []):
            inst.save(dest, name=f"instance_{i:05d}")
    return panel_fingerprint(dest)


def assert_disjoint(train: Path, validation: Path) -> None:
    """Reject shared data and shared declared instance seeds; path names are insufficient."""
    def identities(path):
        data, seeds = set(), set()
        for sub in path.iterdir():
            if sub.is_dir() and (sub / "meta.json").is_file():
                data.add(sha256(sub / "arrays.npz"))
                seed = read_json(sub / "meta.json").get("seed")
                if seed is not None:
                    seeds.add(str(seed))
        return data, seeds
    a, sa = identities(train)
    b, sb = identities(validation)
    if a & b or sa & sb:
        raise ValueError("training and validation overlap in data or instance seed")


def inventory(root: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    excluded = exclude or set()
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink()
            and p.name not in excluded and not p.name.startswith(".")}


def seal_artifacts(root: Path) -> None:
    # The journal authenticates the inventory, so the journal itself must be
    # excluded from the inventory to avoid a circular checksum dependency.
    atomic_json(root / "artifacts.json", {"created_at": utc_now(),
        "files": inventory(root, exclude={"artifacts.json", "events.jsonl"})})
    EventLog(root).append("artifact_inventory_sealed", sha256=sha256(root / "artifacts.json"))


class ManagedRun:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.events = EventLog(self.root)
        self.attempt: Path | None = None

    def initialize(self, arguments: dict, *, kind: str = "search", metadata=None) -> dict:
        if (self.root / "manifest.json").exists():
            raise FileExistsError(f"run already initialized: {self.root}")
        provenance = self.root / "provenance"
        provenance.mkdir(parents=True)
        files = source_files()
        fingerprints = {str(p.relative_to(ROOT)): sha256(p) for p in files}
        redactions = {}
        with tarfile.open(provenance / "source.tar.gz", "w:gz") as archive:
            for p in files:
                relative = str(p.relative_to(ROOT))
                if relative == "static/src/config.py":
                    original = p.read_bytes()
                    sanitized = re.sub(rb"sk-[A-Za-z0-9_-]+", b"REDACTED_API_KEY", original)
                    if sanitized != original:
                        info = archive.gettarinfo(str(p), arcname=relative)
                        info.size = len(sanitized)
                        archive.addfile(info, io.BytesIO(sanitized))
                        redactions[relative] = {"reason": "API credentials removed; restore via environment variables",
                                                "archived_sha256": hashlib.sha256(sanitized).hexdigest()}
                        continue
                archive.add(p, arcname=relative, recursive=False)
        atomic_json(provenance / "environment.json", environment_record(), exclusive=True)
        manifest = {"schema_version": SCHEMA_VERSION, "run_id": uuid.uuid4().hex,
                    "kind": kind, "created_at": utc_now(), "arguments": arguments,
                    "metadata": metadata or {}, "code_sha256": fingerprints,
                    "source_redactions": redactions,
                    "source_archive_sha256": sha256(provenance / "source.tar.gz"),
                    "environment_sha256": sha256(provenance / "environment.json")}
        atomic_json(self.root / "manifest.json", manifest, exclusive=True)
        self.events.append("run_created", run_id=manifest["run_id"],
                           manifest_sha256=sha256(self.root / "manifest.json"))
        return manifest

    def start(self, arguments: dict, *, resume: bool = False) -> None:
        attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self.attempt = self.root / "attempts" / attempt_id
        self.attempt.mkdir(parents=True, exist_ok=False)
        atomic_json(self.attempt / "started.json", {
            "started_at": utc_now(), "resume": resume, "arguments": arguments,
            "pid": os.getpid(), "hostname": socket.gethostname()}, exclusive=True)
        self.events.append("attempt_started", attempt_id=attempt_id, resume=resume,
                           arguments=arguments)
        atomic_json(self.root / "status.json", {"state": "running", "attempt_id": attempt_id,
                                               "updated_at": utc_now()})

    def finish(self, state: str, *, error: str | None = None, **details) -> None:
        record = {"state": state, "updated_at": utc_now(), "error": error, **details}
        if self.attempt:
            record["attempt_id"] = self.attempt.name
            atomic_json(self.attempt / "finished.json", record, exclusive=True)
        self.events.append("attempt_finished", **record)
        atomic_json(self.root / "status.json", record)
        # Hash complete artifacts only after writers have stopped. The journal
        # remains independently verifiable and is included in this inventory.
        seal_artifacts(self.root)

    def verify_inputs_and_code(self) -> None:
        events = verify_events(self.root)
        manifest = read_json(self.root / "manifest.json")
        created = next(e for e in events if e["type"] == "run_created")
        if sha256(self.root / "manifest.json") != created["payload"]["manifest_sha256"]:
            raise ValueError("run manifest changed")
        for name, digest in manifest["code_sha256"].items():
            if not (ROOT / name).is_file() or sha256(ROOT / name) != digest:
                raise ValueError(f"code changed since launch: {name}; restore the source snapshot first")
        recorded_environment = read_json(self.root / "provenance/environment.json")
        current_environment = environment_record()
        if recorded_environment["python"].split()[0] != current_environment["python"].split()[0]:
            raise ValueError("Python version differs from launch environment")
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "coptpy", "cvxpy", "requests", "openai"):
            if recorded_environment["packages"].get(name) != current_environment["packages"].get(name):
                raise ValueError(f"package version differs from launch: {name}")
        inputs = read_json(self.root / "inputs.json")
        recorded = next(e for e in events if e["type"] == "inputs_snapshotted")
        if sha256(self.root / "inputs.json") != recorded["payload"]["sha256"]:
            raise ValueError("inputs.json changed")
        for label, recorded in inputs.get("panels", {}).items():
            if panel_fingerprint(self.root / "inputs" / label) != recorded:
                raise ValueError(f"input snapshot changed: {label}")
        if inputs.get("initial_rules_sha256") != sha256(self.root / "rules.md"):
            raise ValueError("rules.md changed; an experiment continuation must keep its rules")


class Tee:
    def __init__(self, console, stream):
        self.console, self.stream = console, stream
        self.lock = threading.Lock()

    def write(self, value):
        with self.lock:
            self.console.write(value)
            self.stream.write(value)
            self.stream.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        if not self.stream.closed:
            self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextlib.contextmanager
def capture_console(path: Path):
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
            yield


def commit_checkpoint(root: Path, data: dict) -> Path:
    directory = root / "checkpoints"
    directory.mkdir(exist_ok=True)
    revisions = [int(p.stem) for p in directory.glob("*.json") if p.stem.isdigit()]
    path = directory / f"{max(revisions, default=0) + 1:08d}.json"
    atomic_json(path, data, exclusive=True)
    EventLog(root).append("checkpoint_committed", path=str(path.relative_to(root)),
                          sha256=sha256(path), iteration=data["iteration"],
                          phase=data.get("checkpoint_phase", "legacy"),
                          population_ids=[i["id"] for i in data["population"]])
    # Immutable commit + journal are authoritative; summary is a compatibility view.
    atomic_json(root / "summary.json", data)
    return path


def latest_checkpoint(root: Path, *, complete_only: bool = True) -> tuple[dict, Path]:
    commits = sorted((root / "checkpoints").glob("[0-9]*.json"), reverse=True)
    if commits:
        events = verify_events(root)
        digests = {e["payload"]["path"]: e["payload"]["sha256"]
                   for e in events if e["type"] == "checkpoint_committed"}
        for path in commits:
            expected = digests.get(str(path.relative_to(root)))
            if expected is None:
                continue  # write finished, commit event did not: not committed
            if sha256(path) != expected:
                raise ValueError(f"checkpoint changed: {path}")
            data = read_json(path)
            if not complete_only or data.get("checkpoint_phase") == "generation_complete":
                return data, path
        raise FileNotFoundError("no completed generation checkpoint; only partial state exists")
    if (root / "manifest.json").exists():
        raise FileNotFoundError("managed run has no committed checkpoint")
    return read_json(root / "summary.json"), root / "summary.json"


def verify_run(root: Path, *, check_current_code: bool = False) -> dict:
    root = Path(root).resolve()
    errors = []
    events = []
    try:
        events = verify_events(root)
        created = next(e for e in events if e["type"] == "run_created")
        if sha256(root / "manifest.json") != created["payload"]["manifest_sha256"]:
            errors.append("manifest.json checksum mismatch")
        manifest = read_json(root / "manifest.json")
        for rel, key in (("provenance/source.tar.gz", "source_archive_sha256"),
                         ("provenance/environment.json", "environment_sha256")):
            if sha256(root / rel) != manifest[key]:
                errors.append(f"checksum mismatch: {rel}")
        for event in events:
            if event["type"] == "checkpoint_committed":
                payload = event["payload"]
                if sha256(root / payload["path"]) != payload["sha256"]:
                    errors.append(f"checkpoint checksum mismatch: {payload['path']}")
            if event["type"] == "inputs_snapshotted":
                if sha256(root / "inputs.json") != event["payload"]["sha256"]:
                    errors.append("inputs.json checksum mismatch")
                for label, recorded in event["payload"]["panels"].items():
                    if panel_fingerprint(root / "inputs" / label) != recorded:
                        errors.append(f"input panel changed: {label}")
        if (root / "artifacts.json").is_file():
            seals = [e for e in events if e["type"] == "artifact_inventory_sealed"]
            if not seals or sha256(root / "artifacts.json") != seals[-1]["payload"]["sha256"]:
                errors.append("artifact inventory checksum mismatch")
            for rel, digest in read_json(root / "artifacts.json")["files"].items():
                if not (root / rel).is_file() or sha256(root / rel) != digest:
                    errors.append(f"artifact missing/changed: {rel}")
            recorded_files = read_json(root / "artifacts.json")["files"]
            current_files = inventory(root, exclude={"artifacts.json", "events.jsonl"})
            for rel in current_files.keys() - recorded_files.keys():
                errors.append(f"unrecorded artifact: {rel}")
        if manifest["kind"] == "search" and (root / "status.json").is_file():
            status = read_json(root / "status.json")
            if status["state"] in {"completed", "ready"}:
                _, committed = latest_checkpoint(root)
                if sha256(root / "summary.json") != sha256(committed):
                    errors.append("summary.json differs from the last complete checkpoint")
        if manifest["kind"] == "batch":
            for child in (root / "runs").glob("*/manifest.json"):
                child_report = verify_run(child.parent)
                if not child_report["ok"]:
                    errors.append(f"child run failed verification: {child.parent.name}: {child_report['errors']}")
        if check_current_code:
            ManagedRun(root).verify_inputs_and_code()
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        errors.append(str(exc) or "missing run_created event")
    return {"run_dir": str(root), "ok": not errors, "errors": errors,
            "event_count": len(events)}
