"""Backup, restore and verification of AI Tutor's SQLite-mode state on a persistent volume (RunPod).

State = <state-dir>/data (SQLite conversations.db, uploaded PDFs under users/<id>/, benchmark JSON) and
<state-dir>/vectorstore (Chroma). A backup is a consistent copy, made the same way as the Kaggle
notebook's snapshot: every SQLite file (app database and Chroma's chroma.sqlite3) is copied with SQLite's
backup API, never with a plain file copy, and no -journal/-wal/-shm sidecar is kept. Each archive is
checked with kaggle_persist.snapshot_problems (SQLite quick_check, data/ has a database) before it is
kept, and again before it is restored.

Nothing here deletes user state: a restore moves the current data/ and vectorstore/ to
<state-dir>/pre-restore-<timestamp>/ first, and pruning only removes this tool's own old archives.

  python deployment/runpod_state.py backup  --state-dir S --backup-dir B [--keep 14] [--label manual]
                                            [--kaggle-dataset owner/slug]   (optional off-pod copy)
  python deployment/runpod_state.py restore --state-dir S --archive B/ai-tutor-state-....tar.gz
  python deployment/runpod_state.py restore --state-dir S --kaggle-dataset owner/slug   (migration)
  python deployment/runpod_state.py verify  --state-dir S
  python deployment/runpod_state.py list    --backup-dir B
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_persist  # noqa: E402  (same directory; shared snapshot checks)

STATE_PARTS = ("data", "vectorstore")
ARCHIVE_PREFIX = "ai-tutor-state-"
ARCHIVE_PATTERN = re.compile(r"^ai-tutor-state-\d{8}T\d{6}Z(-[a-z0-9-]+)?\.tar\.gz$")
SQLITE_HEADER = b"SQLite format 3\x00"


def log(message: str) -> None:
    print(f"[state] {message}", flush=True)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_sqlite(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(16) == SQLITE_HEADER
    except OSError:
        return False


def copy_live_tree(source: Path, target: Path) -> None:
    """Copy a live state directory; every SQLite database is replaced by an SQLite backup-API copy."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*-journal", "*-wal", "*-shm"))
    for source_file in source.rglob("*"):
        if not source_file.is_file() or not _is_sqlite(source_file):
            continue
        target_file = target / source_file.relative_to(source)
        temporary = target_file.with_name(target_file.name + ".backup")
        temporary.unlink(missing_ok=True)
        # Read-write on purpose: after a crash (a Pod killed mid-write) the live database can have a hot
        # journal, and only a writable connection lets SQLite roll it back before the copy is taken.
        with sqlite3.connect(source_file, timeout=30) as source_db:
            with sqlite3.connect(temporary) as backup_db:
                source_db.backup(backup_db)
        source_db.close()
        backup_db.close()
        os.replace(temporary, target_file)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_state(state_dir: Path, staging: Path) -> dict:
    """Consistent copy of data/ and vectorstore/ into `staging`, verified. Returns a manifest."""
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    included = []
    for part in STATE_PARTS:
        source = state_dir / part
        if source.is_dir():
            copy_live_tree(source, staging / part)
            included.append(part)
    kaggle_persist.remove_sqlite_sidecars(staging)
    problems = kaggle_persist.snapshot_problems(staging)
    if not (staging / "data").is_dir():
        problems.append("no data/ directory: nothing to back up")
    if problems:
        raise RuntimeError("refusing to keep an unusable backup: " + "; ".join(problems))
    files = [path for path in staging.rglob("*") if path.is_file()]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parts": included,
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "pdf_count": sum(1 for path in files if path.suffix.lower() == ".pdf"),
        "sqlite_databases": sorted(path.relative_to(staging).as_posix() for path in files if _is_sqlite(path)),
    }


def backup(state_dir: Path, backup_dir: Path, keep: int, label: str = "", kaggle_dataset: str = "") -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    safe_label = re.sub(r"[^a-z0-9-]+", "-", label.lower()).strip("-")
    name = f"{ARCHIVE_PREFIX}{stamp}{'-' + safe_label if safe_label else ''}.tar.gz"
    staging = backup_dir / f".staging-{stamp}-{os.getpid()}"
    started = time.time()
    try:
        manifest = stage_state(state_dir, staging)
        (staging / "ai-tutor-backup.json").write_text(json.dumps(manifest, indent=2))
        partial = backup_dir / (name + ".partial")
        with tarfile.open(partial, "w:gz", compresslevel=3) as archive:
            for child in sorted(staging.iterdir()):
                archive.add(child, arcname=child.name)
        os.replace(partial, backup_dir / name)
        (backup_dir / (name + ".sha256")).write_text(f"{_sha256(backup_dir / name)}  {name}\n")
        log(f"Backup written: {backup_dir / name} ({manifest['file_count']} files, "
            f"{manifest['total_bytes'] / 1e6:.1f} MB raw, {manifest['pdf_count']} PDFs) in {time.time() - started:.1f}s")
        if kaggle_dataset:
            (staging / "ai-tutor-backup.json").unlink()
            kaggle_persist.save_dataset(kaggle_dataset, staging, title="AI Tutor RunPod state",
                                        message=f"RunPod backup {stamp}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    prune(backup_dir, keep)
    return backup_dir / name


def list_archives(backup_dir: Path) -> list[Path]:
    if not backup_dir.is_dir():
        return []
    return sorted((path for path in backup_dir.iterdir() if ARCHIVE_PATTERN.match(path.name)),
                  key=lambda path: path.name[len(ARCHIVE_PREFIX):len(ARCHIVE_PREFIX) + 16])


def prune(backup_dir: Path, keep: int) -> list[Path]:
    """Remove this tool's oldest archives beyond `keep` (never anything else)."""
    if keep <= 0:
        return []
    removed = []
    for archive in list_archives(backup_dir)[:-keep]:
        archive.unlink()
        Path(str(archive) + ".sha256").unlink(missing_ok=True)
        removed.append(archive)
        log(f"Pruned old backup {archive.name}")
    return removed


def _safe_members(archive: tarfile.TarFile):
    for member in archive.getmembers():
        parts = Path(member.name).parts
        if member.name.startswith(("/", "\\")) or ".." in parts or not (member.isfile() or member.isdir()):
            raise RuntimeError(f"unsafe entry in archive: {member.name!r}")
        if parts and parts[0] not in (*STATE_PARTS, "ai-tutor-backup.json"):
            raise RuntimeError(f"unexpected entry in archive: {member.name!r}")
        yield member


def extract_archive(archive_path: Path, destination: Path) -> None:
    checksum = Path(str(archive_path) + ".sha256")
    if checksum.exists():
        expected = checksum.read_text().split()[0]
        if _sha256(archive_path) != expected:
            raise RuntimeError(f"checksum mismatch for {archive_path.name}")
    destination.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = list(_safe_members(archive))
        archive.extractall(destination, members=members, filter="data")


def service_running(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def install_state(candidate: Path, state_dir: Path) -> Path:
    """Verify `candidate` (holding data/ [+ vectorstore/]) and swap it in; the old state is kept aside."""
    kaggle_persist.remove_sqlite_sidecars(candidate)
    problems = kaggle_persist.snapshot_problems(candidate)
    if not (candidate / "data").is_dir():
        problems.append("no data/ directory")
    if problems:
        raise RuntimeError("restore refused, the backup is not usable: " + "; ".join(problems))
    aside = state_dir / f"pre-restore-{_timestamp()}"
    aside.mkdir(parents=True)
    for part in STATE_PARTS:
        if (state_dir / part).exists():
            shutil.move(str(state_dir / part), str(aside / part))
    for part in STATE_PARTS:
        if (candidate / part).exists():
            shutil.move(str(candidate / part), str(state_dir / part))
    log(f"Restored state into {state_dir}; the previous state was kept in {aside}")
    return aside


def restore(state_dir: Path, archive: Path | None, kaggle_dataset: str, backend_port: int) -> Path:
    if service_running(backend_port):
        raise RuntimeError(f"the backend is listening on 127.0.0.1:{backend_port}; run deployment/runpod/stop.sh first")
    state_dir.mkdir(parents=True, exist_ok=True)
    work = state_dir / f".restore-{_timestamp()}"
    try:
        if archive is not None:
            extract_archive(archive, work)
        else:
            if not kaggle_persist.restore_dataset(kaggle_dataset, work):
                raise RuntimeError(f"no usable snapshot downloaded from Kaggle Dataset {kaggle_dataset}")
        return install_state(work, state_dir)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def verify(state_dir: Path) -> list[str]:
    """Read-only check of the live state (quick_check of every SQLite file, data/ has a database)."""
    data_dir = state_dir / "data"
    if not data_dir.is_dir():
        return [f"{data_dir} does not exist"]
    # Only the live parts: pre-restore-*/ folders next to them may hold the very copy a restore replaced.
    problems = []
    for part in STATE_PARTS:
        if (state_dir / part).is_dir():
            problems += [f"{part}/{problem}" for problem in kaggle_persist.snapshot_problems(state_dir / part)]
    if not any(_is_sqlite(path) for path in data_dir.rglob("*") if path.is_file()):
        problems.append("data/ has no SQLite database")
    return problems


def user_count(database: Path) -> int:
    """Real accounts in the app database (0 when it is missing or brand new). The app's schema setup always
    creates the placeholder legacy account (config.LEGACY_USER_EMAIL), so it is not counted. Only SELECTs;
    the connection is writable so a hot journal left by a crash can be rolled back (a read-only one fails)."""
    if not database.is_file():
        return 0
    legacy_email = os.environ.get("AI_TUTOR_LEGACY_EMAIL", "legacy-local@invalid.local").strip().lower()
    connection = sqlite3.connect(database, timeout=30)
    try:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'").fetchone():
            return 0
        return connection.execute("SELECT COUNT(*) FROM users WHERE lower(email) <> ?", (legacy_email,)).fetchone()[0]
    finally:
        connection.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AI Tutor state backup/restore (SQLite mode)")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--state-dir", required=True, type=Path)
    b.add_argument("--backup-dir", required=True, type=Path)
    b.add_argument("--keep", type=int, default=int(os.environ.get("AI_TUTOR_BACKUP_KEEP", "14")))
    b.add_argument("--label", default="")
    b.add_argument("--kaggle-dataset", default="", help="also upload to this private Kaggle Dataset")
    r = sub.add_parser("restore")
    r.add_argument("--state-dir", required=True, type=Path)
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--kaggle-dataset", default="")
    r.add_argument("--backend-port", type=int, default=int(os.environ.get("BACKEND_PORT", "8000")))
    v = sub.add_parser("verify")
    v.add_argument("--state-dir", required=True, type=Path)
    ls = sub.add_parser("list")
    ls.add_argument("--backup-dir", required=True, type=Path)
    users = sub.add_parser("users", help="print the number of accounts in the app database")
    users.add_argument("--database", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "users":
            print(user_count(args.database))
            return 0
        if args.command == "backup":
            backup(args.state_dir, args.backup_dir, args.keep, args.label, args.kaggle_dataset)
        elif args.command == "restore":
            restore(args.state_dir, args.archive, args.kaggle_dataset, args.backend_port)
        elif args.command == "verify":
            problems = verify(args.state_dir)
            for problem in problems:
                log(f"PROBLEM: {problem}")
            if problems:
                return 1
            log(f"State OK: {args.state_dir}")
        elif args.command == "list":
            for archive in list_archives(args.backup_dir):
                print(f"{archive.stat().st_size / 1e6:10.1f} MB  {archive}")
    except RuntimeError as error:
        log(f"ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
