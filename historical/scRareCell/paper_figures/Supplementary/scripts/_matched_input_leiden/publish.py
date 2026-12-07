"""Replace a managed figure directory and recover interrupted swaps on the next run."""
import fcntl
import json
import os
import shutil
import stat
from pathlib import Path


_OWNER = "CREST.matched-input-leiden.figures"
_INVENTORY = ".managed_matched_input_leiden.json"
_WORK_MARK = ".crest-matched-input-publisher"
_DISCARD = ".discard-previous"


def _require(value, message):
    if not value:
        raise RuntimeError(message)


def _present(path):
    return os.path.lexists(path)


def _directory(path):
    _require(path.is_dir() and not path.is_symlink(), f"Expected a real directory: {path}")


def _contents(folder):
    entries = set()
    for item in folder.rglob("*"):
        _require(not item.is_symlink() and (item.is_file() or item.is_dir()),
                 f"Unexpected file type in figure directory: {item}")
        entries.add(item.relative_to(folder).as_posix())
    return entries


def _check_output(folder):
    _directory(folder)
    actual = _contents(folder)
    if not actual:
        return
    marker = folder / _INVENTORY
    _require(_INVENTORY in actual and marker.is_file(), f"Unmanaged figure directory: {folder}")
    record = json.loads(marker.read_text(encoding="utf-8"))
    _require(isinstance(record, dict) and record.get("owner") == _OWNER
             and isinstance(record.get("paths"), list), f"Unrecognized owner file: {marker}")
    unknown = actual - {_INVENTORY} - set(record["paths"])
    _require(not unknown, f"Found untracked files in {folder}: {', '.join(sorted(unknown))}")


def _empty_mark(path):
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size == 0,
             f"Unrecognized transaction marker: {path}")


def _recover(dest, work):
    if not _present(work):
        return
    _directory(work)
    entries = {p.name for p in work.iterdir()}
    if not entries:
        work.rmdir()
        return
    _empty_mark(work / _WORK_MARK)
    unknown = entries - {_WORK_MARK, _DISCARD, "stage", "previous"}
    _require(not unknown, f"Unrecognized transaction files in {work}: {sorted(unknown)}")
    previous, stage, discard = work / "previous", work / "stage", work / _DISCARD
    if _present(discard):
        _empty_mark(discard)
        _require(_present(dest), f"Published output missing during cleanup: {dest}")
    if _present(previous):
        _directory(previous)
        if _present(dest):
            # Successful rename. Create a durable-in-process marker before multi-file cleanup.
            _check_output(dest)
            if not _present(discard):
                _check_output(previous)
                discard.touch(exist_ok=False)
            shutil.rmtree(previous)
        else:
            # Old output moved aside, new output never installed.
            _check_output(previous)
            os.replace(previous, dest)
    if _present(stage):
        _directory(stage)
        shutil.rmtree(stage)
    if _present(discard):
        discard.unlink()
    (work / _WORK_MARK).unlink()
    work.rmdir()


def publish(dest, builder):
    """Call builder(stage) under a stable lock; replace dest after builder succeeds.

    builder writes and validates its entire deliverable. An empty preexisting dest
    is accepted. A nonempty dest must carry this publisher's inventory and must
    have no added, untracked paths. Recovery covers interrupted processes.
    """
    dest = Path(dest)
    _require(dest.name not in {"", ".", ".."}, f"Invalid publication folder: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    _directory(dest.parent)
    work = dest.parent / f".{dest.name}.publish-work"
    lock_path = dest.parent / f".{dest.name}.publish.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        _require(stat.S_ISREG(os.fstat(fd).st_mode), f"Expected regular lock file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        _recover(dest, work)
        if _present(dest):
            _check_output(dest)
        work.mkdir(mode=0o700)
        (work / _WORK_MARK).touch(exist_ok=False)
        try:
            stage = work / "stage"
            stage.mkdir()
            builder(stage)
            _directory(stage)
            paths = _contents(stage)
            _require(_INVENTORY not in paths, f"Reserved publisher marker: {_INVENTORY}")
            _require(any((stage / p).is_file() for p in paths), f"Empty output from builder: {stage}")
            record = {"owner": _OWNER, "paths": sorted(paths)}
            (stage / _INVENTORY).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            if _present(dest):
                _check_output(dest)
                os.replace(dest, work / "previous")
            os.replace(stage, dest)
        finally:
            _recover(dest, work)
    return dest
