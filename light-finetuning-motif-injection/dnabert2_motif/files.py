"""Small, deterministic file formats and commit-on-success result directories."""

import csv
import gzip
import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def table(path, names, rows):
    def write(f):
        w = csv.writer(f, delimiter="," if path.suffix == ".csv" else "\t", lineterminator="\n")
        w.writerow(names)
        for row in rows:
            w.writerow(["NA" if v is None else v for v in row])

    if path.suffix == ".gz":
        with (
            gzip.GzipFile(path, mode="wb", compresslevel=3, mtime=0) as stream,
            io.TextIOWrapper(stream, encoding="utf8", newline="") as fp,
        ):
            write(fp)
    else:
        with path.open("w", encoding="utf8", newline="") as fp:
            write(fp)


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp, delimiter="," if path.suffix == ".csv" else "\t")


@contextmanager
def stage(target):
    """Competing jobs may finish in either order. Never overwrite a completed run."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError(f"Already exists: {target}. Use a fresh output directory.")
    with TemporaryDirectory(dir=target.parent, prefix=".pending-") as tmp:
        work = Path(tmp) / "result"
        work.mkdir()
        yield work
        work.rename(target)


def commit(directory, meta):
    files = {
        str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()
    }
    write_json(directory / "manifest.json", dict(meta, files=files))
    (directory / "manifest.sha256").write_text(sha(directory / "manifest.json") + "\n")


def verify(directory, relative_paths=None):
    path = directory / "manifest.json"
    if sha(path) != (directory / "manifest.sha256").read_text().strip():
        raise ValueError(f"Manifest changed in {directory}")
    meta = load(path)
    for rel in meta["files"] if relative_paths is None else relative_paths:
        if meta["files"][rel] != sha(directory / rel):
            raise ValueError(f"Checksum mismatch at {directory / rel}")
    return meta


@contextmanager
def exclusive(path):
    """Prevent duplicate training on a shared POSIX filesystem."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"An active process holds {path}") from exc
        yield
