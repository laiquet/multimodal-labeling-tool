"""
Filesystem, archive, configuration and checkpoint safety helpers.

- safe_join / ensure_within: reject paths that escape a base directory
- safe_extract: extract zip / tar archives without path traversal, links,
  absolute names, or decompression bombs
- load_yaml / load_json: size-limited, safe parsers (yaml.safe_load only)
- checkpoint trust: PyTorch checkpoints are pickles; loading an untrusted one
  can execute code. Weights-only loading is used where the format allows it
  (SAM 2); full pickles (Ultralytics .pt) are only loaded once the user has
  marked the file trusted.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional, Union

PathLike = Union[str, os.PathLike]

MAX_CONFIG_BYTES = 2 * 1024 * 1024           # YAML / JSON configs
MAX_ARCHIVE_TOTAL_BYTES = 50 * 1024 ** 3     # 50 GiB uncompressed
MAX_ARCHIVE_MEMBERS = 2_000_000
MAX_COMPRESSION_RATIO = 200                  # per member; zip bombs are far higher


class UnsafePathError(ValueError):
    pass


class UnsafeArchiveError(ValueError):
    pass


def ensure_within(base: PathLike, target: PathLike) -> Path:
    """Resolved target; raises UnsafePathError if it is not inside base."""
    base_r = Path(base).resolve()
    target_r = Path(target).resolve()
    try:
        target_r.relative_to(base_r)
    except ValueError:
        raise UnsafePathError(f"Path {target} is outside {base}") from None
    return target_r


def safe_join(base: PathLike, *parts: str) -> Path:
    """Join untrusted relative parts onto base, refusing absolute paths and '..' escapes."""
    for part in parts:
        p = str(part).replace("\\", "/")
        if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
            raise UnsafePathError(f"Absolute path not allowed: {part}")
    return ensure_within(base, Path(base).joinpath(*parts))


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


def safe_filename(name: str, default: str = "item") -> str:
    """A file/folder name with path separators and odd characters removed."""
    cleaned = _SAFE_NAME.sub("_", str(name)).strip(" .")
    return cleaned[:120] or default


def _member_name_ok(name: str) -> bool:
    n = name.replace("\\", "/")
    if not n or n.startswith("/") or re.match(r"^[A-Za-z]:", n):
        return False
    return ".." not in Path(n).parts


def safe_extract(archive: PathLike, dest: PathLike) -> list[Path]:
    """
    Extract a .zip / .tar / .tar.gz / .tgz archive into dest.

    Rejects absolute names, '..' components, symlinks / hardlinks / devices,
    too many members, too much uncompressed data and extreme compression
    ratios. Returns the extracted file paths.
    """
    archive = Path(archive)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    total = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ARCHIVE_MEMBERS:
                raise UnsafeArchiveError("Archive has too many entries")
            for info in infos:
                if not _member_name_ok(info.filename):
                    raise UnsafeArchiveError(f"Unsafe entry name: {info.filename}")
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise UnsafeArchiveError(f"Symbolic link in archive: {info.filename}")
                total += info.file_size
                if total > MAX_ARCHIVE_TOTAL_BYTES:
                    raise UnsafeArchiveError("Archive expands to too much data")
                if info.compress_size and info.file_size / max(info.compress_size, 1) > MAX_COMPRESSION_RATIO \
                        and info.file_size > 10 * 1024 * 1024:
                    raise UnsafeArchiveError(f"Suspicious compression ratio: {info.filename}")
            for info in infos:
                target = safe_join(dest, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    written = 0
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > info.file_size + 1024:  # header lied about size
                            raise UnsafeArchiveError(f"Entry larger than declared: {info.filename}")
                        dst.write(chunk)
                out.append(target)
        return out
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise UnsafeArchiveError("Archive has too many entries")
            for m in members:
                if not _member_name_ok(m.name):
                    raise UnsafeArchiveError(f"Unsafe entry name: {m.name}")
                if not (m.isfile() or m.isdir()):
                    raise UnsafeArchiveError(f"Links and special files are not allowed: {m.name}")
                total += m.size
                if total > MAX_ARCHIVE_TOTAL_BYTES:
                    raise UnsafeArchiveError("Archive expands to too much data")
            for m in members:
                target = safe_join(dest, m.name)
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                out.append(target)
        return out
    raise UnsafeArchiveError(f"Not a supported archive: {archive.name}")


def _read_limited(path: PathLike, limit: int) -> str:
    size = Path(path).stat().st_size
    if size > limit:
        raise ValueError(f"{Path(path).name} is too large ({size} bytes, limit {limit})")
    return Path(path).read_text(encoding="utf-8")


def parse_yaml(text: str) -> Any:
    """yaml.safe_load: no Python object construction, so no code execution."""
    import yaml
    if len(text.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise ValueError("Configuration text is too large")
    return yaml.safe_load(text)


def load_yaml(path: PathLike) -> Any:
    return parse_yaml(_read_limited(path, MAX_CONFIG_BYTES))


def load_json(path: PathLike, limit: int = MAX_CONFIG_BYTES) -> Any:
    return json.loads(_read_limited(path, limit))


def parse_config_text(text: str) -> Any:
    """JSON if it parses as JSON, otherwise YAML (safe)."""
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return parse_yaml(text)


def sha256_file(path: PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha1_file(path: PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def atomic_write_text(path: PathLike, text: str):
    """Write via a temp file in the same folder, then rename (no torn files on crash)."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def replace_with_retry(src: PathLike, dst: PathLike, attempts: int = 10, delay: float = 0.2):
    """os.replace with retries: on Windows, antivirus/indexers briefly lock freshly written files,
    which makes renaming a just-built folder fail with WinError 5 / 32."""
    import time
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay * (i + 1))


def atomic_write_json(path: PathLike, data: Any):
    atomic_write_text(path, json.dumps(data, indent=2, default=str))


def load_weights_only(path: PathLike, map_location="cpu"):
    """torch.load restricted to tensors and plain containers (no arbitrary pickled objects)."""
    import torch
    return torch.load(str(path), map_location=map_location, weights_only=True)


def is_weights_only_loadable(path: PathLike) -> bool:
    """True when the checkpoint loads without unpickling arbitrary objects."""
    try:
        load_weights_only(path)
        return True
    except Exception:
        return False


def unique_dir(parent: PathLike, name: str) -> Path:
    """A folder under parent named name, name_2, name_3, ... that does not exist yet (created)."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    base = safe_filename(name)
    candidate, n = parent / base, 1
    while candidate.exists():
        n += 1
        candidate = parent / f"{base}_{n}"
    candidate.mkdir(parents=True)
    return candidate


def iter_files(folder: PathLike, extensions: Optional[Iterable[str]] = None, recursive: bool = True):
    """Files under folder (no symlink following), optionally filtered by extension."""
    exts = {e.lower() for e in extensions} if extensions else None
    folder = Path(folder)
    walker = os.walk(folder, followlinks=False) if recursive else [(str(folder), [], os.listdir(folder))]
    for root, _dirs, files in walker:
        for f in sorted(files):
            p = Path(root) / f
            if p.is_symlink() or not p.is_file():
                continue
            if exts is None or p.suffix.lower() in exts:
                yield p
