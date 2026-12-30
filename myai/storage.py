"""Cloud UTF-8 JSON/JSONL storage for HOLO (Body + Information)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SUBDIRS = ("body", "chats", "memory", "research", "knowledge", "datasets", "logs")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_now(offset_hours: int = 6) -> datetime:
    return datetime.now(timezone(timedelta(hours=offset_hours)))


class Storage:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in SUBDIRS:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def path(self, relative: str | Path) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def backup_body(self, package_dir: str | Path) -> int:
        src = Path(package_dir)
        dst = self.root / "body"
        dst.mkdir(parents=True, exist_ok=True)
        count = 0
        if src.exists() and src.is_dir():
            for py_file in sorted(src.glob("*.py")):
                shutil.copy2(py_file, dst / py_file.name)
                count += 1
        return count

    def load_json(self, relative: str | Path, default: Any = None) -> Any:
        target = self.root / relative
        if not target.exists():
            return default
        try:
            with target.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return default

    def save_json(self, relative: str | Path, data: Any) -> Path:
        target = self.path(relative)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
        return target

    def append_jsonl(
        self,
        subdir: str,
        record: dict[str, Any],
        filename: str = "data.jsonl",
        max_bytes: int | None = None,
        keep_lines: int = 1200,
    ) -> Path:
        """Append one JSON line. If ``max_bytes`` is set and the log grew past it,
        keep only the newest ``keep_lines`` records (atomic rewrite) so months of
        heavy use never turn a log into a multi-megabyte Drive file."""
        target = self.path(Path(subdir) / filename)
        if max_bytes:
            try:
                if target.exists() and target.stat().st_size > int(max_bytes):
                    tail: deque[str] = deque(maxlen=max(10, int(keep_lines)))
                    with target.open("r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if line.strip():
                                tail.append(line if line.endswith("\n") else line + "\n")
                    fd, tmp_name = tempfile.mkstemp(prefix=".trim-", dir=str(target.parent))
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as out:
                            out.writelines(tail)
                        os.replace(tmp_name, target)
                    finally:
                        if os.path.exists(tmp_name):
                            try:
                                os.remove(tmp_name)
                            except OSError:
                                pass
            except OSError:
                pass
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return target

    def read_jsonl(self, relative: str | Path, tail_lines: int | None = None) -> list[dict[str, Any]]:
        """Read a JSONL file. ``tail_lines`` keeps only the newest N records in memory."""
        target = self.root / relative
        if not target.exists():
            return []
        rows: list[dict[str, Any]] = []
        buffer: deque[str] = deque(maxlen=max(1, int(tail_lines))) if tail_lines else deque()
        try:
            with target.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    if tail_lines:
                        buffer.append(line)
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict):
                        rows.append(item)
        except OSError:
            return []
        if tail_lines:
            for raw in buffer:
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    rows.append(item)
        return rows

    def write_jsonl(self, relative: str | Path, rows: list[dict[str, Any]]) -> Path:
        target = self.path(relative)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
        return target
