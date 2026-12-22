"""Path containment and safe identifier validation utilities for RACHIS."""

from __future__ import annotations

import re
from pathlib import Path

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_safe_id(raw_id: str, label: str = "id") -> str:
    """Validate an identifier before using it as a filesystem path component.

    Rejects non-strings, empty strings, path separators, drive colons, null bytes,
    parent traversal (``..``), and anything outside ``[A-Za-z0-9][A-Za-z0-9_.-]{0,127}``.
    """
    if not isinstance(raw_id, str):
        raise ValueError(f"Invalid {label}: expected str, got {type(raw_id).__name__}.")
    if not raw_id:
        raise ValueError(f"Invalid {label}: must be non-empty.")
    if "\x00" in raw_id:
        raise ValueError(f"Invalid {label}: null byte not allowed.")
    if ".." in raw_id:
        raise ValueError(f"Invalid {label}: path traversal '..' not allowed.")
    if "/" in raw_id or "\\" in raw_id or ":" in raw_id:
        raise ValueError(f"Invalid {label}: path separators or drive colons not allowed.")
    if not SAFE_ID_RE.match(raw_id):
        raise ValueError(
            f"Invalid {label} {raw_id!r}: must match {SAFE_ID_RE.pattern}."
        )
    return raw_id


def safe_child_path(base_dir: Path, *parts: str) -> Path:
    """Join relative path components under ``base_dir`` and enforce containment.

    Raises ``ValueError`` if any component is unsafe or if the resolved target
    escapes ``base_dir``.
    """
    if not parts:
        raise ValueError("At least one relative path component is required.")

    base_resolved = Path(base_dir).resolve()
    cleaned_parts: list[str] = []
    for part in parts:
        if not isinstance(part, str) or not part:
            raise ValueError(f"Invalid path component: {part!r}.")
        if "\x00" in part:
            raise ValueError("Invalid path component: null byte not allowed.")
        if "/" in part or "\\" in part or ":" in part:
            raise ValueError(f"Invalid path component {part!r}: separators/colons not allowed.")
        if part in (".", "..") or ".." in part:
            raise ValueError(f"Invalid path component {part!r}: traversal not allowed.")
        p = Path(part)
        if p.is_absolute() or p.anchor:
            raise ValueError(f"Invalid path component {part!r}: absolute paths not allowed.")
        cleaned_parts.append(part)

    candidate = base_resolved.joinpath(*cleaned_parts).resolve()
    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise ValueError(
            f"Resolved path {candidate} escapes base directory {base_resolved}."
        )
    return candidate
