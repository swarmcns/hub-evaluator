# SPDX-License-Identifier: Apache-2.0
"""Immutable author-slot path validator for Code-a-Bot tournament PRs.

Enforces the ``author_slot_dir`` boundary for ``bots/u<github_user_id>/``:
  - 100% of changed files live strictly inside ``bots/u<expected_user_id>/``.
  - Lowercase ASCII path segments only; zero dotfiles, ``..``, spaces, or backslashes.
  - File mode strictly ``100644`` (rejects symlinks ``120000``, submodules ``160000``,
    executables ``100755``, or any non-regular mode).
  - Protected directories (``par_bots/``, ``.github/``, ``cns/``, ``evaluator/``,
    ``holdout/``, ``runners/``, ``fixtures/``, ``viewer/``) are always rejected.
  - Bounded count (``1 <= files <= 15``) and total size (``<= 256 KiB``).
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_SLOT_FILES: int = 15
MAX_SLOT_BYTES: int = 256 * 1024  # 256 KiB
ALLOWED_GIT_MODE: str = "100644"

PROTECTED_PREFIXES: tuple[str, ...] = (
    "par_bots/",
    ".github/",
    "cns/",
    "evaluator/",
    "holdout/",
    "runners/",
    "fixtures/",
    "viewer/",
)

_LOWER_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_USER_ID_RE = re.compile(r"^[1-9][0-9]{0,18}$")
_SLOT_PREFIX_RE = re.compile(r"^bots/u([1-9][0-9]{0,18})/(.*)$")


@dataclass(frozen=True)
class SlotEntry:
    """Single file entry submitted inside an author slot PR."""

    path: str
    mode: str = ALLOWED_GIT_MODE
    size_bytes: int = 0


@dataclass(frozen=True)
class SlotValidationResult:
    """Structured result from author-slot validation."""

    ok: bool
    slot_prefix: str
    file_count: int
    total_bytes: int
    errors: tuple[str, ...]


def _normalize_expected_user_id(github_user_id: int | str) -> tuple[str | None, str | None]:
    if isinstance(github_user_id, bool):
        return None, "github_user_id must be a positive integer"
    raw = str(github_user_id).strip()
    if not _USER_ID_RE.fullmatch(raw):
        return None, f"Invalid github_user_id {github_user_id!r}; expected positive integer"
    return raw, None


def _check_raw_path_hygiene(raw_path: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(raw_path, str) or not raw_path:
        return ["Path must be a non-empty string"]
    if "\x00" in raw_path or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        errs.append(f"Control characters forbidden in path: {raw_path!r}")
    if "\\" in raw_path:
        errs.append(f"Backslashes forbidden in path: {raw_path!r}")
    if raw_path.startswith("/") or raw_path.endswith("/"):
        errs.append(f"Leading or trailing slash forbidden in path: {raw_path!r}")
    if "//" in raw_path:
        errs.append(f"Empty path segment forbidden in path: {raw_path!r}")
    if raw_path != raw_path.lower():
        errs.append(f"Uppercase characters forbidden in path: {raw_path!r}")
    try:
        raw_path.encode("ascii")
    except UnicodeEncodeError:
        errs.append(f"Non-ASCII characters forbidden in path: {raw_path!r}")

    segments = raw_path.split("/")
    for seg in segments:
        if seg in ("", ".", ".."):
            errs.append(f"Relative traversal segment {seg!r} forbidden in path: {raw_path!r}")
            continue
        if seg.startswith("."):
            errs.append(f"Dotfile or hidden directory {seg!r} forbidden in path: {raw_path!r}")
            continue
        if not _LOWER_SEGMENT_RE.fullmatch(seg):
            errs.append(
                f"Invalid path segment {seg!r} (expected lowercase ASCII [a-z0-9._-]) in {raw_path!r}"
            )
    return errs


def validate_slot_changes(
    entries: Sequence[SlotEntry],
    github_user_id: int | str,
    *,
    slot_root: str = "bots/u",
    max_files: int = MAX_SLOT_FILES,
    max_bytes: int = MAX_SLOT_BYTES,
    require_non_empty: bool = True,
) -> SlotValidationResult:
    """Validate a PR's changed entries strictly against ``bots/u<github_user_id>/``."""
    uid_str, uid_err = _normalize_expected_user_id(github_user_id)
    if uid_err or uid_str is None:
        return SlotValidationResult(
            ok=False,
            slot_prefix="",
            file_count=len(entries),
            total_bytes=0,
            errors=(uid_err or "Invalid github_user_id",),
        )

    expected_prefix = f"{slot_root}{uid_str}/"
    errors: list[str] = []
    seen_paths: set[str] = set()
    total_bytes = 0

    if require_non_empty and len(entries) == 0:
        errors.append(f"PR must include at least 1 file inside {expected_prefix}")
    if len(entries) > max_files:
        errors.append(f"Too many files in slot PR: {len(entries)} > max {max_files}")

    for entry in entries:
        raw_path = entry.path
        hygiene_errs = _check_raw_path_hygiene(raw_path)
        errors.extend(hygiene_errs)

        low_path = raw_path.lower()
        for protected in PROTECTED_PREFIXES:
            if low_path.startswith(protected) or f"/{protected}" in low_path:
                errors.append(f"Protected path modified: {raw_path!r}")
                break

        if not raw_path.startswith(expected_prefix):
            m = _SLOT_PREFIX_RE.fullmatch(raw_path)
            if slot_root == "bots/u" and m and m.group(1) != uid_str:
                errors.append(
                    f"Cross-user slot modification forbidden: {raw_path!r} "
                    f"(expected {expected_prefix})"
                )
            else:
                errors.append(
                    f"Path outside immutable author slot {expected_prefix}: {raw_path!r}"
                )
        else:
            rel_tail = raw_path[len(expected_prefix) :]
            if not rel_tail:
                errors.append(f"Empty filename inside {expected_prefix}: {raw_path!r}")

        if raw_path in seen_paths:
            errors.append(f"Duplicate path in slot PR: {raw_path!r}")
        seen_paths.add(raw_path)

        if entry.mode != ALLOWED_GIT_MODE:
            if entry.mode == "120000":
                errors.append(f"Symlink mode 120000 forbidden: {raw_path!r}")
            elif entry.mode == "160000":
                errors.append(f"Submodule mode 160000 forbidden: {raw_path!r}")
            else:
                errors.append(
                    f"Invalid file mode {entry.mode!r} (only {ALLOWED_GIT_MODE} allowed): {raw_path!r}"
                )

        if isinstance(entry.size_bytes, bool) or not isinstance(entry.size_bytes, int) or entry.size_bytes < 0:
            errors.append(f"Invalid size_bytes {entry.size_bytes!r} for {raw_path!r}")
        else:
            total_bytes += entry.size_bytes

    if total_bytes > max_bytes:
        errors.append(f"Slot total size exceeds limit: {total_bytes} > {max_bytes} bytes")

    deduped = tuple(dict.fromkeys(errors))
    return SlotValidationResult(
        ok=len(deduped) == 0,
        slot_prefix=expected_prefix,
        file_count=len(entries),
        total_bytes=total_bytes,
        errors=deduped,
    )


def validate_git_diff_entries(
    raw_items: Iterable[tuple[str, str, int]],
    github_user_id: int | str,
    *,
    max_files: int = MAX_SLOT_FILES,
    max_bytes: int = MAX_SLOT_BYTES,
) -> SlotValidationResult:
    """Validate ``(path, git_mode, size_bytes)`` tuples extracted from git diff/tree."""
    entries = [SlotEntry(path=p, mode=m, size_bytes=s) for (p, m, s) in raw_items]
    return validate_slot_changes(
        entries,
        github_user_id,
        max_files=max_files,
        max_bytes=max_bytes,
    )


def validate_slot_directory(
    repo_root: Path | str,
    github_user_id: int | str,
    *,
    slot_rel_prefix: str = "bots/u",
    max_files: int = MAX_SLOT_FILES,
    max_bytes: int = MAX_SLOT_BYTES,
) -> SlotValidationResult:
    """Inspect an on-disk ``bots/u<github_user_id>/`` directory for slot compliance.

    Follows zero symlinks and rejects any symlink, FIFO, device, or non-regular entry.
    """
    uid_str, uid_err = _normalize_expected_user_id(github_user_id)
    if uid_err or uid_str is None:
        return SlotValidationResult(
            ok=False,
            slot_prefix="",
            file_count=0,
            total_bytes=0,
            errors=(uid_err or "Invalid github_user_id",),
        )

    root = Path(repo_root).resolve()
    slot_rel = f"{slot_rel_prefix}{uid_str}"
    slot_dir = root / slot_rel
    if not slot_dir.exists() and not slot_dir.is_symlink():
        return SlotValidationResult(
            ok=False,
            slot_prefix=f"{slot_rel}/",
            file_count=0,
            total_bytes=0,
            errors=(f"Author slot directory missing: {slot_rel}/",),
        )
    if slot_dir.is_symlink() or not slot_dir.is_dir():
        return SlotValidationResult(
            ok=False,
            slot_prefix=f"{slot_rel}/",
            file_count=0,
            total_bytes=0,
            errors=(f"Author slot path must be a real directory (not a symlink): {slot_rel}/",),
        )

    resolved_slot = slot_dir.resolve()
    if not resolved_slot.is_relative_to(root):
        return SlotValidationResult(
            ok=False,
            slot_prefix=f"{slot_rel}/",
            file_count=0,
            total_bytes=0,
            errors=(f"Author slot directory escapes repository root: {slot_rel}/",),
        )

    entries: list[SlotEntry] = []
    fs_errors: list[str] = []

    for dirpath, dirnames, filenames in os.walk(slot_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current = Path(dirpath)
        for dname in list(dirnames):
            dp = current / dname
            rel_d = dp.relative_to(root).as_posix()
            if dp.is_symlink():
                fs_errors.append(f"Symlink directory forbidden: {rel_d}")
                dirnames.remove(dname)
            elif dname.startswith("."):
                fs_errors.append(f"Hidden directory forbidden: {rel_d}")
        for fname in filenames:
            fp = current / fname
            rel_p = fp.relative_to(root).as_posix()
            lst = os.lstat(fp)
            if stat.S_ISLNK(lst.st_mode):
                entries.append(SlotEntry(path=rel_p, mode="120000", size_bytes=0))
            elif stat.S_ISDIR(lst.st_mode):
                entries.append(SlotEntry(path=rel_p, mode="160000", size_bytes=0))
            elif stat.S_ISREG(lst.st_mode):
                mode_str = "100755" if (lst.st_mode & 0o111) else ALLOWED_GIT_MODE
                entries.append(SlotEntry(path=rel_p, mode=mode_str, size_bytes=lst.st_size))
            else:
                entries.append(SlotEntry(path=rel_p, mode="000000", size_bytes=0))

    res = validate_slot_changes(
        entries,
        github_user_id,
        slot_root=slot_rel_prefix,
        max_files=max_files,
        max_bytes=max_bytes,
    )
    if not fs_errors:
        return res
    combined = tuple(dict.fromkeys(list(fs_errors) + list(res.errors)))
    return SlotValidationResult(
        ok=False,
        slot_prefix=res.slot_prefix,
        file_count=res.file_count,
        total_bytes=res.total_bytes,
        errors=combined,
    )
