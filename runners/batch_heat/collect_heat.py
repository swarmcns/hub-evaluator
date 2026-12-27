#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect validated per-PR evaluation JSONs into a canonical Tier-1 batch heat manifest.

Pure Python 3.9+ standard library only (zero external dependencies).
Scans a directory for per-PR evaluation JSON files, rejects symlinks, rejects
``fast_gate`` or ``ranked_eligible: false`` artifacts, validates the required
ranked submission fields, builds and verifies the deterministic Merkle envelope
via ``runners.batch_heat.manifest``, writes ``batch-heat-manifest.json``, and
optionally emits GitHub Actions outputs (``merkle_root``, ``manifest_sha256``,
``entry_count``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Support direct script execution (e.g. python3 _hub_evaluator/runners/batch_heat/collect_heat.py)
if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.batch_heat.manifest import (  # noqa: E402
    MAX_HEAT_BATCH_SIZE,
    MIN_HEAT_BATCH_SIZE,
    BatchHeatEntry,
    BatchHeatError,
    build_batch_heat_envelope,
    verify_batch_heat_envelope,
)

MAX_INPUT_FILE_BYTES: int = 2 * 1024 * 1024
REQUIRED_EVAL_FIELDS: tuple[str, ...] = (
    "pr_number",
    "commit_sha",
    "author_github_id",
    "submission_id",
    "eval_sha256",
    "metric_value",
    "passed",
    "weight_class",
)


def _reject_non_ranked_flags(doc: Mapping[str, Any], label: str) -> None:
    """Fail closed if ``fast_gate`` or ``ranked_eligible: false`` appears in ``doc``."""
    eval_mode = doc.get("eval_mode")
    if eval_mode is not None:
        if not isinstance(eval_mode, str) or eval_mode.strip() != "full_bracket":
            raise BatchHeatError(
                f"{label}: ranked batch heat requires eval_mode='full_bracket', got {eval_mode!r}"
            )
    if "ranked_eligible" in doc:
        ranked = doc["ranked_eligible"]
        if not isinstance(ranked, bool) or ranked is False:
            raise BatchHeatError(
                f"{label}: refusing non-ranked artifact (ranked_eligible={ranked!r})"
            )

    summary = doc.get("tournament_summary")
    if isinstance(summary, Mapping):
        s_mode = summary.get("eval_mode")
        if s_mode is not None and (not isinstance(s_mode, str) or s_mode.strip() != "full_bracket"):
            raise BatchHeatError(
                f"{label}: tournament_summary.eval_mode must be 'full_bracket', got {s_mode!r}"
            )
        if "ranked_eligible" in summary:
            s_ranked = summary["ranked_eligible"]
            if not isinstance(s_ranked, bool) or s_ranked is False:
                raise BatchHeatError(
                    f"{label}: refusing non-ranked tournament_summary (ranked_eligible={s_ranked!r})"
                )


def _extract_entry_from_eval_json(doc: Any, label: str) -> dict[str, Any]:
    """Validate and project a single per-PR eval JSON object to a canonical entry dict."""
    if not isinstance(doc, Mapping):
        raise BatchHeatError(f"{label}: eval artifact must be a JSON object")

    _reject_non_ranked_flags(doc, label)

    missing = [field for field in REQUIRED_EVAL_FIELDS if field not in doc]
    if missing:
        raise BatchHeatError(f"{label}: missing required field(s): {missing}")

    raw_mode = doc.get("eval_mode", "full_bracket")
    if not isinstance(raw_mode, str) or raw_mode.strip() != "full_bracket":
        raise BatchHeatError(
            f"{label}: ranked batch heat requires eval_mode='full_bracket', got {raw_mode!r}"
        )

    candidate: dict[str, Any] = {
        "pr_number": doc["pr_number"],
        "commit_sha": doc["commit_sha"],
        "author_github_id": doc["author_github_id"],
        "submission_id": doc["submission_id"],
        "eval_sha256": doc["eval_sha256"],
        "metric_value": doc["metric_value"],
        "passed": doc["passed"],
        "weight_class": doc["weight_class"],
        "eval_mode": raw_mode.strip(),
        "replay_sha256": doc.get("replay_sha256"),
    }
    try:
        entry = BatchHeatEntry.from_mapping(candidate)
    except BatchHeatError as exc:
        raise BatchHeatError(f"{label}: {exc}") from exc
    return entry.to_dict()


def _discover_json_files(input_dir: Path, *, pattern: str = "*.json") -> list[Path]:
    """Walk ``input_dir`` without following symlinks and reject any symlink encountered."""
    if not input_dir.exists():
        raise BatchHeatError(f"Input directory does not exist: {input_dir}")
    if input_dir.is_symlink():
        raise BatchHeatError(f"Input directory must not be a symlink: {input_dir}")
    if not input_dir.is_dir():
        raise BatchHeatError(f"Input path is not a directory: {input_dir}")

    matched: list[Path] = []
    root_resolved = input_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(str(input_dir), topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current = Path(dirpath)
        for dname in dirnames:
            dpath = current / dname
            if dpath.is_symlink():
                raise BatchHeatError(f"Symlinked subdirectory forbidden in input dir: {dpath}")
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink():
                raise BatchHeatError(f"Symlinked file forbidden in input dir: {fpath}")
            if not fpath.is_file():
                raise BatchHeatError(f"Non-regular file forbidden in input dir: {fpath}")
            resolved = fpath.resolve()
            try:
                resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise BatchHeatError(f"File escapes input directory: {fpath}") from exc
            if fpath.match(pattern):
                matched.append(fpath)

    matched.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return matched


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise BatchHeatError(f"{label}: file missing or symlinked")
    size = path.stat().st_size
    if size > MAX_INPUT_FILE_BYTES:
        raise BatchHeatError(
            f"{label}: file size {size} exceeds cap of {MAX_INPUT_FILE_BYTES} bytes"
        )
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BatchHeatError(f"{label}: unreadable UTF-8 file: {exc}") from exc
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BatchHeatError(f"{label}: invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise BatchHeatError(f"{label}: top-level JSON must be an object")
    return doc


def collect_batch_heat(
    *,
    input_dir: Path,
    swarm_slug: str,
    heat_id: str,
    epoch_pack_id: str,
    min_batch_size: int = MIN_HEAT_BATCH_SIZE,
    max_batch_size: int = MAX_HEAT_BATCH_SIZE,
    pattern: str = "*.json",
) -> dict[str, Any]:
    """Collect validated per-PR eval JSONs from ``input_dir`` and return verified envelope."""
    files = _discover_json_files(input_dir, pattern=pattern)
    if not files:
        raise BatchHeatError(f"No evaluation JSON files matching {pattern!r} found in {input_dir}")

    entries: list[dict[str, Any]] = []
    for path in files:
        label = path.relative_to(input_dir).as_posix()
        doc = _load_json_object(path, label)
        entries.append(_extract_entry_from_eval_json(doc, label))

    envelope = build_batch_heat_envelope(
        swarm_slug=swarm_slug,
        heat_id=heat_id,
        epoch_pack_id=epoch_pack_id,
        entries=entries,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
    )
    ok, errors = verify_batch_heat_envelope(envelope)
    if not ok:
        raise BatchHeatError(f"Envelope self-verification failed: {'; '.join(errors)}")
    return envelope


def write_github_outputs(output_path: Path, outputs: Mapping[str, str | int]) -> None:
    """Append validated single-line key=value outputs to a GitHub Actions output file."""
    lines: list[str] = []
    for key, val in outputs.items():
        val_str = str(val)
        if "\n" in val_str or "\r" in val_str or "\x00" in val_str:
            raise BatchHeatError(f"GitHub output value for {key!r} contains forbidden newline/NUL")
        lines.append(f"{key}={val_str}\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect validated per-PR eval JSONs into a canonical batch-heat-manifest.json"
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing per-PR eval JSON files")
    parser.add_argument("--swarm-slug", required=True, help="Canonical swarm slug (owner/repo)")
    parser.add_argument("--heat-id", required=True, help="Unique batch heat identifier")
    parser.add_argument("--epoch-pack", required=True, help="Epoch seed pack ID (e.g. E01)")
    parser.add_argument(
        "--out",
        default="batch-heat-manifest.json",
        help="Output manifest path (default: batch-heat-manifest.json)",
    )
    parser.add_argument(
        "--min-batch-size",
        type=int,
        default=MIN_HEAT_BATCH_SIZE,
        help=f"Minimum entries required (default: {MIN_HEAT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=MAX_HEAT_BATCH_SIZE,
        help=f"Maximum entries allowed (default: {MAX_HEAT_BATCH_SIZE}, cap: {MAX_HEAT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--pattern",
        default="*.json",
        help="Filename glob pattern to match inside --input-dir (default: *.json)",
    )
    parser.add_argument(
        "--github-output",
        default="",
        help="Optional GitHub Actions output file path (defaults to $GITHUB_OUTPUT if set)",
    )
    args = parser.parse_args(argv)

    try:
        envelope = collect_batch_heat(
            input_dir=Path(args.input_dir),
            swarm_slug=args.swarm_slug,
            heat_id=args.heat_id,
            epoch_pack_id=args.epoch_pack,
            min_batch_size=args.min_batch_size,
            max_batch_size=args.max_batch_size,
            pattern=args.pattern,
        )
        out_path = Path(args.out)
        if out_path.exists() and out_path.is_symlink():
            raise BatchHeatError(f"Output path must not be a symlink: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        gh_out_raw = str(args.github_output or os.environ.get("GITHUB_OUTPUT") or "").strip()
        if gh_out_raw:
            write_github_outputs(
                Path(gh_out_raw),
                {
                    "merkle_root": envelope["merkle_root"],
                    "manifest_sha256": envelope["manifest_sha256"],
                    "entry_count": envelope["entry_count"],
                },
            )
    except BatchHeatError as exc:
        print(f"BATCH_HEAT_COLLECT_ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"batch_heat_collected=true "
        f"heat_id={envelope['heat_id']} "
        f"entry_count={envelope['entry_count']} "
        f"merkle_root={envelope['merkle_root']} "
        f"manifest_sha256={envelope['manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
