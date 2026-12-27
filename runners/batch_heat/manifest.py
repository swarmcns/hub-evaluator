#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-1 batched PR heat manifest and Merkle envelope builder.

Pure Python 3.9+ standard library only (zero external dependencies).
Prepares deterministic, tamper-evident attestation envelopes for
``POST /api/v1/attestations/batch``.

Merkle Construction (second-preimage resistant):
  - Leaf hash:     ``SHA-256(0x00 || canonical_leaf_json_bytes)``
  - Internal node: ``SHA-256(0x01 || left_digest_32b || right_digest_32b)``
  - Odd-node rule: **promotion (no self-duplication)**. When a level contains
    an odd number of nodes, the trailing unpaired node is promoted unchanged
    to the next level. This prevents duplicate-tail root collisions (e.g.,
    ``[A, B, C]`` never collides with ``[A, B, C, C]``).
  - Leaf order:    Entries are strictly sorted by
    ``(pr_number, commit_sha, submission_id)``. Duplicate
    ``(pr_number, commit_sha)`` pairs are rejected.
  - Batch bounds:  ``MIN_HEAT_BATCH_SIZE (1) <= entry_count <= MAX_HEAT_BATCH_SIZE (64)``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION: int = 1
BATCH_HEAT_KIND: str = "batch_heat_attestation"
MIN_HEAT_BATCH_SIZE: int = 1
MAX_HEAT_BATCH_SIZE: int = 64
LEAF_DOMAIN_PREFIX: bytes = b"\x00"
NODE_DOMAIN_PREFIX: bytes = b"\x01"
VALID_EVAL_MODES: frozenset[str] = frozenset({"fast_gate", "full_bracket"})
VALID_WEIGHT_CLASSES: frozenset[str] = frozenset(
    {"open", "efficiency", "local_open_weight", "bot_bracket"}
)

_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_SWARM_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_ENTRY_KEYS: tuple[str, ...] = (
    "pr_number",
    "commit_sha",
    "author_github_id",
    "submission_id",
    "eval_sha256",
    "metric_value",
    "passed",
    "weight_class",
    "eval_mode",
    "replay_sha256",
)
_REQUIRED_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "kind",
        "swarm_slug",
        "heat_id",
        "epoch_pack_id",
        "merkle_root",
        "manifest_sha256",
        "entry_count",
        "entries",
        "proofs",
    }
)


class BatchHeatError(ValueError):
    """Raised when a batch heat entry, manifest, or Merkle proof is invalid."""


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise BatchHeatError(f"{field_name} must be a positive integer")
    return int(value)


def _require_hex(value: Any, field_name: str, pattern: re.Pattern[str], length: int) -> str:
    if not isinstance(value, str):
        raise BatchHeatError(f"{field_name} must be a {length}-char lowercase hex string")
    norm = value.strip().lower()
    if not pattern.fullmatch(norm):
        raise BatchHeatError(f"{field_name} must be a {length}-char lowercase hex string")
    return norm


def _require_token(value: Any, field_name: str, max_len: int = 128) -> str:
    if not isinstance(value, str):
        raise BatchHeatError(f"{field_name} must be a non-empty string")
    norm = value.strip()
    if not norm or len(norm) > max_len or not _SAFE_TOKEN_RE.fullmatch(norm):
        raise BatchHeatError(f"{field_name} contains invalid characters or exceeds {max_len} chars")
    return norm


def _require_swarm_slug(value: Any) -> str:
    if not isinstance(value, str):
        raise BatchHeatError("swarm_slug must be a non-empty string")
    norm = value.strip()
    if not norm or len(norm) > 128 or ".." in norm or not _SWARM_SLUG_RE.fullmatch(norm):
        raise BatchHeatError("swarm_slug must match owner/repo without '..' or invalid characters")
    return norm


_MAX_SAFE_INTEGER: int = 9007199254740991  # (1 << 53) - 1, ES2015 Number.MAX_SAFE_INTEGER


def _require_finite_metric(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchHeatError("metric_value must be a finite int or float")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BatchHeatError("metric_value must be finite (no NaN/Inf)")
        if value == 0.0:
            return 0
        if value.is_integer() and abs(value) <= _MAX_SAFE_INTEGER:
            return int(value)
    return value


def _format_jcs_float(value: float) -> str:
    """Format a finite IEEE-754 float identically to ES2015 Number::toString (RFC 8785)."""
    if not math.isfinite(value):
        raise BatchHeatError("metric_value must be finite (no NaN/Inf)")
    if value == 0.0:
        return "0"
    sign = "-" if value < 0 else ""
    s = repr(abs(value))
    if "e" in s or "E" in s:
        mantissa, exp_str = s.lower().split("e", 1)
        exp = int(exp_str)
    else:
        mantissa = s
        exp = 0

    if "." in mantissa:
        int_part, frac_part = mantissa.split(".", 1)
    else:
        int_part, frac_part = mantissa, ""

    digits = int_part + frac_part
    n = exp + len(int_part)

    # Strip leading zeros (adjust decimal position n) and trailing zeros.
    stripped_lead = digits.lstrip("0")
    n -= len(digits) - len(stripped_lead)
    digits = stripped_lead.rstrip("0")
    if not digits:
        return "0"

    k = len(digits)
    if k <= n <= 21:
        return f"{sign}{digits}{'0' * (n - k)}"
    if 0 < n <= 21:
        return f"{sign}{digits[:n]}.{digits[n:]}"
    if -6 < n <= 0:
        return f"{sign}0.{'0' * (-n)}{digits}"

    exponent = n - 1
    exp_sign = "+" if exponent >= 0 else ""
    if k == 1:
        return f"{sign}{digits}e{exp_sign}{exponent}"
    return f"{sign}{digits[0]}.{digits[1:]}e{exp_sign}{exponent}"


def _encode_jcs_value(obj: Any) -> str:
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        if abs(obj) > _MAX_SAFE_INTEGER:
            return _format_jcs_float(float(obj))
        return str(obj)
    if isinstance(obj, float):
        return _format_jcs_float(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=True)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_encode_jcs_value(item) for item in obj) + "]"
    if isinstance(obj, Mapping):
        parts: list[str] = []
        for k, v in sorted(obj.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                raise BatchHeatError(f"canonical JSON keys must be strings, got {type(k).__name__}")
            parts.append(f"{json.dumps(k, ensure_ascii=True)}:{_encode_jcs_value(v)}")
        return "{" + ",".join(parts) + "}"
    raise BatchHeatError(f"Unsupported type for canonical JSON: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` deterministically as compact RFC 8785 / ES2015 UTF-8/ASCII JSON bytes."""
    return _encode_jcs_value(obj).encode("utf-8")


@dataclass(frozen=True)
class BatchHeatEntry:
    """Canonical validated submission entry inside a batched PR heat envelope."""

    pr_number: int
    commit_sha: str
    author_github_id: int
    submission_id: str
    eval_sha256: str
    metric_value: int | float
    passed: bool
    weight_class: str
    eval_mode: str
    replay_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pr_number", _require_positive_int(self.pr_number, "pr_number"))
        object.__setattr__(self, "commit_sha", _require_hex(self.commit_sha, "commit_sha", _SHA1_HEX_RE, 40))
        object.__setattr__(
            self,
            "author_github_id",
            _require_positive_int(self.author_github_id, "author_github_id"),
        )
        object.__setattr__(self, "submission_id", _require_token(self.submission_id, "submission_id", 128))
        object.__setattr__(
            self,
            "eval_sha256",
            _require_hex(self.eval_sha256, "eval_sha256", _SHA256_HEX_RE, 64),
        )
        object.__setattr__(self, "metric_value", _require_finite_metric(self.metric_value))
        if not isinstance(self.passed, bool):
            raise BatchHeatError("passed must be a boolean")
        wc = _require_token(self.weight_class, "weight_class", 64)
        if wc not in VALID_WEIGHT_CLASSES:
            raise BatchHeatError(
                f"weight_class must be one of {sorted(VALID_WEIGHT_CLASSES)}, got {wc!r}"
            )
        object.__setattr__(self, "weight_class", wc)
        if not isinstance(self.eval_mode, str) or self.eval_mode.strip() not in VALID_EVAL_MODES:
            raise BatchHeatError(
                f"eval_mode must be one of {sorted(VALID_EVAL_MODES)}, got {self.eval_mode!r}"
            )
        object.__setattr__(self, "eval_mode", self.eval_mode.strip())

        if self.replay_sha256 is None or (isinstance(self.replay_sha256, str) and not self.replay_sha256.strip()):
            object.__setattr__(self, "replay_sha256", None)
        else:
            object.__setattr__(
                self,
                "replay_sha256",
                _require_hex(self.replay_sha256, "replay_sha256", _SHA256_HEX_RE, 64),
            )

    def sort_key(self) -> tuple[int, str, str]:
        return (self.pr_number, self.commit_sha, self.submission_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pr_number": self.pr_number,
            "commit_sha": self.commit_sha,
            "author_github_id": self.author_github_id,
            "submission_id": self.submission_id,
            "eval_sha256": self.eval_sha256,
            "metric_value": self.metric_value,
            "passed": self.passed,
            "weight_class": self.weight_class,
            "eval_mode": self.eval_mode,
            "replay_sha256": self.replay_sha256,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> BatchHeatEntry:
        if not isinstance(raw, Mapping):
            raise BatchHeatError("entry must be a JSON object")
        extra = set(raw.keys()) - set(_ENTRY_KEYS)
        if extra:
            raise BatchHeatError(f"entry contains unexpected keys: {sorted(extra)}")
        required = set(_ENTRY_KEYS) - {"replay_sha256"}
        missing = required - set(raw.keys())
        if missing:
            raise BatchHeatError(f"entry is missing required keys: {sorted(missing)}")
        return cls(
            pr_number=raw["pr_number"],
            commit_sha=raw["commit_sha"],
            author_github_id=raw["author_github_id"],
            submission_id=raw["submission_id"],
            eval_sha256=raw["eval_sha256"],
            metric_value=raw["metric_value"],
            passed=raw["passed"],
            weight_class=raw["weight_class"],
            eval_mode=raw["eval_mode"],
            replay_sha256=raw.get("replay_sha256"),
        )


def hash_leaf(leaf_payload: Mapping[str, Any] | BatchHeatEntry) -> str:
    """Compute domain-separated leaf digest ``SHA-256(0x00 || canonical_leaf_json)``."""
    data = leaf_payload.to_dict() if isinstance(leaf_payload, BatchHeatEntry) else dict(leaf_payload)
    return hashlib.sha256(LEAF_DOMAIN_PREFIX + canonical_json_bytes(data)).hexdigest()


def hash_node(left_hex: str, right_hex: str) -> str:
    """Compute domain-separated internal node digest ``SHA-256(0x01 || left || right)``."""
    left_norm = _require_hex(left_hex, "left_hash", _SHA256_HEX_RE, 64)
    right_norm = _require_hex(right_hex, "right_hash", _SHA256_HEX_RE, 64)
    return hashlib.sha256(
        NODE_DOMAIN_PREFIX + bytes.fromhex(left_norm) + bytes.fromhex(right_norm)
    ).hexdigest()


def compute_merkle_tree(
    leaf_hashes: Sequence[str],
) -> tuple[str, list[list[dict[str, str]]]]:
    """Build a binary Merkle tree with odd-node promotion (no self-duplication).

    Returns ``(merkle_root_hex, proofs)`` where ``proofs[i]`` is the ordered list
    of sibling steps ``{"position": "left"|"right", "hash": "<64-hex>"}`` needed
    to prove inclusion of ``leaf_hashes[i]`` in ``merkle_root_hex``.
    """
    if not leaf_hashes:
        raise BatchHeatError("Cannot build Merkle tree from empty leaf list")
    level = [_require_hex(h, f"leaf_hashes[{idx}]", _SHA256_HEX_RE, 64) for idx, h in enumerate(leaf_hashes)]
    proofs: list[list[dict[str, str]]] = [[] for _ in range(len(level))]

    # Track which original leaf indices belong to each node at the current level.
    groups: list[list[int]] = [[i] for i in range(len(level))]
    while len(level) > 1:
        next_level: list[str] = []
        next_groups: list[list[int]] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                left_h = level[i]
                right_h = level[i + 1]
                for leaf_idx in groups[i]:
                    proofs[leaf_idx].append({"position": "right", "hash": right_h})
                for leaf_idx in groups[i + 1]:
                    proofs[leaf_idx].append({"position": "left", "hash": left_h})
                next_level.append(hash_node(left_h, right_h))
                next_groups.append(groups[i] + groups[i + 1])
            else:
                # Odd trailing node promoted unchanged (prevents [A,B,C] vs [A,B,C,C] collision).
                next_level.append(level[i])
                next_groups.append(groups[i])
        level = next_level
        groups = next_groups

    return level[0], proofs


def verify_merkle_proof(
    leaf_hash_hex: str,
    proof: Sequence[Mapping[str, Any]],
    expected_root_hex: str,
) -> bool:
    """Verify a domain-separated Merkle inclusion proof in constant time."""
    try:
        current = _require_hex(leaf_hash_hex, "leaf_hash_hex", _SHA256_HEX_RE, 64)
        expected = _require_hex(expected_root_hex, "expected_root_hex", _SHA256_HEX_RE, 64)
    except BatchHeatError:
        return False

    if not isinstance(proof, Sequence) or isinstance(proof, (str, bytes)):
        return False

    for step in proof:
        if not isinstance(step, Mapping) or set(step.keys()) != {"position", "hash"}:
            return False
        position = step.get("position")
        sibling = step.get("hash")
        if position not in ("left", "right"):
            return False
        try:
            sibling_norm = _require_hex(sibling, "sibling_hash", _SHA256_HEX_RE, 64)
        except BatchHeatError:
            return False
        if position == "left":
            current = hash_node(sibling_norm, current)
        else:
            current = hash_node(current, sibling_norm)

    return hmac.compare_digest(current, expected)


def _normalize_and_validate_entries(
    entries: Sequence[BatchHeatEntry | Mapping[str, Any]],
    *,
    min_batch_size: int = MIN_HEAT_BATCH_SIZE,
    max_batch_size: int = MAX_HEAT_BATCH_SIZE,
) -> list[BatchHeatEntry]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise BatchHeatError("entries must be a sequence")
    if min_batch_size < MIN_HEAT_BATCH_SIZE or max_batch_size > MAX_HEAT_BATCH_SIZE or min_batch_size > max_batch_size:
        raise BatchHeatError(
            f"batch size bounds must satisfy {MIN_HEAT_BATCH_SIZE} <= min <= max <= {MAX_HEAT_BATCH_SIZE}"
        )
    count = len(entries)
    if count < min_batch_size or count > max_batch_size:
        raise BatchHeatError(
            f"entry count {count} outside allowed bounds [{min_batch_size}, {max_batch_size}]"
        )

    normalized: list[BatchHeatEntry] = []
    seen_pr_commit: set[tuple[int, str]] = set()
    seen_submission_ids: set[str] = set()
    for raw in entries:
        entry = raw if isinstance(raw, BatchHeatEntry) else BatchHeatEntry.from_mapping(raw)
        if entry.eval_mode != "full_bracket":
            raise BatchHeatError(
                f"batch heat envelopes require eval_mode='full_bracket', got {entry.eval_mode!r}"
            )
        dedupe_key = (entry.pr_number, entry.commit_sha)
        if dedupe_key in seen_pr_commit:
            raise BatchHeatError(
                f"duplicate (pr_number, commit_sha) entry: ({entry.pr_number}, {entry.commit_sha})"
            )
        if entry.submission_id in seen_submission_ids:
            raise BatchHeatError(f"duplicate submission_id entry: {entry.submission_id!r}")
        seen_pr_commit.add(dedupe_key)
        seen_submission_ids.add(entry.submission_id)
        normalized.append(entry)

    normalized.sort(key=lambda e: e.sort_key())
    return normalized


def _compute_manifest_sha256(
    *,
    swarm_slug: str,
    heat_id: str,
    epoch_pack_id: str,
    merkle_root: str,
    entry_dicts: Sequence[Mapping[str, Any]],
) -> str:
    manifest_core = {
        "schema_version": SCHEMA_VERSION,
        "kind": BATCH_HEAT_KIND,
        "swarm_slug": swarm_slug,
        "heat_id": heat_id,
        "epoch_pack_id": epoch_pack_id,
        "merkle_root": merkle_root,
        "entry_count": len(entry_dicts),
        "entries": list(entry_dicts),
    }
    return hashlib.sha256(canonical_json_bytes(manifest_core)).hexdigest()


def build_batch_heat_envelope(
    *,
    swarm_slug: str,
    heat_id: str,
    epoch_pack_id: str,
    entries: Sequence[BatchHeatEntry | Mapping[str, Any]],
    min_batch_size: int = MIN_HEAT_BATCH_SIZE,
    max_batch_size: int = MAX_HEAT_BATCH_SIZE,
) -> dict[str, Any]:
    """Build a deterministic JSON-serializable batch heat Merkle envelope."""
    slug = _require_swarm_slug(swarm_slug)
    hid = _require_token(heat_id, "heat_id", 128)
    epoch_id = _require_token(epoch_pack_id, "epoch_pack_id", 64)

    sorted_entries = _normalize_and_validate_entries(
        entries,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
    )
    entry_dicts = [e.to_dict() for e in sorted_entries]
    leaf_hashes = [hash_leaf(d) for d in entry_dicts]
    merkle_root, raw_proofs = compute_merkle_tree(leaf_hashes)
    manifest_sha256 = _compute_manifest_sha256(
        swarm_slug=slug,
        heat_id=hid,
        epoch_pack_id=epoch_id,
        merkle_root=merkle_root,
        entry_dicts=entry_dicts,
    )

    proof_records: list[dict[str, Any]] = [
        {
            "index": idx,
            "pr_number": entry.pr_number,
            "commit_sha": entry.commit_sha,
            "submission_id": entry.submission_id,
            "leaf_hash": leaf_hashes[idx],
            "proof": raw_proofs[idx],
        }
        for idx, entry in enumerate(sorted_entries)
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": BATCH_HEAT_KIND,
        "swarm_slug": slug,
        "heat_id": hid,
        "epoch_pack_id": epoch_id,
        "merkle_root": merkle_root,
        "manifest_sha256": manifest_sha256,
        "entry_count": len(sorted_entries),
        "entries": entry_dicts,
        "proofs": proof_records,
    }


def verify_batch_heat_envelope(envelope: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify schema, sorting, uniqueness, Merkle root, manifest digest, and every proof."""
    errors: list[str] = []
    if not isinstance(envelope, Mapping):
        return False, ["envelope must be a JSON object"]

    missing = _REQUIRED_ENVELOPE_KEYS - set(envelope.keys())
    if missing:
        errors.append(f"missing required keys: {sorted(missing)}")
    extra = set(envelope.keys()) - _REQUIRED_ENVELOPE_KEYS
    if extra:
        errors.append(f"unexpected keys: {sorted(extra)}")
    if errors:
        return False, errors

    if envelope["schema_version"] != SCHEMA_VERSION or isinstance(envelope["schema_version"], bool):
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if envelope["kind"] != BATCH_HEAT_KIND:
        errors.append(f"kind must be {BATCH_HEAT_KIND!r}")

    try:
        swarm_slug = _require_swarm_slug(envelope["swarm_slug"])
    except BatchHeatError as exc:
        errors.append(str(exc))
        swarm_slug = ""
    try:
        heat_id = _require_token(envelope["heat_id"], "heat_id", 128)
    except BatchHeatError as exc:
        errors.append(str(exc))
        heat_id = ""
    try:
        epoch_pack_id = _require_token(envelope["epoch_pack_id"], "epoch_pack_id", 64)
    except BatchHeatError as exc:
        errors.append(str(exc))
        epoch_pack_id = ""
    try:
        claimed_root = _require_hex(envelope["merkle_root"], "merkle_root", _SHA256_HEX_RE, 64)
    except BatchHeatError as exc:
        errors.append(str(exc))
        claimed_root = ""
    try:
        claimed_manifest = _require_hex(
            envelope["manifest_sha256"], "manifest_sha256", _SHA256_HEX_RE, 64
        )
    except BatchHeatError as exc:
        errors.append(str(exc))
        claimed_manifest = ""

    raw_entries = envelope["entries"]
    raw_proofs = envelope["proofs"]
    entry_count = envelope["entry_count"]
    if isinstance(entry_count, bool) or not isinstance(entry_count, int):
        errors.append("entry_count must be an integer")
        return False, errors
    if not isinstance(raw_entries, list) or not isinstance(raw_proofs, list):
        errors.append("entries and proofs must be JSON arrays")
        return False, errors
    if entry_count != len(raw_entries) or entry_count != len(raw_proofs):
        errors.append(
            f"entry_count mismatch (entry_count={entry_count}, entries={len(raw_entries)}, proofs={len(raw_proofs)})"
        )
        return False, errors
    if entry_count < MIN_HEAT_BATCH_SIZE or entry_count > MAX_HEAT_BATCH_SIZE:
        errors.append(
            f"entry_count {entry_count} outside allowed bounds [{MIN_HEAT_BATCH_SIZE}, {MAX_HEAT_BATCH_SIZE}]"
        )
        return False, errors

    parsed_entries: list[BatchHeatEntry] = []
    seen_pr_commit: set[tuple[int, str]] = set()
    seen_submission_ids: set[str] = set()
    prev_sort_key: tuple[int, str, str] | None = None
    for idx, raw_entry in enumerate(raw_entries):
        try:
            entry = BatchHeatEntry.from_mapping(raw_entry)
        except BatchHeatError as exc:
            errors.append(f"entries[{idx}]: {exc}")
            continue
        if dict(raw_entry) != entry.to_dict() or type(raw_entry["metric_value"]) is not type(entry.metric_value):
            errors.append(f"entries[{idx}]: entry is not in canonical form")
        if entry.eval_mode != "full_bracket":
            errors.append(
                f"entries[{idx}]: ranked batch heat envelope requires eval_mode='full_bracket', got {entry.eval_mode!r}"
            )
        dedupe_key = (entry.pr_number, entry.commit_sha)
        if dedupe_key in seen_pr_commit:
            errors.append(
                f"entries[{idx}]: duplicate (pr_number, commit_sha): {dedupe_key}"
            )
        if entry.submission_id in seen_submission_ids:
            errors.append(
                f"entries[{idx}]: duplicate submission_id: {entry.submission_id!r}"
            )
        seen_pr_commit.add(dedupe_key)
        seen_submission_ids.add(entry.submission_id)
        sk = entry.sort_key()
        if prev_sort_key is not None and sk <= prev_sort_key:
            errors.append(
                f"entries[{idx}]: entries must be strictly sorted by (pr_number, commit_sha, submission_id)"
            )
        prev_sort_key = sk
        parsed_entries.append(entry)

    if errors:
        return False, errors

    canonical_entry_dicts = [e.to_dict() for e in parsed_entries]
    leaf_hashes = [hash_leaf(d) for d in canonical_entry_dicts]
    computed_root, computed_proofs = compute_merkle_tree(leaf_hashes)
    if not hmac.compare_digest(computed_root, claimed_root):
        errors.append(f"merkle_root mismatch (expected {computed_root}, got {claimed_root})")

    computed_manifest = _compute_manifest_sha256(
        swarm_slug=swarm_slug,
        heat_id=heat_id,
        epoch_pack_id=epoch_pack_id,
        merkle_root=claimed_root,
        entry_dicts=canonical_entry_dicts,
    )
    if not hmac.compare_digest(computed_manifest, claimed_manifest):
        errors.append(
            f"manifest_sha256 mismatch (expected {computed_manifest}, got {claimed_manifest})"
        )

    expected_proof_keys = {"index", "pr_number", "commit_sha", "submission_id", "leaf_hash", "proof"}
    for idx, (entry, proof_rec) in enumerate(zip(parsed_entries, raw_proofs)):
        if not isinstance(proof_rec, Mapping) or set(proof_rec.keys()) != expected_proof_keys:
            errors.append(f"proofs[{idx}]: invalid proof record schema")
            continue
        if proof_rec["index"] != idx or isinstance(proof_rec["index"], bool):
            errors.append(f"proofs[{idx}]: index mismatch")
        if proof_rec["pr_number"] != entry.pr_number or proof_rec["commit_sha"] != entry.commit_sha:
            errors.append(f"proofs[{idx}]: pr_number/commit_sha mismatch")
        if proof_rec["submission_id"] != entry.submission_id:
            errors.append(f"proofs[{idx}]: submission_id mismatch")
        if not isinstance(proof_rec["leaf_hash"], str) or not hmac.compare_digest(
            proof_rec["leaf_hash"], leaf_hashes[idx]
        ):
            errors.append(f"proofs[{idx}]: leaf_hash mismatch")
        if proof_rec["proof"] != computed_proofs[idx]:
            errors.append(f"proofs[{idx}]: proof path does not match canonical Merkle tree")
        elif not verify_merkle_proof(proof_rec["leaf_hash"], proof_rec["proof"], claimed_root):
            errors.append(f"proofs[{idx}]: merkle proof verification failed")

    return len(errors) == 0, errors


def _load_entries_from_files(input_paths: Sequence[Path]) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    for path in input_paths:
        if not path.is_file() or path.is_symlink():
            raise BatchHeatError(f"Input file not found or symlinked: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BatchHeatError(f"Invalid JSON in {path}: {exc}") from exc
        if isinstance(doc, list):
            for item in doc:
                if not isinstance(item, dict):
                    raise BatchHeatError(f"Non-object entry inside array in {path}")
                loaded.append(item)
        elif isinstance(doc, dict):
            if "entries" in doc and isinstance(doc["entries"], list):
                for item in doc["entries"]:
                    if not isinstance(item, dict):
                        raise BatchHeatError(f"Non-object entry inside 'entries' in {path}")
                    loaded.append(item)
            else:
                loaded.append(doc)
        else:
            raise BatchHeatError(f"Input JSON must be an object or array in {path}")
    return loaded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify Tier-1 batched PR heat Merkle envelopes"
    )
    parser.add_argument("--swarm-slug", required=True, help="Canonical swarm slug (owner/repo)")
    parser.add_argument("--heat-id", required=True, help="Unique heat identifier")
    parser.add_argument("--epoch-pack", required=True, help="Epoch seed pack ID (e.g. E01)")
    parser.add_argument(
        "--inputs",
        required=True,
        nargs="+",
        help="Input JSON file(s) containing entry object(s) or an array of entries",
    )
    parser.add_argument("--out", required=True, help="Output envelope JSON path")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Reload and verify the written Merkle envelope before exiting",
    )
    args = parser.parse_args(argv)

    try:
        raw_entries = _load_entries_from_files([Path(p) for p in args.inputs])
        envelope = build_batch_heat_envelope(
            swarm_slug=args.swarm_slug,
            heat_id=args.heat_id,
            epoch_pack_id=args.epoch_pack,
            entries=raw_entries,
        )
    except BatchHeatError as exc:
        print(f"BATCH_HEAT_ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    verified_str = "skipped"
    if args.verify:
        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
        ok, errs = verify_batch_heat_envelope(reloaded)
        if not ok:
            for err in errs:
                print(f"BATCH_HEAT_VERIFY_ERROR: {err}", file=sys.stderr)
            return 1
        verified_str = "true"

    print(
        f"batch_heat_ok=true verified={verified_str} "
        f"heat_id={envelope['heat_id']} "
        f"entry_count={envelope['entry_count']} "
        f"merkle_root={envelope['merkle_root']} "
        f"manifest_sha256={envelope['manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
