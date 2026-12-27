#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-2 federated 2-of-3 quorum vote receipt builder, verifier, and CLI.

Pure Python 3.9+ standard library only (zero external dependencies).
Implements signed operator vote receipts for ephemeral microVM, Colab, and
sponsor runner pools matching SwarmCNS Hub's ``CnsFederatedQuorum`` protocol:
  - ``submission_digest = SHA-256(canonical_json({author_github_id, commit_sha,
    eval_sha256, pr_number, swarm_slug, weight_class}))``
  - Signing input: ``b"cns-hub-federated-vote:v1:" + canonical_json(vote_payload)``
  - Signature: unpadded base64url RFC 8032 Ed25519 signature over the signing input
  - Quorum rule: 2-of-3 distinct active operators agreeing on ``pass`` within
    metric tolerance ``abs(a - b) <= max(1e-9, 1e-6 * max(|a|, |b|))`` promotes;
    2-of-3 ``fail`` rejects; 3-way disagreement yields ``quorum_conflict``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Support direct script execution (e.g. python3 runners/federated_quorum/quorum.py)
if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.batch_heat.manifest import (  # noqa: E402
    VALID_WEIGHT_CLASSES,
    canonical_json_bytes,
)
from runners.federated_quorum.ed25519_stdlib import (  # noqa: E402
    Ed25519Error,
    b64url_decode,
    b64url_encode,
    generate_keypair,
    jwk_fingerprint_sha256,
    jwk_to_public_key,
    public_key_from_seed,
    public_key_to_jwk,
    sign_b64url,
    verify_b64url,
)

VOTE_SCHEMA_VERSION: int = 1
VOTE_SIGNING_DOMAIN: bytes = b"cns-hub-federated-vote:v1:"
VALID_EVAL_TRUST: frozenset[str] = frozenset({"federated_attested", "unranked_local"})
VALID_VERDICTS: frozenset[str] = frozenset({"pass", "fail"})
DETERMINISTIC_EVAL_EXCLUDED_KEYS: frozenset[str] = frozenset(
    {
        "wall_clock_s",
        "wall_clock_ms",
        "elapsed_s",
        "elapsed_ms",
        "created_at",
        "completed_at",
        "timestamp",
        "attested_run_id",
    }
)
DEFAULT_REQUIRED_QUORUM: int = 2
DEFAULT_MAX_OPERATORS: int = 3
DEFAULT_HUB_URL = "https://hub.swarmcns.ai"
HUB_STAGING_KEY_ENV_VAR = "CNS_HUB_STAGING_KEY"
HUB_STAGING_KEY_HEADER = "X-Hub-Staging-Key"
MAX_API_RESPONSE_BYTES: int = 2 * 1024 * 1024
USER_AGENT = "cns-hub-federated-quorum/1"

SUBMISSION_DIGEST_KEYS: tuple[str, ...] = (
    "author_github_id",
    "commit_sha",
    "eval_sha256",
    "pr_number",
    "swarm_slug",
    "weight_class",
)

VOTE_PAYLOAD_KEYS: tuple[str, ...] = (
    "attestation_sha256",
    "author_github_id",
    "commit_sha",
    "eval_sha256",
    "eval_trust",
    "metric_value",
    "operator_id",
    "pr_number",
    "schema_version",
    "submission_digest",
    "swarm_slug",
    "verdict",
    "weight_class",
)

RECEIPT_KEYS: frozenset[str] = frozenset(VOTE_PAYLOAD_KEYS) | {"signature"}

_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_OPERATOR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
_SWARM_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


class FederatedQuorumError(ValueError):
    """Raised when a federated vote receipt, operator key, or quorum tally is invalid."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so staging keys and signed payloads never leak across origins."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:  # type: ignore[override]
        raise FederatedQuorumError(f"Refusing unexpected HTTP redirect (status {code}).")


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FederatedQuorumError(f"{field_name} must be a positive integer")
    return int(value)


def _require_hex(value: Any, field_name: str, pattern: re.Pattern[str], length: int) -> str:
    if not isinstance(value, str):
        raise FederatedQuorumError(f"{field_name} must be a {length}-char lowercase hex string")
    norm = value.strip().lower()
    if not pattern.fullmatch(norm):
        raise FederatedQuorumError(f"{field_name} must be a {length}-char lowercase hex string")
    return norm


def _require_operator_id(value: Any) -> str:
    if not isinstance(value, str):
        raise FederatedQuorumError("operator_id must be a non-empty string")
    norm = value.strip()
    if not _OPERATOR_ID_RE.fullmatch(norm):
        raise FederatedQuorumError(
            "operator_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$ (2-64 chars)"
        )
    return norm


def _require_weight_class(value: Any) -> str:
    if not isinstance(value, str):
        raise FederatedQuorumError("weight_class must be a string")
    norm = value.strip()
    if norm not in VALID_WEIGHT_CLASSES:
        raise FederatedQuorumError(
            f"weight_class must be one of {sorted(VALID_WEIGHT_CLASSES)}, got {norm!r}"
        )
    return norm


def _require_swarm_slug(value: Any) -> str:
    if not isinstance(value, str):
        raise FederatedQuorumError("swarm_slug must be a non-empty string")
    norm = value.strip()
    if not norm or len(norm) > 128 or ".." in norm or not _SWARM_SLUG_RE.fullmatch(norm):
        raise FederatedQuorumError("swarm_slug must match owner/repo without '..' or invalid characters")
    return norm


_MAX_SAFE_INTEGER: int = 9007199254740991  # (1 << 53) - 1, ES2015 Number.MAX_SAFE_INTEGER


def _normalize_metric(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FederatedQuorumError("metric_value must be a finite int, float, or null")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FederatedQuorumError("metric_value must be finite (no NaN/Inf)")
        if value == 0.0:
            return 0
        if value.is_integer() and abs(value) <= _MAX_SAFE_INTEGER:
            return int(value)
    return value


def _strip_nondeterministic_eval_fields(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {
            str(k): _strip_nondeterministic_eval_fields(v)
            for k, v in obj.items()
            if str(k) not in DETERMINISTIC_EVAL_EXCLUDED_KEYS
        }
    if isinstance(obj, list):
        return [_strip_nondeterministic_eval_fields(item) for item in obj]
    return obj


def compute_deterministic_eval_sha256(eval_payload: Mapping[str, Any]) -> str:
    """Hash deterministic evaluation fields (excluding non-deterministic timing/run metadata).

    Enables independent federated operators to derive the exact same ``eval_sha256``
    for identical evaluation results regardless of wall-clock duration or run IDs.
    """
    if not isinstance(eval_payload, Mapping):
        raise FederatedQuorumError("eval_payload must be a JSON object")
    filtered = _strip_nondeterministic_eval_fields(eval_payload)
    return hashlib.sha256(canonical_json_bytes(filtered)).hexdigest()


def compute_submission_digest(
    *,
    swarm_slug: str,
    pr_number: int,
    commit_sha: str,
    author_github_id: int,
    eval_sha256: str,
    weight_class: str,
) -> str:
    """Compute canonical ``submission_digest`` matching SwarmCNS Hub byte-for-byte."""
    digest_obj = {
        "author_github_id": _require_positive_int(author_github_id, "author_github_id"),
        "commit_sha": _require_hex(commit_sha, "commit_sha", _SHA1_HEX_RE, 40),
        "eval_sha256": _require_hex(eval_sha256, "eval_sha256", _SHA256_HEX_RE, 64),
        "pr_number": _require_positive_int(pr_number, "pr_number"),
        "swarm_slug": _require_swarm_slug(swarm_slug),
        "weight_class": _require_weight_class(weight_class),
    }
    return hashlib.sha256(canonical_json_bytes(digest_obj)).hexdigest()


def _vote_signing_bytes(vote_payload: Mapping[str, Any]) -> bytes:
    return VOTE_SIGNING_DOMAIN + canonical_json_bytes(dict(vote_payload))


def metrics_within_tolerance(a: int | float | None, b: int | float | None) -> bool:
    """Return True iff both are null or ``|a - b| <= max(1e-9, 1e-6 * max(|a|, |b|))``."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    na = float(a)
    nb = float(b)
    if not (math.isfinite(na) and math.isfinite(nb)):
        return False
    tol = max(1e-9, 1e-6 * max(abs(na), abs(nb)))
    return abs(na - nb) <= tol


def build_federated_vote_receipt(
    *,
    operator_id: str,
    private_seed: bytes,
    swarm_slug: str,
    pr_number: int,
    commit_sha: str,
    author_github_id: int,
    eval_sha256: str,
    weight_class: str,
    metric_value: int | float | None,
    verdict: str,
    attestation_sha256: str,
    eval_trust: str = "federated_attested",
    eval_mode: str | None = None,
    ranked_eligible: bool | None = None,
) -> dict[str, Any]:
    """Build and Ed25519-sign a federated quorum vote receipt."""
    norm_operator = _require_operator_id(operator_id)
    norm_slug = _require_swarm_slug(swarm_slug)
    norm_pr = _require_positive_int(pr_number, "pr_number")
    norm_commit = _require_hex(commit_sha, "commit_sha", _SHA1_HEX_RE, 40)
    norm_author = _require_positive_int(author_github_id, "author_github_id")
    norm_eval_sha = _require_hex(eval_sha256, "eval_sha256", _SHA256_HEX_RE, 64)
    norm_weight = _require_weight_class(weight_class)
    norm_metric = _normalize_metric(metric_value)
    norm_att_sha = _require_hex(attestation_sha256, "attestation_sha256", _SHA256_HEX_RE, 64)

    if not isinstance(verdict, str) or verdict.strip() not in VALID_VERDICTS:
        raise FederatedQuorumError(f"verdict must be one of {sorted(VALID_VERDICTS)}, got {verdict!r}")
    norm_verdict = verdict.strip()

    if not isinstance(eval_trust, str) or eval_trust.strip() not in VALID_EVAL_TRUST:
        raise FederatedQuorumError(
            f"eval_trust must be one of {sorted(VALID_EVAL_TRUST)}, got {eval_trust!r}"
        )
    norm_trust = eval_trust.strip()

    if eval_mode is not None:
        if not isinstance(eval_mode, str) or (eval_mode.strip() == "fast_gate" and norm_trust == "federated_attested"):
            raise FederatedQuorumError("fast_gate evaluations cannot be signed as federated_attested")
    if ranked_eligible is False and norm_trust == "federated_attested":
        raise FederatedQuorumError("ranked_eligible=false evaluations cannot be signed as federated_attested")

    submission_digest = compute_submission_digest(
        swarm_slug=norm_slug,
        pr_number=norm_pr,
        commit_sha=norm_commit,
        author_github_id=norm_author,
        eval_sha256=norm_eval_sha,
        weight_class=norm_weight,
    )

    vote_payload: dict[str, Any] = {
        "attestation_sha256": norm_att_sha,
        "author_github_id": norm_author,
        "commit_sha": norm_commit,
        "eval_sha256": norm_eval_sha,
        "eval_trust": norm_trust,
        "metric_value": norm_metric,
        "operator_id": norm_operator,
        "pr_number": norm_pr,
        "schema_version": VOTE_SCHEMA_VERSION,
        "submission_digest": submission_digest,
        "swarm_slug": norm_slug,
        "verdict": norm_verdict,
        "weight_class": norm_weight,
    }
    try:
        signature = sign_b64url(private_seed, _vote_signing_bytes(vote_payload))
    except Ed25519Error as exc:
        raise FederatedQuorumError(str(exc)) from exc

    receipt = dict(vote_payload)
    receipt["signature"] = signature
    return receipt


def _validate_vote_payload(raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(raw, Mapping):
        return {}, ["vote receipt must be a JSON object"]

    missing = set(VOTE_PAYLOAD_KEYS) - set(raw.keys())
    if missing:
        errors.append(f"missing required keys: {sorted(missing)}")
    if errors:
        return {}, errors

    if raw["schema_version"] != VOTE_SCHEMA_VERSION or isinstance(raw["schema_version"], bool):
        errors.append(f"schema_version must be {VOTE_SCHEMA_VERSION}")

    payload: dict[str, Any] = {"schema_version": VOTE_SCHEMA_VERSION}
    checks = (
        ("operator_id", _require_operator_id),
        ("swarm_slug", _require_swarm_slug),
        ("pr_number", lambda v: _require_positive_int(v, "pr_number")),
        ("commit_sha", lambda v: _require_hex(v, "commit_sha", _SHA1_HEX_RE, 40)),
        ("author_github_id", lambda v: _require_positive_int(v, "author_github_id")),
        ("eval_sha256", lambda v: _require_hex(v, "eval_sha256", _SHA256_HEX_RE, 64)),
        ("weight_class", _require_weight_class),
        ("metric_value", _normalize_metric),
        ("attestation_sha256", lambda v: _require_hex(v, "attestation_sha256", _SHA256_HEX_RE, 64)),
        ("submission_digest", lambda v: _require_hex(v, "submission_digest", _SHA256_HEX_RE, 64)),
    )
    for key, fn in checks:
        try:
            payload[key] = fn(raw[key])
        except FederatedQuorumError as exc:
            errors.append(str(exc))

    verdict = raw["verdict"]
    if not isinstance(verdict, str) or verdict not in VALID_VERDICTS:
        errors.append(f"verdict must be one of {sorted(VALID_VERDICTS)}")
    else:
        payload["verdict"] = verdict

    eval_trust = raw["eval_trust"]
    if not isinstance(eval_trust, str) or eval_trust not in VALID_EVAL_TRUST:
        errors.append(f"eval_trust must be one of {sorted(VALID_EVAL_TRUST)}")
    else:
        payload["eval_trust"] = eval_trust

    if errors:
        return {}, errors

    # Verify canonical field representations (no uppercase hex, no unnormalized float / -0.0)
    for key in VOTE_PAYLOAD_KEYS:
        if raw[key] != payload[key] or type(raw[key]) is not type(payload[key]):
            errors.append(f"{key} is not in canonical form")

    expected_digest = compute_submission_digest(
        swarm_slug=payload["swarm_slug"],
        pr_number=payload["pr_number"],
        commit_sha=payload["commit_sha"],
        author_github_id=payload["author_github_id"],
        eval_sha256=payload["eval_sha256"],
        weight_class=payload["weight_class"],
    )
    if not hmac.compare_digest(payload["submission_digest"], expected_digest):
        errors.append(
            f"submission_digest mismatch (expected {expected_digest}, got {payload['submission_digest']})"
        )

    return payload, errors


def verify_federated_vote_receipt(
    receipt: Mapping[str, Any],
    public_jwk: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify schema, canonical form, ``submission_digest``, and Ed25519 signature."""
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a JSON object"]

    extra = set(receipt.keys()) - RECEIPT_KEYS
    missing = RECEIPT_KEYS - set(receipt.keys())
    if missing or extra:
        errs: list[str] = []
        if missing:
            errs.append(f"missing required keys: {sorted(missing)}")
        if extra:
            errs.append(f"unexpected keys: {sorted(extra)}")
        return False, errs

    payload, errors = _validate_vote_payload(receipt)
    if errors:
        return False, errors

    sig_b64 = receipt.get("signature")
    if not isinstance(sig_b64, str) or not sig_b64:
        return False, ["signature must be a non-empty base64url string"]

    try:
        jwk_to_public_key(public_jwk)
        sig_bytes = b64url_decode(sig_b64)
    except Ed25519Error as exc:
        return False, [str(exc)]

    if len(sig_bytes) != 64:
        return False, ["Ed25519 signature must decode to exactly 64 bytes"]

    if not verify_b64url(public_jwk, _vote_signing_bytes(payload), sig_b64):
        return False, ["Ed25519 signature verification failed"]

    return True, []


def _find_agreeing_pass_cluster(
    pass_votes: Sequence[Mapping[str, Any]],
    required_quorum: int,
) -> list[dict[str, Any]]:
    """Return the largest clique of ``pass`` votes mutually within metric tolerance."""
    n = len(pass_votes)
    if n < required_quorum:
        return []

    best: list[dict[str, Any]] = []
    # Backtracking clique search (bounded by max_operators, typically 3)
    def _dfs(start: int, current: list[int]) -> None:
        nonlocal best
        if len(current) > len(best):
            best = [dict(pass_votes[i]) for i in current]
        if len(current) + (n - start) <= len(best):
            return
        for idx in range(start, n):
            mv = pass_votes[idx]["metric_value"]
            if all(metrics_within_tolerance(mv, pass_votes[prev]["metric_value"]) for prev in current):
                current.append(idx)
                _dfs(idx + 1, current)
                current.pop()

    _dfs(0, [])
    if len(best) < required_quorum:
        return []
    best.sort(key=lambda v: str(v["operator_id"]))
    return best


def evaluate_quorum_votes(
    votes: Sequence[Mapping[str, Any]],
    *,
    required_quorum: int = DEFAULT_REQUIRED_QUORUM,
    max_operators: int = DEFAULT_MAX_OPERATORS,
    operator_jwks: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate ``CnsFederatedQuorum`` 2-of-3 promotion/rejection/conflict rules.

    If ``operator_jwks`` is provided, every vote must come from a known operator
    in that mapping and pass ``verify_federated_vote_receipt``. Duplicate votes
    from the same ``operator_id`` are ignored (first valid vote wins, matching
    ``PRIMARY KEY (submission_digest, operator_id)``).
    """
    if isinstance(required_quorum, bool) or not isinstance(required_quorum, int) or required_quorum < 1:
        raise FederatedQuorumError("required_quorum must be a positive integer")
    if isinstance(max_operators, bool) or not isinstance(max_operators, int) or max_operators < required_quorum:
        raise FederatedQuorumError("max_operators must be >= required_quorum")
    if isinstance(votes, (str, bytes)) or not isinstance(votes, Sequence):
        raise FederatedQuorumError("votes must be a sequence")

    accepted_by_operator: dict[str, dict[str, Any]] = {}
    duplicate_operators_ignored: list[str] = []
    overflow_operators_ignored: list[str] = []
    rejected_votes: list[dict[str, str]] = []
    target_digest: str | None = None

    for idx, raw_vote in enumerate(votes):
        if not isinstance(raw_vote, Mapping):
            rejected_votes.append({"index": str(idx), "reason": "vote must be a JSON object"})
            continue

        if operator_jwks is not None:
            op_id_raw = raw_vote.get("operator_id")
            if not isinstance(op_id_raw, str) or op_id_raw not in operator_jwks:
                rejected_votes.append(
                    {"index": str(idx), "operator_id": str(op_id_raw or ""), "reason": "unknown_operator"}
                )
                continue
            ok, errs = verify_federated_vote_receipt(raw_vote, operator_jwks[op_id_raw])
            if not ok:
                rejected_votes.append(
                    {"index": str(idx), "operator_id": op_id_raw, "reason": "; ".join(errs)}
                )
                continue
            payload = {k: raw_vote[k] for k in VOTE_PAYLOAD_KEYS}
        else:
            payload, errs = _validate_vote_payload(raw_vote)
            if errs:
                raise FederatedQuorumError(f"votes[{idx}]: {'; '.join(errs)}")

        if payload["eval_trust"] != "federated_attested":
            raise FederatedQuorumError(
                f"votes[{idx}]: eval_trust={payload['eval_trust']!r} cannot participate in ranked quorum"
            )

        digest = payload["submission_digest"]
        if target_digest is None:
            target_digest = digest
        elif not hmac.compare_digest(target_digest, digest):
            raise FederatedQuorumError(
                f"votes[{idx}]: mismatched submission_digest ({digest} != {target_digest})"
            )

        op_id = payload["operator_id"]
        if op_id in accepted_by_operator:
            duplicate_operators_ignored.append(op_id)
            continue
        if len(accepted_by_operator) >= max_operators:
            overflow_operators_ignored.append(op_id)
            continue

        accepted_by_operator[op_id] = payload

    distinct_votes = list(accepted_by_operator.values())
    pass_votes = [v for v in distinct_votes if v["verdict"] == "pass"]
    fail_votes = [v for v in distinct_votes if v["verdict"] == "fail"]

    pass_cluster = _find_agreeing_pass_cluster(pass_votes, required_quorum)
    if pass_cluster:
        cluster_vals = [v["metric_value"] for v in pass_cluster]
        if all(val is None for val in cluster_vals):
            agreed_metric: int | float | None = None
        else:
            raw_median = statistics.median([float(val) for val in cluster_vals if val is not None])
            agreed_metric = _normalize_metric(raw_median)
        quorum_state = "quorum_promoted"
        agreed_verdict: str | None = "pass"
        supporting_operators = [v["operator_id"] for v in pass_cluster]
        promoted = True
    elif len(fail_votes) >= required_quorum:
        quorum_state = "rejected"
        agreed_verdict = "fail"
        agreed_metric = None
        supporting_operators = sorted(v["operator_id"] for v in fail_votes)
        promoted = False
    elif len(distinct_votes) >= max_operators:
        quorum_state = "quorum_conflict"
        agreed_verdict = None
        agreed_metric = None
        supporting_operators = []
        promoted = False
    else:
        quorum_state = "pending"
        agreed_verdict = None
        agreed_metric = None
        supporting_operators = []
        promoted = False

    return {
        "submission_digest": target_digest,
        "quorum_state": quorum_state,
        "promoted": promoted,
        "agreed_verdict": agreed_verdict,
        "agreed_metric_value": agreed_metric,
        "required_quorum": required_quorum,
        "max_operators": max_operators,
        "distinct_operators": len(distinct_votes),
        "supporting_operators": supporting_operators,
        "duplicate_operators_ignored": duplicate_operators_ignored,
        "overflow_operators_ignored": overflow_operators_ignored,
        "rejected_votes": rejected_votes,
    }


def _is_loopback_host(hostname: str) -> bool:
    low = hostname.strip().lower().rstrip(".")
    if low == "localhost":
        return True
    try:
        return ipaddress.ip_address(low).is_loopback
    except ValueError:
        return False


def _normalize_hub_url(raw: str | None, *, allow_local: bool = False) -> str:
    candidate = str(raw or "").strip() or DEFAULT_HUB_URL
    parsed = urllib.parse.urlparse(candidate)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise FederatedQuorumError("Hub URL must not contain credentials, query params, or fragments.")
    host = (parsed.hostname or "").strip().lower()
    scheme = (parsed.scheme or "").lower()
    if not host:
        raise FederatedQuorumError("Hub URL is missing a hostname.")
    if scheme == "https":
        if not allow_local and _is_loopback_host(host):
            raise FederatedQuorumError("Loopback Hub URL refused without --allow-local-hub.")
    elif scheme == "http" and allow_local and _is_loopback_host(host):
        pass
    else:
        raise FederatedQuorumError("Hub URL must use https:// (loopback http:// requires --allow-local-hub).")
    try:
        port = parsed.port
    except ValueError as exc:
        raise FederatedQuorumError("Hub URL has an invalid port.") from exc
    default_port = 443 if scheme == "https" else 80
    netloc_host = f"[{host}]" if ":" in host else host
    netloc = f"{netloc_host}:{port}" if port and port != default_port else netloc_host
    path = parsed.path.rstrip("/")
    if path.endswith("/api/v1"):
        path = path[: -len("/api/v1")]
    return f"{scheme}://{netloc}{path}"


def submit_federated_vote(
    hub_url: str,
    receipt: Mapping[str, Any],
    *,
    allow_local: bool = False,
    staging_key: str | None = None,
    timeout: int = 20,
) -> tuple[int, dict[str, Any]]:
    """POST a signed federated vote receipt to ``POST {hub_url}/api/v1/attestations/federated``."""
    base_url = _normalize_hub_url(hub_url, allow_local=allow_local)
    endpoint = f"{base_url}/api/v1/attestations/federated"
    body = canonical_json_bytes(dict(receipt))
    headers: dict[str, str] = {
        "User-Agent": USER_AGENT,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    sk_val = str(staging_key).strip() if staging_key is not None else str(os.environ.get(HUB_STAGING_KEY_ENV_VAR) or "").strip()
    if sk_val:
        headers[HUB_STAGING_KEY_HEADER] = sk_val

    req = urllib.request.Request(endpoint, data=body, method="POST")
    for k, v in headers.items():
        req.add_header(k, v)
    opener = urllib.request.build_opener(_NoRedirectHandler)
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read(MAX_API_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read(MAX_API_RESPONSE_BYTES + 1)
    except FederatedQuorumError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FederatedQuorumError(f"HTTP request failed: {exc}") from exc

    if len(raw) > MAX_API_RESPONSE_BYTES:
        raise FederatedQuorumError("HTTP response exceeded size cap.")
    if not raw:
        return (status, {})
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return (status, {"raw": raw[:512].decode("utf-8", errors="replace")})
    return (status, decoded if isinstance(decoded, dict) else {"data": decoded})


def _load_private_seed(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise FederatedQuorumError(f"Private key file missing or symlinked: {path}")
    text = path.read_text(encoding="utf-8").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, Mapping):
        raw_b64 = parsed.get("private_seed_b64url")
        if not isinstance(raw_b64, str):
            raise FederatedQuorumError("Private key JSON missing 'private_seed_b64url'")
        return b64url_decode(raw_b64.strip())
    return b64url_decode(text)


def _load_json_file(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise FederatedQuorumError(f"JSON file missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FederatedQuorumError(f"Invalid JSON in {path}: {exc}") from exc


def _write_private_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(doc), indent=2, sort_keys=True) + "\n")


def _parse_metric_arg(raw: str | None) -> int | float | None:
    if raw is None or raw.strip().lower() in ("", "none", "null"):
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise FederatedQuorumError(f"Invalid metric_value: {raw!r}") from exc
    return _normalize_metric(val)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tier-2 federated quorum Ed25519 keygen, signing, verification, tally, and submission CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate an Ed25519 operator keypair and OKP JWK")
    p_kg.add_argument("--operator-id", default="", help="Optional operator_id label")
    p_kg.add_argument("--out-private", required=True, help="Output path for private seed JSON (chmod 0600)")
    p_kg.add_argument("--out-public-jwk", required=True, help="Output path for public OKP JWK JSON")

    p_sign = sub.add_parser("sign", help="Build and sign a federated quorum vote receipt")
    p_sign.add_argument("--private-key", required=True, help="Private seed file (JSON or raw base64url)")
    p_sign.add_argument("--operator-id", required=True)
    p_sign.add_argument("--swarm-slug", required=True)
    p_sign.add_argument("--pr-number", required=True, type=int)
    p_sign.add_argument("--commit-sha", required=True)
    p_sign.add_argument("--author-github-id", required=True, type=int)
    p_sign.add_argument("--eval-sha256", required=True)
    p_sign.add_argument("--weight-class", required=True, choices=sorted(VALID_WEIGHT_CLASSES))
    p_sign.add_argument("--metric-value", default=None, help="Finite number or 'null'/'none' for pass/fail oracles")
    p_sign.add_argument("--verdict", required=True, choices=sorted(VALID_VERDICTS))
    p_sign.add_argument("--attestation-sha256", required=True)
    p_sign.add_argument(
        "--eval-trust",
        default="federated_attested",
        choices=sorted(VALID_EVAL_TRUST),
    )
    p_sign.add_argument("--out", required=True, help="Output path for signed vote receipt JSON")

    p_ver = sub.add_parser("verify", help="Verify a signed vote receipt against an operator public JWK")
    p_ver.add_argument("--receipt", required=True)
    p_ver.add_argument("--public-jwk", required=True)

    p_tally = sub.add_parser("tally", help="Evaluate CnsFederatedQuorum 2-of-3 votes")
    p_tally.add_argument("--votes", required=True, nargs="+", help="Vote receipt JSON file(s)")
    p_tally.add_argument("--jwks", default="", help="Optional JSON mapping operator_id -> public JWK")
    p_tally.add_argument("--required-quorum", type=int, default=DEFAULT_REQUIRED_QUORUM)
    p_tally.add_argument("--max-operators", type=int, default=DEFAULT_MAX_OPERATORS)
    p_tally.add_argument("--require-promoted", action="store_true")
    p_tally.add_argument("--out", default="")

    p_sub = sub.add_parser("submit", help="POST a signed vote receipt to SwarmCNS Hub")
    p_sub.add_argument("--receipt", required=True)
    p_sub.add_argument("--hub-url", default="")
    p_sub.add_argument("--staging-key", default=None)
    p_sub.add_argument("--allow-local-hub", action="store_true")
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("--timeout", type=int, default=20)

    args = parser.parse_args(argv)

    try:
        if args.command == "keygen":
            priv_seed, pub_bytes = generate_keypair()
            pub_jwk = public_key_to_jwk(pub_bytes)
            fp = jwk_fingerprint_sha256(pub_jwk)
            priv_doc: dict[str, Any] = {
                "alg": "Ed25519",
                "private_seed_b64url": b64url_encode(priv_seed),
                "key_fingerprint_sha256": fp,
            }
            if args.operator_id:
                priv_doc["operator_id"] = _require_operator_id(args.operator_id)
            _write_private_json(Path(args.out_private), priv_doc)
            out_pub = Path(args.out_public_jwk)
            out_pub.parent.mkdir(parents=True, exist_ok=True)
            out_pub.write_text(json.dumps(pub_jwk, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"public_jwk": pub_jwk, "key_fingerprint_sha256": fp}, sort_keys=True))
            return 0

        if args.command == "sign":
            priv_seed = _load_private_seed(Path(args.private_key))
            receipt = build_federated_vote_receipt(
                operator_id=args.operator_id,
                private_seed=priv_seed,
                swarm_slug=args.swarm_slug,
                pr_number=args.pr_number,
                commit_sha=args.commit_sha,
                author_github_id=args.author_github_id,
                eval_sha256=args.eval_sha256,
                weight_class=args.weight_class,
                metric_value=_parse_metric_arg(args.metric_value),
                verdict=args.verdict,
                attestation_sha256=args.attestation_sha256,
                eval_trust=args.eval_trust,
            )
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            pub_jwk = public_key_to_jwk(public_key_from_seed(priv_seed))
            ok, errs = verify_federated_vote_receipt(receipt, pub_jwk)
            if not ok:
                raise FederatedQuorumError(f"Self-verification failed: {'; '.join(errs)}")
            print(
                f"federated_vote_signed=true operator_id={receipt['operator_id']} "
                f"submission_digest={receipt['submission_digest']} verdict={receipt['verdict']}"
            )
            return 0

        if args.command == "verify":
            receipt = _load_json_file(Path(args.receipt))
            pub_jwk = _load_json_file(Path(args.public_jwk))
            ok, errs = verify_federated_vote_receipt(receipt, pub_jwk)
            if not ok:
                print(json.dumps({"ok": False, "errors": errs}, sort_keys=True), file=sys.stderr)
                return 1
            print(
                json.dumps(
                    {
                        "ok": True,
                        "operator_id": receipt["operator_id"],
                        "submission_digest": receipt["submission_digest"],
                        "verdict": receipt["verdict"],
                    },
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "tally":
            votes: list[dict[str, Any]] = []
            for p_str in args.votes:
                doc = _load_json_file(Path(p_str))
                if isinstance(doc, list):
                    for item in doc:
                        if not isinstance(item, dict):
                            raise FederatedQuorumError(f"Non-object vote inside {p_str}")
                        votes.append(item)
                elif isinstance(doc, dict):
                    votes.append(doc)
                else:
                    raise FederatedQuorumError(f"Invalid vote document in {p_str}")
            jwks_map = _load_json_file(Path(args.jwks)) if args.jwks else None
            if jwks_map is not None and not isinstance(jwks_map, dict):
                raise FederatedQuorumError("--jwks file must be a JSON object mapping operator_id -> JWK")
            result = evaluate_quorum_votes(
                votes,
                required_quorum=args.required_quorum,
                max_operators=args.max_operators,
                operator_jwks=jwks_map,
            )
            rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered, encoding="utf-8")
            print(rendered, end="")
            if args.require_promoted and not result["promoted"]:
                return 1
            return 0

        if args.command == "submit":
            receipt = _load_json_file(Path(args.receipt))
            if not isinstance(receipt, Mapping):
                raise FederatedQuorumError("Receipt JSON must be an object")
            _, payload_errs = _validate_vote_payload(receipt)
            if payload_errs:
                raise FederatedQuorumError(f"Invalid receipt payload: {'; '.join(payload_errs)}")
            extra = set(receipt.keys()) - RECEIPT_KEYS
            if extra or "signature" not in receipt:
                raise FederatedQuorumError("Receipt must include exact payload keys plus 'signature'")
            raw_url = str(args.hub_url or "").strip() or str(os.environ.get("CNS_HUB_URL") or "").strip() or DEFAULT_HUB_URL
            base_url = _normalize_hub_url(raw_url, allow_local=bool(args.allow_local_hub))
            if args.dry_run:
                print(
                    f"DRY RUN: would POST federated vote (operator_id={receipt['operator_id']}, "
                    f"submission_digest={receipt['submission_digest']}) to {base_url}/api/v1/attestations/federated"
                )
                return 0
            status, body = submit_federated_vote(
                base_url,
                receipt,
                allow_local=bool(args.allow_local_hub),
                staging_key=args.staging_key,
                timeout=args.timeout,
            )
            if not (200 <= status < 300):
                print(f"FEDERATED_SUBMIT_ERROR: HTTP {status} ({body})", file=sys.stderr)
                return 1
            print(json.dumps({"status": status, "response": body}, sort_keys=True))
            return 0
    except (FederatedQuorumError, Ed25519Error) as exc:
        print(f"FEDERATED_QUORUM_ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
