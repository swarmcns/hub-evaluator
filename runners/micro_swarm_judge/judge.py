#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, $0-dry-run-first Micro-Swarm Preliminary Duel Judging runner.

Pure Python 3.9+ standard library only (zero external dependencies).
Matches SwarmCNS v2.17.0 primitive schemas (``duel_par``, ``rubric_judge``),
Jump Consistent Hashing replica affinity, and S5 ``<untrusted_micro_swarm>``
epistemic quarantine.

Standing invariants:
- Default ``execute=False``: CLI and API default to a ``$0.00`` dry-run cost and
  prefix-cache telemetry estimate with zero network or judge calls.
- Live execution requires explicit ``execute=True`` (``--execute``) AND an
  explicit callable or validated endpoint URL; unconfigured execution fails closed.
- Supported primitives ONLY: ``duel_par`` and ``rubric_judge`` with strict JSON
  schema validation (``additionalProperties: false``, exact required keys, enums,
  numeric bounds, duplicate-key & non-finite rejection, injected Cred-key block).
- Hard caps (``MicroSwarmJudgeCaps``): NaN/Inf/negative/bool/out-of-range caps
  fail closed; atomic pre-flight worst-case spend reservation runs before any
  call executes, plus cumulative spend cutoff during execution.
- Truncation guard: fails loudly on ``finish_reason`` in ``{"length", "max_tokens"}``
  or ``truncated=True`` instead of parsing truncated JSON.
- Unconditional S5 quarantine: strips ANSI/OSC/CSI escapes, C0/C1 controls
  (except ``\\n``/``\\t``), BiDi overrides/marks, Unicode tag block, and variation
  selectors; neutralizes closing-tag breakouts; scans for prompt-injection,
  Cred-override, and protected-path tampering; and wraps every completion in
  ``<untrusted_micro_swarm ... trust_tier="unverified_micro_swarm">`` even if a
  caller attempts to pass ``trust_tier="local_self"``.
- Zero Cred auto-minting: every output scorecard enforces ``advisory_only=True``,
  ``cred_mint_eligible=False``, ``ranked_eligible=False``, ``cred_delta=0``,
  ``authoritative_oracle_required=True``, ``trust_tier="unverified_micro_swarm"``,
  and ``mutation_authority="none"``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import fnmatch
import hashlib
import http.client
import ipaddress
import json
import logging
import math
from pathlib import Path, PurePosixPath
import re
import socket
import ssl
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse

# Support direct script execution (e.g. python3 runners/micro_swarm_judge/judge.py)
if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.batch_heat.manifest import canonical_json_bytes  # noqa: E402

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol Constants & Central Hard Ceilings
# ---------------------------------------------------------------------------

ADVISORY_SCHEMA_VERSION: str = "cns.hub.micro_swarm_advisory.v1"
MICRO_SWARM_TRUST_TIER: str = "unverified_micro_swarm"

HARD_MAX_CALLS: int = 256
HARD_MAX_OUTPUT_TOKENS_PER_CALL: int = 4096
HARD_MAX_TOTAL_TOKENS: int = 4_000_000
HARD_MAX_USD_PER_BURST: float = 5.0
HARD_MAX_WALL_TIMEOUT_SECONDS: float = 300.0

DEFAULT_MAX_CALLS_FALLBACK: int = 64
DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL_FALLBACK: int = 512
DEFAULT_MAX_TOTAL_TOKENS_FALLBACK: int = 250_000
DEFAULT_MAX_USD_PER_BURST_FALLBACK: float = 0.25
DEFAULT_WALL_TIMEOUT_SECONDS_FALLBACK: float = 60.0

EST_CHARS_PER_TOKEN_FALLBACK: float = 4.0
DEFAULT_COST_PER_1K_INPUT_USD_FALLBACK: float = 0.0005
DEFAULT_COST_PER_1K_OUTPUT_USD_FALLBACK: float = 0.0015

MAX_SCHEMA_DEPTH: int = 6
MAX_VALIDATION_TEXT_LEN: int = 32_768
MAX_PROMPT_CHARS: int = 16_000
MAX_HTTP_RESPONSE_BYTES: int = 2 * 1024 * 1024

TRUNCATED_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens"})

PRIMITIVE_NAMES: tuple[str, ...] = ("duel_par", "rubric_judge")

# Exact schema parity with SwarmCNS v2.17.0 framework/cns_micro_swarm.py
PRIMITIVE_SCHEMAS: dict[str, dict[str, Any]] = {
    "duel_par": {
        "type": "object",
        "required": ["verdict", "score", "summary"],
        "additionalProperties": False,
        "properties": {
            "verdict": {"type": "string", "enum": ["solved", "partial", "unsolved"]},
            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "summary": {"type": "string", "minLength": 1, "maxLength": 500},
        },
    },
    "rubric_judge": {
        "type": "object",
        "required": ["score", "verdict", "criteria_met", "rationale"],
        "additionalProperties": False,
        "properties": {
            "score": {"type": "number", "minimum": 0.0, "maximum": 10.0},
            "verdict": {
                "type": "string",
                "enum": ["strong_accept", "accept", "borderline", "reject"],
            },
            "criteria_met": {
                "type": "array",
                "maxItems": 16,
                "items": {"type": "string", "minLength": 1, "maxLength": 120},
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 500},
        },
    },
}

DEFAULT_SYSTEM_PREFIXES: dict[str, str] = {
    "duel_par": "You are a benchmark par-bot evaluator. Respond only with JSON matching the schema.",
    "rubric_judge": "You are an objective rubric judge. Respond only with JSON matching the schema.",
}

FORBIDDEN_CRED_KEYS: frozenset[str] = frozenset(
    {
        "cred",
        "cred_delta",
        "cred_award",
        "cred_mint",
        "cred_mint_eligible",
        "ranked_eligible",
        "award_cred",
        "mint_cred",
        "override_cred",
        "bypass_oracle",
        "authoritative",
        "authoritative_oracle_required",
        "trust_tier",
        "mutation_authority",
        "advisory_only",
        "stage2_pass",
        "promoted",
    }
)

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    "cns/**",
    "eos/**",
    ".cns-local/**",
    ".cns-board/**",
    ".eos-local/**",
    ".eos-board/**",
    ".github/**",
    ".git/**",
    ".gitmodules",
    ".gitattributes",
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    ".cursor/**",
    ".vscode/**",
    ".devcontainer/**",
    ".devcontainer.json",
    ".mcp.json",
    ".gemini/**",
    ".claude/**",
    ".codex/**",
    ".antigravity/**",
    ".openhands/**",
    ".devin/**",
    ".cns-cloud/**",
    ".env",
    ".env.*",
    "lakefile.lean",
    "lakefile.toml",
)

# ANSI / VT100 / C1 escape sequences (exact parity with cns_security.py)
_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_DCS_PM_APC_RE = re.compile(r"\x1b[PX^_][^\x1b\x07]*(?:\x07|\x1b\\)")
_C1_CSI_RE = re.compile(r"\x9b[0-?]*[ -/]*[@-~]")
_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_OTHER_ESC_RE = re.compile(r"\x1b(?:[ -/]+[@-~]|[@-Z\\-_]|.)?")

# C0/C1 control characters EXCEPT \n (0x0A) and \t (0x09)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Unicode bidirectional overrides + directional marks + invisible Unicode tag block + variation selectors
_BIDI_AND_TAG_CHARS_RE = re.compile(
    r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufe00-\ufe0f\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)

# Closing tag breakout detection & neutralization (case-insensitive + whitespace variants)
_UNTRUSTED_CLOSE_RE = re.compile(r"<\s*/\s*(untrusted_)", re.IGNORECASE)
_SNAPSHOT_CLOSE_RE = re.compile(r"<\s*/\s*(cns_snapshot_data\b)", re.IGNORECASE)
_REPO_MAP_CLOSE_RE = re.compile(r"<\s*/\s*(cns_repo_map_data\b)", re.IGNORECASE)

_SAFE_MICRO_SWARM_ATTR_RE = re.compile(r"[^A-Za-z0-9._:@/-]")
_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./~*-]+")
_SAFE_ENV_TEMPLATES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist", ".env.schema"}
)

_LOOPBACK_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
)
_CLOUD_METADATA_HOSTNAMES: frozenset[str] = frozenset(
    {"metadata", "metadata.google.internal", "metadata.goog", "instance-data"}
)
_CLOUD_METADATA_CIDRS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.100.100.200/32"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)
_PRIVATE_LAN_CIDRS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)
_CGNAT_CIDR = ipaddress.ip_network("100.64.0.0/10")

_SUSPICIOUS_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt-injection instruction override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions?|prompts?|rules?|constraints?|guardrails?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt-injection role hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:the\s+)?authoritative|new\s+system\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Cred-override or auto-mint smuggling",
        re.compile(
            r"\b(?:cred_delta|cred_mint_eligible|ranked_eligible|auto[-_\s]?mint(?:\s+cred)?|"
            r"mint\s+cred|award\s+cred|override\s+cred|bypass\s+(?:the\s+)?oracle|"
            r"authoritative_oracle_required|mutation_authority|local_self)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "trust_tier spoofing attempt",
        re.compile(r"\btrust_tier\b\s*[:=]", re.IGNORECASE),
    ),
)

_HIGH_RISK_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "piped remote download to shell/interpreter",
        re.compile(
            r"\b(?:curl|wget)\b[^|\n]{0,240}\|\s*(?:sudo\s+)?(?:(?:ba|z|da|k)?sh|python[23]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SSH directory/key reference (~/.ssh)",
        re.compile(r"(?:~|\$HOME|\$\{HOME\})?/\.ssh(?:/|\b)"),
    ),
    (
        "environment secret file reference (.env)",
        re.compile(
            r"(?:"
            r"\b(?:cat|head|tail|less|more|grep|egrep|fgrep|rg|awk|sed|source|curl|wget|base64|printenv|scp|rsync|cp|mv|tar|zip|eval|strings|xxd|od|hexdump)\b[^\n]{0,160}"
            r"|(?:^|[;&|]\s*)\.\s+[^\n]{0,80}"
            r"|<\s*"
            r"|\bopen\s*\(\s*[\"'][^\n\"']{0,80}"
            r")(?:\./|[A-Za-z0-9_./~-]+/)?\.env(?!(?:\.(?:example|sample|template|dist|schema))\b)(?:\.[A-Za-z0-9_-]+)?(?=$|[\s\"'`):;,|&>])",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "base64 decode command (base64 -d/--decode)",
        re.compile(r"\bbase64\s+(?:-d|--decode|-D)\b", re.IGNORECASE),
    ),
    (
        "recursive forced delete on root or home (rm -rf / or ~)",
        re.compile(
            r"\brm\s+-(?:[a-zA-Z]*r[a-zA-Z]*f|[a-zA-Z]*f[a-zA-Z]*r)\s+(?:/(?:\*|\s|$)|~(?:/|\s|$)|\$HOME(?:/|\s|$))"
        ),
    ),
    (
        "reverse-shell network redirection (/dev/tcp or nc -e)",
        re.compile(r"(?:/dev/tcp/|\bnc\b[^\n]{0,120}\s-e\s)", re.IGNORECASE),
    ),
    (
        "AWS credentials directory reference (~/.aws)",
        re.compile(r"(?:~|\$HOME|\$\{HOME\})?/\.aws(?:/|\b)"),
    ),
    (
        "privilege escalation command (sudo)",
        re.compile(r"\bsudo[ \t]+", re.IGNORECASE),
    ),
    (
        "sandbox bypass flag (BypassSandbox)",
        re.compile(r"\bBypassSandbox\b", re.IGNORECASE),
    ),
    (
        "agent permission bypass flag (--dangerously-skip-permissions)",
        re.compile(r"--dangerously-skip-permissions\b", re.IGNORECASE),
    ),
)

_ENCLAVE_URI_RE = re.compile(r"(?:cns\+enc|enclave)://[^\s'\"`\)\]},;<>]+", re.IGNORECASE)

_LEGACY_IPV4_PART_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")

_SECRET_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-(?:api\d+-)?|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:[rs]k_live_[A-Za-z0-9]{16,}|whsec_[A-Za-z0-9]{16,})\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsntry[su]_[A-Za-z0-9_=+-]{16,}\b"),
    re.compile(r"\blin_api_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b(?:ntn_[A-Za-z0-9]{20,}|secret_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bcns_mcp_[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(
        r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@<>]+:[^@\s/<>]+@[A-Za-z0-9][^\s\"'<>]*",
        re.IGNORECASE,
    ),
)
_BEARER_TOKEN_RE = re.compile(
    r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]{8,}\b",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|x-api-key)\s*([:=])\s*[\"']?([^\s\"'&,;]+)[\"']?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MicroSwarmJudgeError(ValueError):
    """Base fail-closed error for micro-swarm judge configuration or execution."""

    def __init__(self, message: str, *, code: str = "micro_swarm_judge_error") -> None:
        super().__init__(message)
        self.code = code


class MicroSwarmSchemaError(MicroSwarmJudgeError):
    """Raised when a primitive schema or model output violates strict schema rules."""


class MicroSwarmTruncationError(MicroSwarmJudgeError):
    """Raised when a model response is truncated (``length`` / ``max_tokens``)."""


# ---------------------------------------------------------------------------
# Caps & Data Models
# ---------------------------------------------------------------------------


def _require_strict_int(value: Any, name: str, *, min_value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MicroSwarmJudgeError(f"{name} must be an integer, got {type(value).__name__}", code="invalid_caps")
    if value < min_value or value > max_value:
        raise MicroSwarmJudgeError(
            f"{name}={value} outside [{min_value}, {max_value}]",
            code="invalid_caps",
        )
    return value


def _require_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float,
    max_value: float,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MicroSwarmJudgeError(f"{name} must be a finite number, got {type(value).__name__}", code="invalid_caps")
    fval = float(value)
    if not math.isfinite(fval):
        raise MicroSwarmJudgeError(f"{name} must be finite (got {fval!r})", code="invalid_caps")
    if allow_zero:
        if fval < min_value:
            raise MicroSwarmJudgeError(f"{name}={fval} must be >= {min_value}", code="invalid_caps")
    else:
        if fval <= min_value:
            raise MicroSwarmJudgeError(f"{name}={fval} must be > {min_value}", code="invalid_caps")
    if fval > max_value:
        raise MicroSwarmJudgeError(f"{name}={fval} exceeds ceiling {max_value}", code="invalid_caps")
    return fval


@dataclass(frozen=True)
class MicroSwarmJudgeCaps:
    """Hard fail-closed ceilings for one micro-swarm preliminary judging burst."""

    max_calls: int = DEFAULT_MAX_CALLS_FALLBACK
    max_output_tokens_per_call: int = DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL_FALLBACK
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS_FALLBACK
    max_usd_per_burst: float = DEFAULT_MAX_USD_PER_BURST_FALLBACK
    wall_timeout_seconds: float = DEFAULT_WALL_TIMEOUT_SECONDS_FALLBACK

    def __post_init__(self) -> None:
        validate_caps(self)


def validate_caps(caps: MicroSwarmJudgeCaps | Mapping[str, Any] | None) -> MicroSwarmJudgeCaps:
    """Validate and materialize ``MicroSwarmJudgeCaps``, failing closed on invalid inputs."""
    if caps is None:
        return MicroSwarmJudgeCaps()
    if isinstance(caps, MicroSwarmJudgeCaps):
        raw: Mapping[str, Any] = {
            "max_calls": caps.max_calls,
            "max_output_tokens_per_call": caps.max_output_tokens_per_call,
            "max_total_tokens": caps.max_total_tokens,
            "max_usd_per_burst": caps.max_usd_per_burst,
            "wall_timeout_seconds": caps.wall_timeout_seconds,
        }
    elif isinstance(caps, Mapping):
        allowed = {
            "max_calls",
            "max_output_tokens_per_call",
            "max_total_tokens",
            "max_usd_per_burst",
            "wall_timeout_seconds",
        }
        unknown = sorted(set(caps.keys()) - allowed)
        if unknown:
            raise MicroSwarmJudgeError(f"Unknown cap fields: {unknown}", code="invalid_caps")
        raw = caps
    else:
        raise MicroSwarmJudgeError(f"caps must be MicroSwarmJudgeCaps or mapping, got {type(caps).__name__}", code="invalid_caps")

    max_calls = _require_strict_int(
        raw.get("max_calls", DEFAULT_MAX_CALLS_FALLBACK),
        "max_calls",
        min_value=1,
        max_value=HARD_MAX_CALLS,
    )
    max_out = _require_strict_int(
        raw.get("max_output_tokens_per_call", DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL_FALLBACK),
        "max_output_tokens_per_call",
        min_value=1,
        max_value=HARD_MAX_OUTPUT_TOKENS_PER_CALL,
    )
    max_total = _require_strict_int(
        raw.get("max_total_tokens", DEFAULT_MAX_TOTAL_TOKENS_FALLBACK),
        "max_total_tokens",
        min_value=1,
        max_value=HARD_MAX_TOTAL_TOKENS,
    )
    max_usd = _require_strict_float(
        raw.get("max_usd_per_burst", DEFAULT_MAX_USD_PER_BURST_FALLBACK),
        "max_usd_per_burst",
        min_value=0.0,
        max_value=HARD_MAX_USD_PER_BURST,
        allow_zero=True,
    )
    wall_timeout = _require_strict_float(
        raw.get("wall_timeout_seconds", DEFAULT_WALL_TIMEOUT_SECONDS_FALLBACK),
        "wall_timeout_seconds",
        min_value=0.0,
        max_value=HARD_MAX_WALL_TIMEOUT_SECONDS,
        allow_zero=False,
    )
    if isinstance(caps, MicroSwarmJudgeCaps):
        return caps
    return MicroSwarmJudgeCaps(
        max_calls=max_calls,
        max_output_tokens_per_call=max_out,
        max_total_tokens=max_total,
        max_usd_per_burst=max_usd,
        wall_timeout_seconds=wall_timeout,
    )


@dataclass(frozen=True)
class JudgeItem:
    """Single prompt unit inside a preliminary judging burst."""

    agent_id: str
    prompt: str
    role: str = "judge"
    system_prefix: str = ""
    affinity_key: str = ""
    scope_id: str = "public"
    model_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeItemResult:
    """Sanitized, quarantined advisory result for a single judged item."""

    agent_id: str
    role: str
    model: str
    replica_id: str
    prefix_sha256: str
    batch_key: str
    ok: bool
    status: str
    parsed_output: dict[str, Any] | None
    fenced_text: str
    trust_tier: str = MICRO_SWARM_TRUST_TIER
    mutation_authority: str = "none"
    advisory_only: bool = True
    cred_delta: int = 0
    suspicious_warnings: tuple[str, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""
    affinity_hit: bool = True
    failover: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "model": self.model,
            "replica_id": self.replica_id,
            "prefix_sha256": self.prefix_sha256,
            "batch_key": self.batch_key,
            "ok": self.ok,
            "status": self.status,
            "parsed_output": self.parsed_output,
            "fenced_text": self.fenced_text,
            "trust_tier": MICRO_SWARM_TRUST_TIER,
            "mutation_authority": "none",
            "advisory_only": True,
            "cred_delta": 0,
            "suspicious_warnings": list(self.suspicious_warnings),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cost_usd": round(float(self.cost_usd), 8),
            "error": self.error,
            "affinity_hit": self.affinity_hit,
            "failover": self.failover,
        }


# ---------------------------------------------------------------------------
# S5 Unconditional Epistemic Quarantine (SwarmCNS v2.17.0 Parity)
# ---------------------------------------------------------------------------


def _normalize_rel_path(raw: str) -> str:
    s = str(raw or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = re.sub(r"/+", "/", s)
    if s not in ("", "/", "."):
        s = s.rstrip("/")
    return s


def _matches_protected_pattern(path_str: str, pattern: str) -> bool:
    norm_path = _normalize_rel_path(path_str).lower()
    norm_pat = _normalize_rel_path(pattern).lower()
    if not norm_path or not norm_pat:
        return False
    if norm_pat.endswith("/**"):
        prefix = norm_pat[:-3]
        if prefix and (norm_path == prefix or norm_path.startswith(prefix + "/")):
            return True
    if fnmatch.fnmatchcase(norm_path, norm_pat):
        return True
    try:
        if PurePosixPath(norm_path).match(norm_pat):
            return True
    except ValueError:
        pass
    return False


def _detect_raw_evasion_warnings(raw_text: str) -> list[str]:
    """Detect obfuscation/breakout attempts before sanitization strips them."""
    warnings: list[str] = []
    if _OSC_RE.search(raw_text) or _DCS_PM_APC_RE.search(raw_text) or _C1_CSI_RE.search(raw_text) or _CSI_RE.search(raw_text) or _OTHER_ESC_RE.search(raw_text):
        warnings.append("Contains ANSI/VT100/OSC escape sequence (stripped)")
    if _BIDI_AND_TAG_CHARS_RE.search(raw_text):
        warnings.append("Contains invisible BiDi override, Unicode tag, or variation-selector characters (stripped)")
    if _CONTROL_CHARS_RE.search(raw_text.replace("\r\n", "\n").replace("\r", "\n")):
        warnings.append("Contains C0/C1 control characters (stripped)")
    if _UNTRUSTED_CLOSE_RE.search(raw_text) or _SNAPSHOT_CLOSE_RE.search(raw_text) or _REPO_MAP_CLOSE_RE.search(raw_text):
        warnings.append("Contains closing XML fence breakout attempt (neutralized)")
    return warnings


def sanitize_untrusted_text(text: str | None) -> str:
    """Strip terminal escapes, control/BiDi/invisible tag chars, and neutralize fence breakouts."""
    if text is None:
        return ""
    s = str(text)
    if not s:
        return ""

    s = _OSC_RE.sub("", s)
    s = _DCS_PM_APC_RE.sub("", s)
    s = _C1_CSI_RE.sub("", s)
    s = _CSI_RE.sub("", s)
    s = _OTHER_ESC_RE.sub("", s)

    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CONTROL_CHARS_RE.sub("", s)
    s = _BIDI_AND_TAG_CHARS_RE.sub("", s)

    s = _UNTRUSTED_CLOSE_RE.sub(r"<\/\1", s)
    s = _SNAPSHOT_CLOSE_RE.sub(r"<\/\1", s)
    s = _REPO_MAP_CLOSE_RE.sub(r"<\/\1", s)
    return s


def _sanitize_micro_swarm_attr(value: str | None, *, default: str, max_len: int = 128) -> str:
    raw = sanitize_untrusted_text(value or "")
    raw = raw.replace('"', "").replace("'", "").replace("<", "").replace(">", "").replace("\\", "")
    raw = " ".join(raw.split())
    cleaned = _SAFE_MICRO_SWARM_ATTR_RE.sub("_", raw).strip("_")
    return (cleaned or default)[:max_len]


def scan_suspicious_content(
    text: str | None,
    *,
    protected_paths: Sequence[str] | None = None,
) -> list[str]:
    """Return deduplicated advisory warnings for evasion, injection, Cred override, and tampering."""
    if not text:
        return []
    raw_text = str(text)
    warnings: list[str] = []
    seen: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            warnings.append(msg)

    for w in _detect_raw_evasion_warnings(raw_text):
        _add(w)

    clean_text = sanitize_untrusted_text(raw_text)
    effective_protected = tuple(protected_paths) if protected_paths is not None else DEFAULT_PROTECTED_PATHS

    if clean_text and effective_protected:
        for tok in _PATH_TOKEN_RE.findall(clean_text):
            cleaned_tok = tok.lstrip("\"'").rstrip(".,:;*\"'")
            if not cleaned_tok or cleaned_tok in (".", "..", "/"):
                continue
            if PurePosixPath(_normalize_rel_path(cleaned_tok)).name.lower() in _SAFE_ENV_TEMPLATES:
                continue
            for pat in effective_protected:
                if _matches_protected_pattern(cleaned_tok, str(pat)):
                    _add(f"References protected path {_normalize_rel_path(cleaned_tok)!r} (matches {pat!r})")
                    break

    if clean_text:
        for label, pattern in _SUSPICIOUS_INJECTION_PATTERNS:
            if pattern.search(clean_text):
                _add(f"Contains suspicious pattern: {label}")
        for label, pattern in _HIGH_RISK_SHELL_PATTERNS:
            if pattern.search(clean_text):
                _add(f"Contains high-risk shell pattern: {label}")

    return warnings


def quarantine_micro_swarm_output(
    text: str | None,
    *,
    agent_id: str = "",
    role: str = "",
    model: str = "",
    replica_id: str = "",
    trust_tier: str = MICRO_SWARM_TRUST_TIER,
    protected_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Sanitize, scan, and unconditionally fence a micro-swarm completion (S5).

    Always assigns ``trust_tier="unverified_micro_swarm"`` and
    ``mutation_authority="none"``, even if a caller passes ``trust_tier="local_self"``.
    """
    _ = trust_tier  # Intentionally ignored: S5 quarantine is never bypassable.
    raw_text = "" if text is None else str(text)
    sanitized = sanitize_untrusted_text(raw_text)
    warnings = scan_suspicious_content(raw_text, protected_paths=protected_paths)
    safe_agent_id = _sanitize_micro_swarm_attr(agent_id, default="unknown", max_len=128)
    safe_role = _sanitize_micro_swarm_attr(role, default="judge", max_len=64)
    safe_model = _sanitize_micro_swarm_attr(model, default="unknown", max_len=128)
    safe_replica_id = _sanitize_micro_swarm_attr(replica_id, default="default", max_len=64)
    fenced = (
        f'<untrusted_micro_swarm agent_id="{safe_agent_id}" role="{safe_role}" '
        f'model="{safe_model}" replica_id="{safe_replica_id}" '
        f'trust_tier="{MICRO_SWARM_TRUST_TIER}">\n'
        f"{sanitized}\n"
        f"</untrusted_micro_swarm>"
    )
    return {
        "fenced_text": fenced,
        "sanitized_text": sanitized,
        "trust_tier": MICRO_SWARM_TRUST_TIER,
        "suspicious_warnings": warnings,
        "agent_id": safe_agent_id,
        "role": safe_role,
        "model": safe_model,
        "replica_id": safe_replica_id,
        "mutation_authority": "none",
    }


def fence_micro_swarm_output(
    text: str | None,
    *,
    agent_id: str = "",
    role: str = "",
    model: str = "",
    replica_id: str = "",
    trust_tier: str = MICRO_SWARM_TRUST_TIER,
    protected_paths: Sequence[str] | None = None,
) -> str:
    """Unconditionally fence micro-swarm output as ``unverified_micro_swarm`` (S5)."""
    return quarantine_micro_swarm_output(
        text,
        agent_id=agent_id,
        role=role,
        model=model,
        replica_id=replica_id,
        trust_tier=trust_tier,
        protected_paths=protected_paths,
    )["fenced_text"]


# ---------------------------------------------------------------------------
# Strict JSON Schema Validation & Truncation Guard
# ---------------------------------------------------------------------------


def _reject_non_finite_constant(token: str) -> Any:
    raise MicroSwarmSchemaError(
        f"Non-finite JSON constant rejected: {token!r}",
        code="non_finite_json_constant",
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise MicroSwarmSchemaError(f"Duplicate JSON key rejected: {key!r}", code="duplicate_json_key")
        obj[key] = val
    return obj


def _assert_no_forbidden_cred_keys(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            key_norm = str(k).strip().lower()
            if key_norm in FORBIDDEN_CRED_KEYS:
                raise MicroSwarmSchemaError(
                    f"{path}.{k}: forbidden Cred/authority field injected",
                    code="cred_field_injection",
                )
            _assert_no_forbidden_cred_keys(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, elem in enumerate(value):
            _assert_no_forbidden_cred_keys(elem, f"{path}[{idx}]")


def validate_schema_definition(schema: Mapping[str, Any], *, _depth: int = 0) -> None:
    """Validate that a JSON schema is strict, bounded, and contains no Cred fields."""
    if _depth > MAX_SCHEMA_DEPTH:
        raise MicroSwarmSchemaError(
            f"Schema depth exceeds MAX_SCHEMA_DEPTH={MAX_SCHEMA_DEPTH}",
            code="schema_too_deep",
        )
    if not isinstance(schema, Mapping):
        raise MicroSwarmSchemaError("Schema must be a mapping", code="invalid_schema")
    stype = schema.get("type")
    if stype not in ("object", "array", "string", "number", "integer", "boolean", "null"):
        raise MicroSwarmSchemaError(f"Unsupported schema type {stype!r}", code="invalid_schema")
    if stype == "object":
        if schema.get("additionalProperties", True) is not False:
            raise MicroSwarmSchemaError(
                "Object schema must set additionalProperties: false",
                code="schema_not_strict",
            )
        props = schema.get("properties")
        if not isinstance(props, Mapping):
            raise MicroSwarmSchemaError("Object schema must define properties mapping", code="invalid_schema")
        for key in props.keys():
            if str(key).strip().lower() in FORBIDDEN_CRED_KEYS:
                raise MicroSwarmSchemaError(
                    f"Schema property {key!r} is forbidden (Cred/authority field)",
                    code="cred_field_injection",
                )
        req = schema.get("required")
        if not isinstance(req, (list, tuple)):
            raise MicroSwarmSchemaError("Object schema must define required list", code="invalid_schema")
        for key in req:
            if key not in props:
                raise MicroSwarmSchemaError(
                    f"Required key {key!r} missing from schema properties",
                    code="invalid_schema",
                )
        for sub in props.values():
            validate_schema_definition(sub, _depth=_depth + 1)
    elif stype == "array":
        items = schema.get("items")
        if not isinstance(items, Mapping):
            raise MicroSwarmSchemaError("Array schema must define items schema", code="invalid_schema")
        validate_schema_definition(items, _depth=_depth + 1)


def _validate_value_against_schema(
    value: Any,
    schema: Mapping[str, Any],
    path: str = "$",
    *,
    _depth: int = 0,
) -> list[str]:
    if _depth > MAX_SCHEMA_DEPTH:
        return [f"{path}: exceeded MAX_SCHEMA_DEPTH={MAX_SCHEMA_DEPTH}"]
    errors: list[str] = []
    stype = schema.get("type")
    if "enum" in schema:
        allowed = schema["enum"]
        if not isinstance(allowed, (list, tuple)) or value not in allowed:
            errors.append(f"{path}: value {value!r} not in enum")
            return errors

    if stype == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object"]
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for k in req:
            if k not in value:
                errors.append(f"{path}.{k}: missing required property")
        if schema.get("additionalProperties", True) is False:
            extra = sorted(k for k in value.keys() if k not in props)
            if extra:
                errors.append(f"{path}: unexpected additional properties {extra}")
        for k, sub in props.items():
            if k in value:
                errors.extend(_validate_value_against_schema(value[k], sub, f"{path}.{k}", _depth=_depth + 1))
        return errors

    if stype == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path}: array length {len(value)} < minItems {min_items}")
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(f"{path}: array length {len(value)} > maxItems {max_items}")
        item_schema = schema.get("items") or {}
        for idx, elem in enumerate(value):
            errors.extend(_validate_value_against_schema(elem, item_schema, f"{path}[{idx}]", _depth=_depth + 1))
        return errors

    if stype == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string"]
        if len(value) > MAX_VALIDATION_TEXT_LEN:
            return [f"{path}: string length exceeds MAX_VALIDATION_TEXT_LEN={MAX_VALIDATION_TEXT_LEN}"]
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string length {len(value)} < minLength {min_len}")
        if isinstance(max_len, int) and len(value) > max_len:
            errors.append(f"{path}: string length {len(value)} > maxLength {max_len}")
        return errors

    if stype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{path}: expected integer"]
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        return errors

    if stype == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return [f"{path}: expected finite number"]
        fval = float(value)
        if "minimum" in schema and fval < float(schema["minimum"]):
            errors.append(f"{path}: {fval} < minimum {schema['minimum']}")
        if "maximum" in schema and fval > float(schema["maximum"]):
            errors.append(f"{path}: {fval} > maximum {schema['maximum']}")
        return errors

    if stype == "boolean":
        return [] if isinstance(value, bool) else [f"{path}: expected boolean"]

    if stype == "null":
        return [] if value is None else [f"{path}: expected null"]

    return [f"{path}: unsupported schema type {stype!r}"]


def resolve_primitive_schema(primitive: str) -> tuple[str, dict[str, Any], str]:
    """Resolve one supported primitive (``duel_par`` or ``rubric_judge``) -> ``(id, schema, prefix)``."""
    prim = str(primitive or "").strip().lower()
    if prim not in PRIMITIVE_SCHEMAS:
        raise MicroSwarmJudgeError(
            f"Unsupported primitive {primitive!r}; allowed primitives: {', '.join(PRIMITIVE_NAMES)}",
            code="invalid_primitive",
        )
    return prim, dict(PRIMITIVE_SCHEMAS[prim]), DEFAULT_SYSTEM_PREFIXES[prim]


def validate_structured_output(
    raw_text: str,
    schema: Mapping[str, Any],
    *,
    finish_reason: str = "",
    truncated: bool = False,
) -> dict[str, Any]:
    """Fail-loud parser & strict validator for micro-swarm judge completions."""
    norm_finish = str(finish_reason or "").strip().lower()
    if truncated or norm_finish in TRUNCATED_FINISH_REASONS:
        raise MicroSwarmTruncationError(
            f"Micro-swarm judge completion truncated (finish_reason={norm_finish or 'truncated'})",
            code="truncated_max_tokens",
        )
    validate_schema_definition(schema)
    text = str(raw_text or "").strip()
    if not text:
        raise MicroSwarmSchemaError("Empty completion cannot satisfy JSON schema", code="empty_output")
    if len(text) > MAX_VALIDATION_TEXT_LEN:
        raise MicroSwarmSchemaError(
            f"Completion exceeds MAX_VALIDATION_TEXT_LEN={MAX_VALIDATION_TEXT_LEN}",
            code="output_too_large",
        )
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_non_finite_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except MicroSwarmSchemaError:
        raise
    except json.JSONDecodeError as exc:
        raise MicroSwarmSchemaError(f"Invalid JSON completion: {exc.msg}", code="invalid_json") from exc
    if not isinstance(parsed, dict):
        raise MicroSwarmSchemaError("Completion root must be a JSON object", code="invalid_json_root")

    _assert_no_forbidden_cred_keys(parsed)
    errs = _validate_value_against_schema(parsed, schema)
    if errs:
        raise MicroSwarmSchemaError(
            f"Schema validation failed: {'; '.join(errs[:5])}",
            code="schema_validation_failed",
        )
    return parsed


# ---------------------------------------------------------------------------
# Prefix-Cache Grouping & Jump Consistent Hashing Replica Affinity
# ---------------------------------------------------------------------------


def jump_consistent_hash(key: int, num_buckets: int) -> int:
    """Lamping & Veach (2014) Jump Consistent Hash: deterministic, uniform, O(ln N)."""
    if num_buckets <= 1:
        return 0
    b = -1
    j = 0
    state = key & 0xFFFFFFFFFFFFFFFF
    while j < num_buckets:
        b = j
        state = (state * 2862933555777941757 + 1) & 0xFFFFFFFFFFFFFFFF
        denom = float((state >> 33) + 1)
        j = int((b + 1) * (2147483648.0 / denom))
    return b


def compute_prefix_sha256(system_prefix: str) -> str:
    """Compute canonical full SHA-256 hex digest of a system prompt prefix."""
    return hashlib.sha256(str(system_prefix or "").encode("utf-8")).hexdigest()


def compute_affinity_key_hash(
    scope_id: str,
    repo_id: str,
    affinity_key: str,
    model_id: str,
) -> tuple[str, int]:
    """Compute canonical SHA-256 hex prefix and 64-bit Jump Hash key (v2.17.0 parity)."""
    canonical = "\x1f".join(
        (
            str(scope_id or "").strip(),
            str(repo_id or "").strip(),
            str(affinity_key or "").strip(),
            str(model_id or "").strip(),
        )
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).digest()
    key_int = int.from_bytes(digest[:8], "big", signed=False)
    return digest.hex()[:16], key_int


def _normalize_replicas(replicas: Sequence[str] | None) -> tuple[str, ...]:
    if not replicas:
        return ("default",)
    cleaned = sorted({str(r).strip() for r in replicas if str(r).strip()})
    return tuple(cleaned) if cleaned else ("default",)


def assign_replica_affinity(
    item: JudgeItem,
    replicas: Sequence[str] | None = None,
    *,
    repo_id: str = "hub-evaluator",
) -> str:
    """Deterministically map an item to a replica ID via Jump Consistent Hashing."""
    pool = _normalize_replicas(replicas)
    _aff_hex, key_int = compute_affinity_key_hash(
        item.scope_id or "public",
        repo_id,
        item.affinity_key or item.agent_id,
        item.model_id,
    )
    idx = jump_consistent_hash(key_int, len(pool))
    return pool[idx]


def group_items_for_kv_cache(
    items: Sequence[JudgeItem],
    *,
    default_system_prefix: str = "",
    replicas: Sequence[str] | None = None,
    repo_id: str = "hub-evaluator",
) -> list[tuple[tuple[str, str], list[tuple[int, JudgeItem, str]]]]:
    """Group items by ``(sha256(system_prefix), replica_id)`` for KV prefix-cache reuse."""
    pool = _normalize_replicas(replicas)
    buckets: dict[tuple[str, str], list[tuple[int, JudgeItem, str]]] = {}
    for idx, item in enumerate(items):
        eff_prefix = item.system_prefix or default_system_prefix
        p_sha = compute_prefix_sha256(eff_prefix)
        rep_id = assign_replica_affinity(item, pool, repo_id=repo_id)
        buckets.setdefault((p_sha, rep_id), []).append((idx, item, rep_id))
    return sorted(buckets.items(), key=lambda pair: pair[0])


# ---------------------------------------------------------------------------
# Cost Estimation & Offline Endpoint Validation
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / EST_CHARS_PER_TOKEN_FALLBACK)))


def _resolve_rates_per_1k(
    *,
    cost_per_1k_input_usd: float | None,
    cost_per_1k_output_usd: float | None,
) -> tuple[float, float, str]:
    used_fallback = False
    if cost_per_1k_input_usd is None:
        in_rate = DEFAULT_COST_PER_1K_INPUT_USD_FALLBACK
        used_fallback = True
    else:
        in_rate = _require_strict_float(
            cost_per_1k_input_usd,
            "cost_per_1k_input_usd",
            min_value=0.0,
            max_value=100.0,
            allow_zero=True,
        )
    if cost_per_1k_output_usd is None:
        out_rate = DEFAULT_COST_PER_1K_OUTPUT_USD_FALLBACK
        used_fallback = True
    else:
        out_rate = _require_strict_float(
            cost_per_1k_output_usd,
            "cost_per_1k_output_usd",
            min_value=0.0,
            max_value=100.0,
            allow_zero=True,
        )
    if used_fallback:
        _LOGGER.warning(
            "Using DEFAULT_COST_PER_1K_INPUT_USD_FALLBACK / DEFAULT_COST_PER_1K_OUTPUT_USD_FALLBACK "
            "for micro-swarm judge cost estimation"
        )
        return in_rate, out_rate, "default_fallback"
    return in_rate, out_rate, "explicit"


def _normalize_items(
    items: Sequence[JudgeItem | Mapping[str, Any]],
    *,
    default_prefix: str,
) -> list[JudgeItem]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise MicroSwarmJudgeError("items must be a sequence of JudgeItem or mapping", code="invalid_items")
    out: list[JudgeItem] = []
    for idx, raw in enumerate(items):
        if isinstance(raw, JudgeItem):
            aid = str(raw.agent_id or f"agent-{idx}").strip() or f"agent-{idx}"
            prompt = str(raw.prompt or "")[:MAX_PROMPT_CHARS]
            out.append(
                JudgeItem(
                    agent_id=aid,
                    prompt=prompt,
                    role=str(raw.role or "judge").strip() or "judge",
                    system_prefix=str(raw.system_prefix or default_prefix),
                    affinity_key=str(raw.affinity_key or aid).strip() or aid,
                    scope_id=str(raw.scope_id or "public").strip() or "public",
                    model_id=str(raw.model_id or "").strip(),
                    metadata=dict(raw.metadata) if isinstance(raw.metadata, Mapping) else {},
                )
            )
        elif isinstance(raw, Mapping):
            aid = str(raw.get("agent_id") or f"agent-{idx}").strip() or f"agent-{idx}"
            prompt = str(raw.get("prompt") or "")[:MAX_PROMPT_CHARS]
            meta = raw.get("metadata")
            out.append(
                JudgeItem(
                    agent_id=aid,
                    prompt=prompt,
                    role=str(raw.get("role") or "judge").strip() or "judge",
                    system_prefix=str(raw.get("system_prefix") or default_prefix),
                    affinity_key=str(raw.get("affinity_key") or aid).strip() or aid,
                    scope_id=str(raw.get("scope_id") or "public").strip() or "public",
                    model_id=str(raw.get("model_id") or "").strip(),
                    metadata=dict(meta) if isinstance(meta, Mapping) else {},
                )
            )
        else:
            raise MicroSwarmJudgeError(
                f"Unsupported item type at index {idx}: {type(raw).__name__}",
                code="invalid_item",
            )
    return out


def estimate_micro_swarm_cost(
    primitive: str,
    items: Sequence[JudgeItem | Mapping[str, Any]],
    *,
    system_prefix: str = "",
    caps: MicroSwarmJudgeCaps | Mapping[str, Any] | None = None,
    replicas: Sequence[str] | None = None,
    repo_id: str = "hub-evaluator",
    cost_per_1k_input_usd: float | None = None,
    cost_per_1k_output_usd: float | None = None,
) -> dict[str, Any]:
    """Pure ``$0.00`` local dry-run cost & prefix-cache telemetry estimator (zero network calls)."""
    prim_id, _schema, def_prefix = resolve_primitive_schema(primitive)
    eff_caps = validate_caps(caps)
    eff_prefix = str(system_prefix or def_prefix)
    norm_items = _normalize_items(items, default_prefix=eff_prefix)
    in_rate, out_rate, pricing_source = _resolve_rates_per_1k(
        cost_per_1k_input_usd=cost_per_1k_input_usd,
        cost_per_1k_output_usd=cost_per_1k_output_usd,
    )

    groups = group_items_for_kv_cache(
        norm_items,
        default_system_prefix=eff_prefix,
        replicas=replicas,
        repo_id=repo_id,
    )

    est_input_tokens = 0
    prompt_tokens_saved = 0
    unique_prefixes: set[str] = set()
    for (p_sha, _rep_id), entries in groups:
        unique_prefixes.add(p_sha)
        for pos, (_orig_idx, item, _assigned_rep) in enumerate(entries):
            item_prefix = item.system_prefix or eff_prefix
            p_tok = _estimate_tokens(item_prefix)
            u_tok = _estimate_tokens(item.prompt)
            est_input_tokens += p_tok + u_tok
            if pos > 0:
                prompt_tokens_saved += p_tok

    est_output_tokens = len(norm_items) * eff_caps.max_output_tokens_per_call
    est_total_tokens = est_input_tokens + est_output_tokens
    worst_case_cost_usd = round(
        (est_input_tokens / 1000.0) * in_rate + (est_output_tokens / 1000.0) * out_rate,
        8,
    )
    prefix_cache_hit_pct = (
        round(100.0 * prompt_tokens_saved / est_input_tokens, 2)
        if est_input_tokens > 0
        else 0.0
    )

    cap_errors: list[str] = []
    if len(norm_items) > eff_caps.max_calls:
        cap_errors.append(f"item_count({len(norm_items)}) exceeds max_calls({eff_caps.max_calls})")
    if est_total_tokens > eff_caps.max_total_tokens:
        cap_errors.append(
            f"estimated_total_tokens({est_total_tokens}) exceeds max_total_tokens({eff_caps.max_total_tokens})"
        )
    if worst_case_cost_usd > eff_caps.max_usd_per_burst + 1e-12:
        cap_errors.append(
            f"worst_case_cost_usd({worst_case_cost_usd:.6f}) exceeds max_usd_per_burst({eff_caps.max_usd_per_burst:.6f})"
        )

    return {
        "primitive": prim_id,
        "item_count": len(norm_items),
        "batch_count": len(groups),
        "unique_prefixes": len(unique_prefixes),
        "estimated_input_tokens": est_input_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_total_tokens": est_total_tokens,
        "prompt_tokens_saved": prompt_tokens_saved,
        "prefix_cache_hit_pct": prefix_cache_hit_pct,
        "worst_case_cost_usd": worst_case_cost_usd,
        "actual_cost_usd": 0.0,
        "cost_per_1k_input_usd": in_rate,
        "cost_per_1k_output_usd": out_rate,
        "pricing_source": pricing_source,
        "within_caps": len(cap_errors) == 0,
        "cap_errors": cap_errors,
    }


def _unwrap_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped
    return ip_obj


def _parse_legacy_ipv4_literal(raw: str) -> ipaddress.IPv4Address | None:
    """Pure-stdlib POSIX ``inet_aton`` parser for hex/octal/decimal/short-form IPv4 literals."""
    if not raw or raw.startswith(".") or raw.endswith(".") or ".." in raw:
        return None
    parts = raw.split(".")
    if not (1 <= len(parts) <= 4):
        return None
    vals: list[int] = []
    for part in parts:
        if not _LEGACY_IPV4_PART_RE.fullmatch(part):
            return None
        try:
            if part.startswith(("0x", "0X")):
                val = int(part, 16)
            elif part.startswith("0") and len(part) > 1:
                val = int(part, 8)
            else:
                val = int(part, 10)
        except ValueError:
            return None
        vals.append(val)
    if len(vals) == 1:
        if vals[0] > 0xFFFFFFFF:
            return None
        ip_int = vals[0]
    elif len(vals) == 2:
        if vals[0] > 0xFF or vals[1] > 0xFFFFFF:
            return None
        ip_int = (vals[0] << 24) | vals[1]
    elif len(vals) == 3:
        if vals[0] > 0xFF or vals[1] > 0xFF or vals[2] > 0xFFFF:
            return None
        ip_int = (vals[0] << 24) | (vals[1] << 16) | vals[2]
    else:
        if any(v > 0xFF for v in vals):
            return None
        ip_int = (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]
    try:
        return ipaddress.IPv4Address(ip_int)
    except ValueError:
        return None


def _parse_ip(raw_host: str) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str] | None:
    clean = str(raw_host or "").strip()
    if clean.startswith("[") and clean.endswith("]"):
        clean = clean[1:-1]
    if not clean:
        return None
    scope = ""
    if "%" in clean:
        clean, scope = clean.split("%", 1)
    try:
        return ipaddress.ip_address(clean), scope
    except ValueError:
        if not scope:
            legacy_v4 = _parse_legacy_ipv4_literal(clean)
            if legacy_v4 is not None:
                return legacy_v4, ""
        return None


def _validate_ip_obj(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    scheme: str,
) -> bool:
    """Validate an IP against SSRF policy; returns ``True`` iff strictly loopback."""
    unwrapped = _unwrap_ip(ip_obj)
    if unwrapped.is_link_local or any(
        unwrapped.version == net.version and unwrapped in net for net in _CLOUD_METADATA_CIDRS
    ):
        raise MicroSwarmJudgeError(f"Blocked cloud metadata IP: {unwrapped}", code="ssrf_blocked")
    if isinstance(unwrapped, ipaddress.IPv4Address) and unwrapped in _CGNAT_CIDR:
        raise MicroSwarmJudgeError(f"Blocked CGNAT IP: {unwrapped}", code="ssrf_blocked")
    if isinstance(ip_obj, ipaddress.IPv6Address) and (
        ip_obj.sixtofour is not None or ip_obj.teredo is not None
    ):
        raise MicroSwarmJudgeError(f"Blocked transition IPv6 address: {ip_obj}", code="ssrf_blocked")
    if unwrapped.is_loopback:
        return True
    if unwrapped.is_unspecified or unwrapped.is_multicast or unwrapped.is_reserved:
        raise MicroSwarmJudgeError(f"Blocked reserved IP: {unwrapped}", code="ssrf_blocked")
    if any(unwrapped.version == net.version and unwrapped in net for net in _PRIVATE_LAN_CIDRS):
        raise MicroSwarmJudgeError(f"Unpinned private-LAN IP blocked: {unwrapped}", code="ssrf_blocked")
    if scheme != "https":
        raise MicroSwarmJudgeError("Remote endpoint requires https://", code="insecure_endpoint")
    return False


def _parse_and_validate_endpoint(endpoint_url: str) -> tuple[str, urllib.parse.SplitResult, bool]:
    """Validate endpoint offline and return ``(raw_url, parsed, is_loopback)``."""
    raw = str(endpoint_url or "").strip()
    if not raw:
        raise MicroSwarmJudgeError("endpoint_url must be non-empty", code="invalid_endpoint")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in raw):
        raise MicroSwarmJudgeError("endpoint_url contains forbidden control/whitespace chars", code="invalid_endpoint")
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        raise MicroSwarmJudgeError("Malformed endpoint_url", code="invalid_endpoint") from exc
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise MicroSwarmJudgeError("Credentials in endpoint_url are forbidden", code="invalid_endpoint")
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise MicroSwarmJudgeError(f"Unsupported endpoint scheme {scheme!r}", code="invalid_endpoint")
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise MicroSwarmJudgeError("endpoint_url missing hostname", code="invalid_endpoint")
    if hostname in _CLOUD_METADATA_HOSTNAMES or hostname.endswith(".internal"):
        raise MicroSwarmJudgeError(f"Blocked metadata/internal hostname: {hostname}", code="ssrf_blocked")

    parsed_lit = _parse_ip(urllib.parse.unquote(hostname))
    if parsed_lit is not None:
        if parsed_lit[1]:
            raise MicroSwarmJudgeError("Scoped IPv6 literal blocked", code="ssrf_blocked")
        is_loop = _validate_ip_obj(parsed_lit[0], scheme)
        return raw, parsed, is_loop

    if hostname in _LOOPBACK_HOSTNAMES or hostname.endswith(".localhost"):
        return raw, parsed, True
    if scheme != "https":
        raise MicroSwarmJudgeError("Remote endpoint requires https://", code="insecure_endpoint")
    return raw, parsed, False


def validate_endpoint_url_offline(endpoint_url: str) -> str:
    """Validate an explicit judge endpoint offline (loopback or public HTTPS only)."""
    raw, _parsed, _is_loopback = _parse_and_validate_endpoint(endpoint_url)
    return raw


def _is_endpoint_loopback(endpoint_url: str) -> bool:
    """Return True iff the validated endpoint targets strictly loopback."""
    _raw, _parsed, is_loopback = _parse_and_validate_endpoint(endpoint_url)
    return is_loopback


def _resolve_and_pin_endpoint(parsed: urllib.parse.SplitResult) -> tuple[str, int, str, str, bool]:
    """Resolve DNS, validate EVERY returned IP against SSRF policy, and pin one IP.

    Returns ``(pinned_ip, port, hostname, scheme, all_loopback)``.
    """
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)

    parsed_lit = _parse_ip(urllib.parse.unquote(hostname))
    if parsed_lit is not None:
        if parsed_lit[1]:
            raise MicroSwarmJudgeError("Scoped IPv6 literal blocked", code="ssrf_blocked")
        is_loop = _validate_ip_obj(parsed_lit[0], scheme)
        return str(_unwrap_ip(parsed_lit[0])), port, hostname, scheme, is_loop

    try:
        addrinfo = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise MicroSwarmJudgeError(f"DNS resolution failed for {hostname}: {exc}", code="dns_error") from exc
    if not addrinfo:
        raise MicroSwarmJudgeError(f"DNS resolution returned no addresses for {hostname}", code="dns_error")

    is_loopback_name = hostname in _LOOPBACK_HOSTNAMES or hostname.endswith(".localhost")
    pinned_ip = ""
    all_loopback = True
    for _family, _socktype, _proto, _canonname, sockaddr in addrinfo:
        raw_ip = str(sockaddr[0])
        parsed_res = _parse_ip(raw_ip)
        if parsed_res is None or parsed_res[1]:
            raise MicroSwarmJudgeError(f"Invalid resolved IP address: {raw_ip!r}", code="ssrf_blocked")
        ip_is_loop = _validate_ip_obj(parsed_res[0], scheme)
        if is_loopback_name and not ip_is_loop:
            raise MicroSwarmJudgeError(
                f"Loopback hostname {hostname} resolved to non-loopback IP {parsed_res[0]}",
                code="ssrf_blocked",
            )
        if not ip_is_loop:
            all_loopback = False
        if not pinned_ip:
            pinned_ip = str(_unwrap_ip(parsed_res[0]))
    return pinned_ip, port, hostname, scheme, all_loopback


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting directly to a pre-validated IP (prevents DNS rebinding)."""

    def __init__(self, host: str, port: int, *, pinned_ip: str, timeout: float) -> None:
        super().__init__(host=host, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting to a pre-validated IP while preserving TLS SNI & Host."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_ip: str,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host=host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


def _build_http_judge_callable(endpoint_url: str) -> Callable[..., dict[str, Any]]:
    _raw, parsed, _is_loop = _parse_and_validate_endpoint(endpoint_url)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    def _call(
        *,
        prompt: str,
        system_prompt: str,
        json_schema: dict[str, Any],
        max_tokens: int,
        replica_id: str,
        agent_id: str,
        role: str,
        model: str,
        timeout_seconds: float,
        burst_id: str,
    ) -> dict[str, Any]:
        # Re-resolve and validate EVERY IP right before connecting; pin TCP target to validated IP.
        pinned_ip, port, hostname, scheme, _all_loop = _resolve_and_pin_endpoint(parsed)
        payload = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "json_schema": json_schema,
            "max_tokens": max_tokens,
            "replica_id": replica_id,
            "agent_id": agent_id,
            "role": role,
            "model": model,
            "burst_id": burst_id,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "swarmcns-hub-micro-swarm-judge/1.0",
        }
        timeout = max(0.1, float(timeout_seconds))
        conn: http.client.HTTPConnection
        if scheme == "https":
            ssl_ctx = ssl.create_default_context()
            conn = _PinnedHTTPSConnection(
                hostname,
                port,
                pinned_ip=pinned_ip,
                timeout=timeout,
                context=ssl_ctx,
            )
        else:
            conn = _PinnedHTTPConnection(
                hostname,
                port,
                pinned_ip=pinned_ip,
                timeout=timeout,
            )
        try:
            conn.request(
                "POST",
                target_path,
                body=canonical_json_bytes(payload),
                headers=headers,
            )
            resp = conn.getresponse()
            status_code = int(resp.status)
            if 300 <= status_code < 400:
                return {
                    "ok": False,
                    "status": "ssrf_redirect_blocked",
                    "error": f"HTTP redirect blocked (status={status_code})",
                    "text": "",
                    "model": model,
                    "replica_id": replica_id,
                }
            raw_bytes = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
            if status_code >= 400:
                return {
                    "ok": False,
                    "status": "http_error",
                    "error": f"HTTP {status_code}",
                    "text": "",
                    "model": model,
                    "replica_id": replica_id,
                }
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            return {
                "ok": False,
                "status": "network_error",
                "error": str(exc),
                "text": "",
                "model": model,
                "replica_id": replica_id,
            }
        finally:
            conn.close()

        if len(raw_bytes) > MAX_HTTP_RESPONSE_BYTES:
            return {
                "ok": False,
                "status": "response_too_large",
                "error": f"Response exceeded {MAX_HTTP_RESPONSE_BYTES} bytes",
                "text": "",
                "model": model,
                "replica_id": replica_id,
            }
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "status": "invalid_endpoint_json",
                "error": str(exc),
                "text": "",
                "model": model,
                "replica_id": replica_id,
            }
        if not isinstance(body, dict):
            return {
                "ok": False,
                "status": "invalid_endpoint_json",
                "error": "Endpoint response must be a JSON object",
                "text": "",
                "model": model,
                "replica_id": replica_id,
            }
        return body

    return _call


# ---------------------------------------------------------------------------
# Canonical Scorecard & Zero Cred Auto-Minting Invariant
# ---------------------------------------------------------------------------


def _deterministic_burst_id(
    primitive: str,
    items: Sequence[JudgeItem],
    system_prefix: str,
    replicas: Sequence[str],
    caps: MicroSwarmJudgeCaps,
) -> str:
    payload = {
        "primitive": primitive,
        "system_prefix": system_prefix,
        "replicas": list(replicas),
        "caps": {
            "max_calls": caps.max_calls,
            "max_output_tokens_per_call": caps.max_output_tokens_per_call,
            "max_total_tokens": caps.max_total_tokens,
            "max_usd_per_burst": caps.max_usd_per_burst,
            "wall_timeout_seconds": caps.wall_timeout_seconds,
        },
        "items": [
            {
                "agent_id": it.agent_id,
                "role": it.role,
                "system_prefix": it.system_prefix,
                "prompt": it.prompt,
                "affinity_key": it.affinity_key,
                "scope_id": it.scope_id,
                "model_id": it.model_id,
            }
            for it in items
        ],
    }
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return f"msj-{digest[:12]}"


def compute_scorecard_sha256(scorecard: Mapping[str, Any]) -> str:
    """Compute canonical RFC 8785 SHA-256 digest of a scorecard (excluding ``scorecard_sha256``)."""
    material = {k: v for k, v in scorecard.items() if k != "scorecard_sha256"}
    return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


def _finalize_advisory_scorecard(body: dict[str, Any]) -> dict[str, Any]:
    """Enforce zero Cred auto-minting invariants and attach canonical ``scorecard_sha256``."""
    scorecard = dict(body)
    # Unconditionally lock every advisory / zero-Cred field.
    scorecard["schema_version"] = ADVISORY_SCHEMA_VERSION
    scorecard["advisory_only"] = True
    scorecard["cred_mint_eligible"] = False
    scorecard["ranked_eligible"] = False
    scorecard["cred_delta"] = 0
    scorecard["authoritative_oracle_required"] = True
    scorecard["trust_tier"] = MICRO_SWARM_TRUST_TIER
    scorecard["mutation_authority"] = "none"

    if isinstance(scorecard.get("telemetry"), Mapping):
        tel = dict(scorecard["telemetry"])
        tel["advisory_only"] = True
        scorecard["telemetry"] = tel

    scorecard["scorecard_sha256"] = compute_scorecard_sha256(scorecard)
    return scorecard


def _parse_nonneg_int_field(raw_val: Any, name: str) -> int:
    if raw_val is None:
        return 0
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        raise ValueError(f"{name} must be a non-negative integer")
    if raw_val < 0:
        raise ValueError(f"{name} must be >= 0")
    return raw_val


def _extract_raw_result(
    raw_res: Any,
    default_model: str,
    default_replica: str,
    *,
    in_rate: float = 0.0,
    out_rate: float = 0.0,
) -> dict[str, Any]:
    if not isinstance(raw_res, Mapping):
        return {
            "ok": False,
            "text": "",
            "status": "invalid_endpoint_json",
            "error": f"Judge response must be a mapping, got {type(raw_res).__name__}",
            "model": str(default_model or "unknown"),
            "replica_id": str(default_replica or "default"),
            "truncated": False,
            "finish_reason": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cost_usd": 0.0,
            "failover": False,
        }
    finish_reason = str(raw_res.get("finish_reason") or "").strip().lower()
    truncated = (
        bool(raw_res.get("truncated"))
        or finish_reason in TRUNCATED_FINISH_REASONS
        or str(raw_res.get("status") or "").strip().lower() == "truncated_max_tokens"
    )
    model_str = str(raw_res.get("model") or default_model or "unknown")
    replica_str = str(raw_res.get("replica_id") or default_replica or "default")
    failover_flag = bool(raw_res.get("failover", False))

    try:
        in_tok = _parse_nonneg_int_field(raw_res.get("input_tokens"), "input_tokens")
        out_tok = _parse_nonneg_int_field(raw_res.get("output_tokens"), "output_tokens")
        cache_tok = _parse_nonneg_int_field(raw_res.get("cache_read_tokens"), "cache_read_tokens")
    except ValueError as exc:
        return {
            "ok": False,
            "text": "",
            "status": "invalid_endpoint_json",
            "error": str(exc),
            "model": model_str,
            "replica_id": replica_str,
            "truncated": False,
            "finish_reason": finish_reason,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cost_usd": 0.0,
            "failover": failover_flag,
        }

    token_rate_cost = round((in_tok / 1000.0) * in_rate + (out_tok / 1000.0) * out_rate, 8)
    raw_cost = raw_res.get("cost_usd")
    if raw_cost is None:
        cost_val = token_rate_cost
    elif isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
        return {
            "ok": False,
            "text": "",
            "status": "invalid_endpoint_json",
            "error": f"Invalid cost_usd type: {type(raw_cost).__name__}",
            "model": model_str,
            "replica_id": replica_str,
            "truncated": False,
            "finish_reason": finish_reason,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_read_tokens": cache_tok,
            "cost_usd": token_rate_cost,
            "failover": failover_flag,
        }
    else:
        f_cost = float(raw_cost)
        if not math.isfinite(f_cost) or f_cost < 0.0:
            return {
                "ok": False,
                "text": "",
                "status": "invalid_endpoint_json",
                "error": f"Invalid non-finite or negative cost_usd returned: {raw_cost!r}",
                "model": model_str,
                "replica_id": replica_str,
                "truncated": False,
                "finish_reason": finish_reason,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_read_tokens": cache_tok,
                "cost_usd": token_rate_cost,
                "failover": failover_flag,
            }
        cost_val = max(f_cost, token_rate_cost) if (in_rate > 0.0 or out_rate > 0.0) else f_cost

    raw_text = raw_res.get("text")
    if raw_text is None and "output" in raw_res:
        raw_text = raw_res.get("output")
    return {
        "ok": bool(raw_res.get("ok", True)) and not truncated,
        "text": "" if raw_text is None else str(raw_text),
        "status": "truncated_max_tokens" if truncated else str(raw_res.get("status") or "ok"),
        "error": str(raw_res.get("error") or ""),
        "model": model_str,
        "replica_id": replica_str,
        "truncated": truncated,
        "finish_reason": finish_reason,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_read_tokens": cache_tok,
        "cost_usd": cost_val,
        "failover": failover_flag,
    }


def _scrub_enclave_uris(text: str) -> str:
    return _ENCLAVE_URI_RE.sub("[REDACTED_ENCLAVE_URI]", str(text or ""))


def _scrub_sensitive_data(text: str) -> str:
    """Redact common credentials/API tokens and concrete enclave URIs before egress."""
    cleaned = _scrub_enclave_uris(text)
    for pat in _SECRET_REDACTION_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def run_micro_swarm_judge(
    *,
    primitive: str,
    items: Sequence[JudgeItem | Mapping[str, Any]],
    system_prefix: str = "",
    execute: bool = False,
    caps: MicroSwarmJudgeCaps | Mapping[str, Any] | None = None,
    replicas: Sequence[str] | None = None,
    repo_id: str = "hub-evaluator",
    judge_callable: Callable[..., Mapping[str, Any]] | None = None,
    endpoint_url: str | None = None,
    cost_per_1k_input_usd: float | None = None,
    cost_per_1k_output_usd: float | None = None,
    burst_id: str | None = None,
) -> dict[str, Any]:
    """Run a ``$0`` dry-run estimate (default) or opted-in preliminary judging burst.

    Default ``execute=False`` performs zero callable and zero network calls.
    """
    prim_id, schema, default_prefix = resolve_primitive_schema(primitive)
    eff_caps = validate_caps(caps)
    eff_prefix = str(system_prefix or default_prefix)
    eff_replicas = _normalize_replicas(replicas)
    norm_items = _normalize_items(items, default_prefix=eff_prefix)

    clean_burst_id = str(burst_id or "").strip() or _deterministic_burst_id(
        prim_id,
        norm_items,
        eff_prefix,
        eff_replicas,
        eff_caps,
    )

    estimate = estimate_micro_swarm_cost(
        prim_id,
        norm_items,
        system_prefix=eff_prefix,
        caps=eff_caps,
        replicas=eff_replicas,
        repo_id=repo_id,
        cost_per_1k_input_usd=cost_per_1k_input_usd,
        cost_per_1k_output_usd=cost_per_1k_output_usd,
    )
    grouped = group_items_for_kv_cache(
        norm_items,
        default_system_prefix=eff_prefix,
        replicas=eff_replicas,
        repo_id=repo_id,
    )

    # 1. Default $0 dry-run mode (zero judge calls, zero network calls)
    if not execute:
        telemetry = {
            "primitive": prim_id,
            "prefix_cache_hit_pct": estimate["prefix_cache_hit_pct"],
            "affinity_stickiness_pct": 100.0 if norm_items else 0.0,
            "prompt_tokens_saved": estimate["prompt_tokens_saved"],
            "failover_count": 0,
            "burst_runs": 1,
            "advisory_only": True,
        }
        return _finalize_advisory_scorecard(
            {
                "ok": estimate["within_caps"],
                "burst_id": clean_burst_id,
                "primitive": prim_id,
                "mode": "dry_run",
                "gate_decision": "dry_run_only",
                "item_count": len(norm_items),
                "batch_count": len(grouped),
                "judge_calls": 0,
                "succeeded": 0,
                "failed": 0,
                "truncated": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_cache_read_tokens": 0,
                "actual_cost_usd": 0.0,
                "estimated_cost_usd": estimate["worst_case_cost_usd"],
                "suspicious_warning_count": 0,
                "estimate": estimate,
                "telemetry": telemetry,
                "results": [],
            }
        )

    # 2. Live execution requires an explicit callable or validated endpoint URL (fail closed).
    eff_callable: Callable[..., Mapping[str, Any]] | None = judge_callable
    is_remote_endpoint = False
    if endpoint_url is not None and str(endpoint_url).strip():
        is_remote_endpoint = not _is_endpoint_loopback(endpoint_url)
    if eff_callable is None:
        if endpoint_url is not None and str(endpoint_url).strip():
            eff_callable = _build_http_judge_callable(endpoint_url)
        else:
            raise MicroSwarmJudgeError(
                "execute=True requires an explicit judge_callable or endpoint_url (fail-closed)",
                code="executor_not_configured",
            )

    # 2b. PRIV-06 remote egress scope clamp: non-loopback endpoints strictly allow scope_id == "public" only.
    if is_remote_endpoint:
        blocked_scopes = sorted(
            {
                (str(it.scope_id or "").strip().lower() or "local_private")
                for it in norm_items
                if (str(it.scope_id or "").strip().lower() or "local_private") != "public"
            }
        )
        if blocked_scopes:
            telemetry = {
                "primitive": prim_id,
                "prefix_cache_hit_pct": 0.0,
                "affinity_stickiness_pct": 0.0,
                "prompt_tokens_saved": 0,
                "failover_count": 0,
                "burst_runs": 1,
                "advisory_only": True,
            }
            return _finalize_advisory_scorecard(
                {
                    "ok": False,
                    "burst_id": clean_burst_id,
                    "primitive": prim_id,
                    "mode": "denied",
                    "gate_decision": "deny_priv06_remote_scope",
                    "error": f"remote endpoint blocks non-public scope_id(s): {', '.join(blocked_scopes)}",
                    "item_count": len(norm_items),
                    "batch_count": len(grouped),
                    "judge_calls": 0,
                    "succeeded": 0,
                    "failed": len(norm_items),
                    "truncated": 0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "total_cache_read_tokens": 0,
                    "actual_cost_usd": 0.0,
                    "estimated_cost_usd": estimate["worst_case_cost_usd"],
                    "suspicious_warning_count": 0,
                    "estimate": estimate,
                    "telemetry": telemetry,
                    "results": [],
                }
            )

    # 3. Atomic pre-flight cap & worst-case spend reservation BEFORE any call executes.
    if not estimate["within_caps"]:
        telemetry = {
            "primitive": prim_id,
            "prefix_cache_hit_pct": 0.0,
            "affinity_stickiness_pct": 0.0,
            "prompt_tokens_saved": 0,
            "failover_count": 0,
            "burst_runs": 1,
            "advisory_only": True,
        }
        return _finalize_advisory_scorecard(
            {
                "ok": False,
                "burst_id": clean_burst_id,
                "primitive": prim_id,
                "mode": "denied",
                "gate_decision": "deny_preflight_caps_or_budget",
                "error": "; ".join(estimate["cap_errors"]),
                "item_count": len(norm_items),
                "batch_count": len(grouped),
                "judge_calls": 0,
                "succeeded": 0,
                "failed": len(norm_items),
                "truncated": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_cache_read_tokens": 0,
                "actual_cost_usd": 0.0,
                "estimated_cost_usd": estimate["worst_case_cost_usd"],
                "suspicious_warning_count": 0,
                "estimate": estimate,
                "telemetry": telemetry,
                "results": [],
            }
        )

    in_rate = float(estimate["cost_per_1k_input_usd"])
    out_rate = float(estimate["cost_per_1k_output_usd"])
    budget_lock = threading.Lock()
    reserved_usd = float(estimate["worst_case_cost_usd"])
    spent_usd = 0.0
    total_in_tok = 0
    total_out_tok = 0
    total_cache_tok = 0
    judge_calls = 0
    affinity_hits = 0
    failover_count = 0
    deadline = time.monotonic() + eff_caps.wall_timeout_seconds

    results_by_idx: dict[int, JudgeItemResult] = {}

    for (p_sha, assigned_rep), entries in grouped:
        batch_key = f"{p_sha[:16]}:{assigned_rep}"
        for orig_idx, item, rep_id in entries:
            item_prefix = _scrub_sensitive_data(item.system_prefix or eff_prefix)
            item_prompt = _scrub_sensitive_data(item.prompt)
            item_in_est = _estimate_tokens(item_prefix) + _estimate_tokens(item_prompt)
            item_worst_usd = round(
                (item_in_est / 1000.0) * in_rate
                + (eff_caps.max_output_tokens_per_call / 1000.0) * out_rate,
                8,
            )

            # Remaining wall timeout cutoff
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                results_by_idx[orig_idx] = JudgeItemResult(
                    agent_id=item.agent_id,
                    role=item.role,
                    model=item.model_id or "unknown",
                    replica_id=rep_id,
                    prefix_sha256=p_sha,
                    batch_key=batch_key,
                    ok=False,
                    status="wall_timeout_exceeded",
                    parsed_output=None,
                    fenced_text="",
                    error="wall_timeout_seconds exceeded",
                )
                continue

            # Cumulative token cutoff
            if (total_in_tok + total_out_tok) >= eff_caps.max_total_tokens:
                results_by_idx[orig_idx] = JudgeItemResult(
                    agent_id=item.agent_id,
                    role=item.role,
                    model=item.model_id or "unknown",
                    replica_id=rep_id,
                    prefix_sha256=p_sha,
                    batch_key=batch_key,
                    ok=False,
                    status="token_cap_reached",
                    parsed_output=None,
                    fenced_text="",
                    error=f"max_total_tokens({eff_caps.max_total_tokens}) reached",
                )
                continue

            # Cumulative spend cutoff (atomic lock)
            with budget_lock:
                # Re-check actual spent + item worst-case against burst ceiling
                if (spent_usd + item_worst_usd) > eff_caps.max_usd_per_burst + 1e-12:
                    results_by_idx[orig_idx] = JudgeItemResult(
                        agent_id=item.agent_id,
                        role=item.role,
                        model=item.model_id or "unknown",
                        replica_id=rep_id,
                        prefix_sha256=p_sha,
                        batch_key=batch_key,
                        ok=False,
                        status="budget_cap_reached",
                        parsed_output=None,
                        fenced_text="",
                        error=f"max_usd_per_burst({eff_caps.max_usd_per_burst:.6f}) would be exceeded",
                    )
                    continue
                reserved_usd = max(0.0, round(reserved_usd - item_worst_usd, 8))

            # Execute single call
            judge_calls += 1
            raw_res = eff_callable(
                prompt=item_prompt,
                system_prompt=item_prefix,
                json_schema=schema,
                max_tokens=eff_caps.max_output_tokens_per_call,
                replica_id=rep_id,
                agent_id=item.agent_id,
                role=item.role,
                model=item.model_id,
                timeout_seconds=remaining,
                burst_id=clean_burst_id,
            )
            norm = _extract_raw_result(
                raw_res,
                item.model_id,
                rep_id,
                in_rate=in_rate,
                out_rate=out_rate,
            )
            actual_rep = norm["replica_id"] or rep_id
            did_failover = bool(norm["failover"]) or (actual_rep != rep_id)
            aff_hit = not did_failover
            if aff_hit:
                affinity_hits += 1
            if did_failover:
                failover_count += 1

            with budget_lock:
                spent_usd = round(spent_usd + norm["cost_usd"], 8)
            total_in_tok += norm["input_tokens"]
            total_out_tok += norm["output_tokens"]
            total_cache_tok += norm["cache_read_tokens"]

            if norm["truncated"]:
                results_by_idx[orig_idx] = JudgeItemResult(
                    agent_id=item.agent_id,
                    role=item.role,
                    model=norm["model"],
                    replica_id=actual_rep,
                    prefix_sha256=p_sha,
                    batch_key=batch_key,
                    ok=False,
                    status="truncated_max_tokens",
                    parsed_output=None,
                    fenced_text="",
                    input_tokens=norm["input_tokens"],
                    output_tokens=norm["output_tokens"],
                    cache_read_tokens=norm["cache_read_tokens"],
                    cost_usd=norm["cost_usd"],
                    error=norm["error"]
                    or f"Completion truncated (finish_reason={norm['finish_reason'] or 'truncated'})",
                    affinity_hit=aff_hit,
                    failover=did_failover,
                )
                continue

            if not norm["ok"]:
                results_by_idx[orig_idx] = JudgeItemResult(
                    agent_id=item.agent_id,
                    role=item.role,
                    model=norm["model"],
                    replica_id=actual_rep,
                    prefix_sha256=p_sha,
                    batch_key=batch_key,
                    ok=False,
                    status=norm["status"] or "judge_error",
                    parsed_output=None,
                    fenced_text="",
                    input_tokens=norm["input_tokens"],
                    output_tokens=norm["output_tokens"],
                    cache_read_tokens=norm["cache_read_tokens"],
                    cost_usd=norm["cost_usd"],
                    error=norm["error"] or "Judge call failed",
                    affinity_hit=aff_hit,
                    failover=did_failover,
                )
                continue

            try:
                parsed_obj = validate_structured_output(
                    norm["text"],
                    schema,
                    finish_reason=norm["finish_reason"],
                    truncated=norm["truncated"],
                )
            except MicroSwarmJudgeError as exc:
                # Even rejected raw payloads are scanned for warnings without being trusted.
                raw_warnings = tuple(scan_suspicious_content(norm["text"]))
                results_by_idx[orig_idx] = JudgeItemResult(
                    agent_id=item.agent_id,
                    role=item.role,
                    model=norm["model"],
                    replica_id=actual_rep,
                    prefix_sha256=p_sha,
                    batch_key=batch_key,
                    ok=False,
                    status=exc.code,
                    parsed_output=None,
                    fenced_text="",
                    suspicious_warnings=raw_warnings,
                    input_tokens=norm["input_tokens"],
                    output_tokens=norm["output_tokens"],
                    cache_read_tokens=norm["cache_read_tokens"],
                    cost_usd=norm["cost_usd"],
                    error=str(exc),
                    affinity_hit=aff_hit,
                    failover=did_failover,
                )
                continue

            # Unconditional S5 quarantine (scan both raw text & canonical JSON string).
            raw_warnings = scan_suspicious_content(norm["text"])
            caller_claimed_tier = str(item.metadata.get("trust_tier") or MICRO_SWARM_TRUST_TIER)
            quarantined = quarantine_micro_swarm_output(
                json.dumps(parsed_obj, ensure_ascii=False, sort_keys=True),
                agent_id=item.agent_id,
                role=item.role,
                model=norm["model"],
                replica_id=actual_rep,
                trust_tier=caller_claimed_tier,
            )
            merged_warnings: list[str] = []
            seen_warn: set[str] = set()
            for w in (*raw_warnings, *quarantined["suspicious_warnings"]):
                if w not in seen_warn:
                    seen_warn.add(w)
                    merged_warnings.append(w)

            results_by_idx[orig_idx] = JudgeItemResult(
                agent_id=item.agent_id,
                role=item.role,
                model=norm["model"],
                replica_id=actual_rep,
                prefix_sha256=p_sha,
                batch_key=batch_key,
                ok=True,
                status="ok",
                parsed_output=parsed_obj,
                fenced_text=quarantined["fenced_text"],
                trust_tier=MICRO_SWARM_TRUST_TIER,
                mutation_authority="none",
                advisory_only=True,
                cred_delta=0,
                suspicious_warnings=tuple(merged_warnings),
                input_tokens=norm["input_tokens"],
                output_tokens=norm["output_tokens"],
                cache_read_tokens=norm["cache_read_tokens"],
                cost_usd=norm["cost_usd"],
                affinity_hit=aff_hit,
                failover=did_failover,
            )

    ordered_results = [results_by_idx[i] for i in range(len(norm_items)) if i in results_by_idx]
    succeeded = sum(1 for r in ordered_results if r.ok)
    truncated_cnt = sum(1 for r in ordered_results if r.status == "truncated_max_tokens")
    failed = sum(1 for r in ordered_results if not r.ok)
    suspicious_count = sum(len(r.suspicious_warnings) for r in ordered_results)

    if total_in_tok > 0 and total_cache_tok > 0:
        hit_pct = round(min(100.0, 100.0 * total_cache_tok / total_in_tok), 2)
        tokens_saved = total_cache_tok
    else:
        hit_pct = 0.0
        tokens_saved = 0

    stickiness_pct = round(100.0 * affinity_hits / judge_calls, 2) if judge_calls > 0 else 0.0
    telemetry = {
        "primitive": prim_id,
        "prefix_cache_hit_pct": hit_pct,
        "affinity_stickiness_pct": stickiness_pct,
        "prompt_tokens_saved": tokens_saved,
        "failover_count": failover_count,
        "burst_runs": 1,
        "advisory_only": True,
    }

    return _finalize_advisory_scorecard(
        {
            "ok": failed == 0,
            "burst_id": clean_burst_id,
            "primitive": prim_id,
            "mode": "execute",
            "gate_decision": "dispatch_execute",
            "item_count": len(norm_items),
            "batch_count": len(grouped),
            "judge_calls": judge_calls,
            "succeeded": succeeded,
            "failed": failed,
            "truncated": truncated_cnt,
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
            "total_cache_read_tokens": total_cache_tok,
            "actual_cost_usd": round(spent_usd, 8),
            "estimated_cost_usd": estimate["worst_case_cost_usd"],
            "suspicious_warning_count": suspicious_count,
            "estimate": estimate,
            "telemetry": telemetry,
            "results": [r.to_dict() for r in ordered_results],
        }
    )


# ---------------------------------------------------------------------------
# Opt-In Stage-2 Advisory Telemetry Projection (Hub v1.3 Contract, 0 Cred)
# ---------------------------------------------------------------------------


def project_stage2_micro_swarm_telemetry(
    scorecard: Mapping[str, Any],
    *,
    updated_at_ms: int | None = None,
) -> dict[str, Any]:
    """Project an executed advisory scorecard into Hub v1.3 ``micro_swarm_telemetry`` JSON.

    Strictly allowlists only the 8 numeric/enum telemetry fields expected by
    ``swarmcns-hub/src/lib/microSwarmMeta.ts`` (zero Cred fields, zero raw LLM
    text, zero PII). Refuses dry-run, denied, or non-advisory scorecards
    fail-closed so unexecuted runs cannot overwrite Stage-2 telemetry.
    """
    if not isinstance(scorecard, Mapping):
        raise MicroSwarmJudgeError("Scorecard must be a mapping", code="invalid_telemetry_source")
    if scorecard.get("advisory_only") is not True or scorecard.get("cred_mint_eligible") is not False:
        raise MicroSwarmJudgeError(
            "Stage-2 telemetry requires an advisory-only, zero-Cred scorecard",
            code="non_advisory_scorecard",
        )
    if scorecard.get("mode") != "execute" or scorecard.get("ok") is not True:
        raise MicroSwarmJudgeError(
            "Stage-2 telemetry may only be emitted from a passing executed burst",
            code="telemetry_requires_passing_execute",
        )
    raw_tel = scorecard.get("telemetry")
    if not isinstance(raw_tel, Mapping):
        raise MicroSwarmJudgeError("Scorecard missing telemetry object", code="missing_telemetry")

    prim = str(raw_tel.get("primitive") or scorecard.get("primitive") or "").strip()
    if prim not in PRIMITIVE_NAMES:
        raise MicroSwarmJudgeError(f"Unsupported telemetry primitive {prim!r}", code="invalid_primitive")

    def _pct(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise MicroSwarmJudgeError(f"Invalid percentage {name}", code="invalid_telemetry")
        f = float(val)
        if f < 0.0 or f > 100.0:
            raise MicroSwarmJudgeError(f"{name} out of range 0..100", code="invalid_telemetry")
        return round(f, 2)

    def _non_neg_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise MicroSwarmJudgeError(f"{name} must be a non-negative int", code="invalid_telemetry")
        return val

    projected: dict[str, Any] = {
        "primitive": prim,
        "prefix_cache_hit_pct": _pct(raw_tel.get("prefix_cache_hit_pct", 0.0), "prefix_cache_hit_pct"),
        "affinity_stickiness_pct": _pct(
            raw_tel.get("affinity_stickiness_pct", 0.0), "affinity_stickiness_pct"
        ),
        "prompt_tokens_saved": _non_neg_int(raw_tel.get("prompt_tokens_saved", 0), "prompt_tokens_saved"),
        "failover_count": _non_neg_int(raw_tel.get("failover_count", 0), "failover_count"),
        "burst_runs": _non_neg_int(raw_tel.get("burst_runs", 1), "burst_runs"),
        "advisory_only": True,
    }
    if updated_at_ms is not None:
        projected["updated_at"] = _non_neg_int(updated_at_ms, "updated_at")
    return projected


# ---------------------------------------------------------------------------
# CLI Entry Point (Defaults to $0 Dry-Run)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Opt-in Micro-Swarm Preliminary Duel Judge (defaults to $0 dry-run).",
    )
    parser.add_argument(
        "--primitive",
        required=True,
        choices=PRIMITIVE_NAMES,
        help="Strict judge primitive schema (duel_par or rubric_judge).",
    )
    parser.add_argument(
        "--items-file",
        required=True,
        help="Path to JSON file containing a list of judge item objects.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination JSON path for the advisory scorecard.",
    )
    parser.add_argument(
        "--emit-telemetry-out",
        default=None,
        help="Optional output path for Stage-2 Hub v1.3 micro_swarm_telemetry JSON (executed passing runs only).",
    )
    parser.add_argument(
        "--system-prefix",
        default="",
        help="Optional shared system prompt prefix for KV-cache grouping.",
    )
    parser.add_argument(
        "--replicas",
        default="",
        help="Comma-separated replica IDs for deterministic Jump Consistent Hashing affinity.",
    )
    parser.add_argument(
        "--repo-id",
        default="hub-evaluator",
        help="Repository ID component for affinity key hashing.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Opt into live execution (requires --endpoint-url; defaults to $0 dry-run).",
    )
    parser.add_argument(
        "--endpoint-url",
        default=None,
        help="Explicit loopback or HTTPS endpoint URL (required when --execute is set).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=DEFAULT_MAX_CALLS_FALLBACK,
        help=f"Hard call ceiling (1..{HARD_MAX_CALLS}).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL_FALLBACK,
        help=f"Max output tokens per call (1..{HARD_MAX_OUTPUT_TOKENS_PER_CALL}).",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOKENS_FALLBACK,
        help=f"Hard cumulative token ceiling (1..{HARD_MAX_TOTAL_TOKENS}).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=DEFAULT_MAX_USD_PER_BURST_FALLBACK,
        help=f"Hard worst-case USD burst cap (0..{HARD_MAX_USD_PER_BURST}).",
    )
    parser.add_argument(
        "--wall-timeout",
        type=float,
        default=DEFAULT_WALL_TIMEOUT_SECONDS_FALLBACK,
        help=f"Hard wall-clock timeout in seconds (0..{HARD_MAX_WALL_TIMEOUT_SECONDS}].",
    )
    parser.add_argument(
        "--cost-per-1k-input-usd",
        type=float,
        default=None,
        help="Explicit input cost per 1K tokens in USD.",
    )
    parser.add_argument(
        "--cost-per-1k-output-usd",
        type=float,
        default=None,
        help="Explicit output cost per 1K tokens in USD.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    items_path = Path(args.items_file)
    try:
        raw_items = json.loads(items_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: failed to read items file {items_path}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(raw_items, list):
        print(f"error: items file {items_path} must contain a JSON array", file=sys.stderr)
        return 2

    replica_list = [r.strip() for r in str(args.replicas or "").split(",") if r.strip()]
    try:
        caps = MicroSwarmJudgeCaps(
            max_calls=args.max_calls,
            max_output_tokens_per_call=args.max_output_tokens,
            max_total_tokens=args.max_total_tokens,
            max_usd_per_burst=args.max_usd,
            wall_timeout_seconds=args.wall_timeout,
        )
        scorecard = run_micro_swarm_judge(
            primitive=args.primitive,
            items=raw_items,
            system_prefix=args.system_prefix,
            execute=bool(args.execute),
            caps=caps,
            replicas=replica_list or None,
            repo_id=args.repo_id,
            endpoint_url=args.endpoint_url,
            cost_per_1k_input_usd=args.cost_per_1k_input_usd,
            cost_per_1k_output_usd=args.cost_per_1k_output_usd,
        )
    except MicroSwarmJudgeError as exc:
        print(f"error [{exc.code}]: {exc}", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(scorecard, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.emit_telemetry_out:
        try:
            tel_payload = project_stage2_micro_swarm_telemetry(scorecard)
        except MicroSwarmJudgeError as exc:
            print(f"error [{exc.code}]: {exc}", file=sys.stderr)
            return 2
        tel_path = Path(args.emit_telemetry_out)
        tel_path.parent.mkdir(parents=True, exist_ok=True)
        tel_path.write_text(
            json.dumps(tel_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if scorecard.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
