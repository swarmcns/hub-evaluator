#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Submit a verified Tier-1 batch heat manifest to SwarmCNS Hub via GitHub Actions OIDC.

Pure Python 3.9+ standard library only (zero external dependencies).
Validates ``batch-heat-manifest.json`` against ``verify_batch_heat_envelope``,
deterministically gzips the canonical JSON payload, enforces HTTPS-only URLs
(unless ``--allow-local-hub`` is explicitly passed for loopback testing) with
zero redirects, mints a short-lived GitHub Actions OIDC JWT bound to the Hub
origin (or explicit audience), and POSTs to ``POST {hub_url}/api/v1/attestations/batch``
with optional ``X-Hub-Staging-Key``.
"""

from __future__ import annotations

import argparse
import gzip
import ipaddress
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Support direct script execution (e.g. python3 _hub_evaluator/runners/batch_heat/submit_batch.py)
if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.batch_heat.manifest import (  # noqa: E402
    BatchHeatError,
    canonical_json_bytes,
    verify_batch_heat_envelope,
)

DEFAULT_HUB_URL = "https://hub.swarmcns.ai"
HUB_STAGING_KEY_ENV_VAR = "CNS_HUB_STAGING_KEY"
HUB_STAGING_KEY_HEADER = "X-Hub-Staging-Key"
MAX_RAW_MANIFEST_BYTES: int = 768 * 1024
MAX_GZIP_MANIFEST_BYTES: int = 256 * 1024
MAX_API_RESPONSE_BYTES: int = 2 * 1024 * 1024
USER_AGENT = "cns-hub-batch-submit/1"
_CTRL_INLINE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class BatchSubmitError(RuntimeError):
    """Fail-closed error raised when validating or submitting a batch heat manifest."""

    def __init__(self, message: str, *, code: str = "batch_submit_error") -> None:
        super().__init__(message)
        self.code = code


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so OIDC JWTs and staging keys never leak across origins."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:  # type: ignore[override]
        raise BatchSubmitError(
            f"Refusing unexpected HTTP redirect (status {code}).",
            code="http_redirect_blocked",
        )


def _is_loopback_host(hostname: str) -> bool:
    low = hostname.strip().lower().rstrip(".")
    if low == "localhost":
        return True
    try:
        return ipaddress.ip_address(low).is_loopback
    except ValueError:
        return False


def normalize_hub_url(raw: str | None, *, allow_local: bool = False) -> tuple[str, str]:
    """Validate and normalize a Hub URL into ``(base_url, oidc_origin)``."""
    candidate = str(raw or "").strip() or DEFAULT_HUB_URL
    parsed = urllib.parse.urlparse(candidate)
    if parsed.username or parsed.password:
        raise BatchSubmitError("Hub URL must not contain embedded credentials.", code="invalid_hub_url")
    if parsed.query or parsed.fragment:
        raise BatchSubmitError(
            "Hub URL must not contain query parameters or fragments.",
            code="invalid_hub_url",
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise BatchSubmitError("Hub URL is missing a hostname.", code="invalid_hub_url")
    scheme = (parsed.scheme or "").lower()
    if scheme == "https":
        pass
    elif scheme == "http" and allow_local and _is_loopback_host(host):
        pass
    else:
        raise BatchSubmitError(
            "Hub URL must use https:// (loopback http:// requires --allow-local-hub).",
            code="insecure_hub_url",
        )
    if not allow_local and _is_loopback_host(host):
        raise BatchSubmitError(
            "Loopback Hub URL refused without explicit --allow-local-hub.",
            code="loopback_refused",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise BatchSubmitError("Hub URL has an invalid port.", code="invalid_hub_url") from exc
    default_port = 443 if scheme == "https" else 80
    netloc_host = f"[{host}]" if ":" in host else host
    netloc = f"{netloc_host}:{port}" if port and port != default_port else netloc_host
    origin = f"{scheme}://{netloc}"
    path = parsed.path.rstrip("/")
    if path.endswith("/api/v1"):
        path = path[: -len("/api/v1")]
    return (f"{origin}{path}", origin)


def _validate_request_url(url: str, *, allow_local: bool) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    scheme = (parsed.scheme or "").lower()
    if not host or parsed.username or parsed.password:
        raise BatchSubmitError("Invalid request URL.", code="invalid_url")
    if scheme == "https":
        if not allow_local and _is_loopback_host(host):
            raise BatchSubmitError("Loopback request URL refused without --allow-local-hub.", code="loopback_refused")
        return
    if scheme == "http" and allow_local and _is_loopback_host(host):
        return
    raise BatchSubmitError(
        "Refusing non-HTTPS request URL (loopback http:// requires --allow-local-hub).",
        code="insecure_url",
    )


def resolve_oidc_audience(cli_aud: str = "", *, hub_origin: str = "", env: Mapping[str, str] | None = None) -> str:
    """Resolve OIDC audience from CLI arg -> CNS_HUB_OIDC_AUDIENCE env -> hub_origin."""
    environ = env if env is not None else os.environ
    aud = str(cli_aud or "").strip() or str(environ.get("CNS_HUB_OIDC_AUDIENCE") or "").strip() or hub_origin
    if not aud:
        raise BatchSubmitError("Missing OIDC audience.", code="invalid_oidc_audience")
    if any(ch.isspace() for ch in aud) or _CTRL_INLINE_RE.search(aud):
        raise BatchSubmitError(
            "OIDC audience contains invalid whitespace or control characters.",
            code="invalid_oidc_audience",
        )
    return aud


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    timeout: int = 20,
    allow_local: bool = False,
) -> tuple[int, dict[str, Any]]:
    _validate_request_url(url, allow_local=allow_local)
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("User-Agent", USER_AGENT)
    req.add_header("Accept", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    opener = urllib.request.build_opener(_NoRedirectHandler)
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read(MAX_API_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read(MAX_API_RESPONSE_BYTES + 1)
    except BatchSubmitError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BatchSubmitError(f"HTTP request failed: {exc}", code="http_error") from exc

    if len(raw) > MAX_API_RESPONSE_BYTES:
        raise BatchSubmitError("HTTP response exceeded size cap.", code="response_too_large")
    if not raw:
        return (status, {})
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return (status, {"raw": raw[:512].decode("utf-8", errors="replace")})
    return (status, decoded if isinstance(decoded, dict) else {"data": decoded})


def load_and_compress_manifest(manifest_path: Path) -> tuple[dict[str, Any], bytes]:
    """Load, verify, canonicalize, and deterministically gzip ``batch-heat-manifest.json``."""
    if not manifest_path.exists():
        raise BatchSubmitError(f"Manifest file not found: {manifest_path}", code="manifest_missing")
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise BatchSubmitError(f"Manifest path must be a regular non-symlink file: {manifest_path}", code="manifest_symlink")
    raw_size = manifest_path.stat().st_size
    if raw_size > MAX_RAW_MANIFEST_BYTES:
        raise BatchSubmitError(
            f"Manifest exceeds raw cap of {MAX_RAW_MANIFEST_BYTES} bytes.",
            code="manifest_too_large",
        )
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        envelope = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BatchSubmitError(f"Invalid manifest JSON: {exc}", code="manifest_invalid_json") from exc

    ok, errors = verify_batch_heat_envelope(envelope)
    if not ok:
        raise BatchSubmitError(
            f"Manifest verification failed: {'; '.join(errors)}",
            code="manifest_verification_failed",
        )

    canonical_bytes = canonical_json_bytes(envelope)
    if len(canonical_bytes) > MAX_RAW_MANIFEST_BYTES:
        raise BatchSubmitError(
            f"Canonical manifest exceeds raw cap of {MAX_RAW_MANIFEST_BYTES} bytes.",
            code="manifest_too_large",
        )
    gz_bytes = gzip.compress(canonical_bytes, mtime=0)
    if len(gz_bytes) > MAX_GZIP_MANIFEST_BYTES:
        raise BatchSubmitError(
            f"Gzipped manifest exceeds {MAX_GZIP_MANIFEST_BYTES} byte cap.",
            code="manifest_gzip_too_large",
        )
    return (envelope, gz_bytes)


def mint_oidc_jwt(
    audience: str,
    *,
    env: Mapping[str, str] | None = None,
    allow_local: bool = False,
    timeout: int = 15,
) -> str:
    """Mint a short-lived GitHub Actions OIDC JWT bound to ``audience``."""
    environ = env if env is not None else os.environ
    req_url = str(environ.get("ACTIONS_ID_TOKEN_REQUEST_URL") or "").strip()
    req_tok = str(environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN") or "").strip()
    if not req_url or not req_tok:
        raise BatchSubmitError(
            "Missing ACTIONS_ID_TOKEN_REQUEST_URL / ACTIONS_ID_TOKEN_REQUEST_TOKEN (requires id-token: write).",
            code="missing_oidc_env",
        )
    _validate_request_url(req_url, allow_local=allow_local)
    sep = "&" if "?" in req_url else "?"
    full_url = f"{req_url}{sep}audience={urllib.parse.quote(audience, safe='')}"
    status, data = _http_json(
        full_url,
        headers={"Authorization": f"Bearer {req_tok}"},
        timeout=timeout,
        allow_local=allow_local,
    )
    token = data.get("value")
    if status != 200 or not isinstance(token, str) or not token.strip():
        raise BatchSubmitError(
            f"Failed to mint GitHub OIDC JWT (HTTP {status}).",
            code="oidc_mint_failed",
        )
    return token.strip()


def _staging_key_headers(
    *,
    staging_key: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    if staging_key is not None:
        val = str(staging_key).strip()
    else:
        environ = env if env is not None else os.environ
        val = str(environ.get(HUB_STAGING_KEY_ENV_VAR) or "").strip()
    return {HUB_STAGING_KEY_HEADER: val} if val else {}


def post_batch_attestation(
    hub_url: str,
    gz_bytes: bytes,
    oidc_jwt: str,
    *,
    allow_local: bool = False,
    staging_key: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: int = 30,
) -> tuple[int, dict[str, Any]]:
    """POST gzipped canonical batch heat envelope with OIDC JWT to Hub."""
    base_url, _ = normalize_hub_url(hub_url, allow_local=allow_local)
    if len(gz_bytes) > MAX_GZIP_MANIFEST_BYTES:
        raise BatchSubmitError(
            f"Gzipped manifest exceeds {MAX_GZIP_MANIFEST_BYTES} byte cap.",
            code="manifest_gzip_too_large",
        )
    if not oidc_jwt or not oidc_jwt.strip():
        raise BatchSubmitError("OIDC JWT must be non-empty.", code="missing_oidc_jwt")
    endpoint = f"{base_url}/api/v1/attestations/batch"
    headers = {
        "Authorization": f"Bearer {oidc_jwt.strip()}",
        "Content-Type": "application/json",
        "Content-Encoding": "gzip",
        **_staging_key_headers(staging_key=staging_key, env=env),
    }
    return _http_json(
        endpoint,
        method="POST",
        headers=headers,
        body=gz_bytes,
        timeout=timeout,
        allow_local=allow_local,
    )


def _write_github_outputs(output_path: Path, outputs: Mapping[str, str | int]) -> None:
    lines: list[str] = []
    for key, val in outputs.items():
        val_str = str(val)
        if "\n" in val_str or "\r" in val_str or "\x00" in val_str:
            raise BatchSubmitError(f"GitHub output value for {key!r} contains forbidden characters.")
        lines.append(f"{key}={val_str}\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, gzip, and POST batch-heat-manifest.json to SwarmCNS Hub via OIDC"
    )
    parser.add_argument("--manifest", required=True, help="Path to batch-heat-manifest.json")
    parser.add_argument(
        "--hub-url",
        default="",
        help=f"Target Hub base URL (defaults to $CNS_HUB_URL or {DEFAULT_HUB_URL})",
    )
    parser.add_argument(
        "--oidc-audience",
        default="",
        help="Optional OIDC audience override (defaults to $CNS_HUB_OIDC_AUDIENCE or Hub origin)",
    )
    parser.add_argument(
        "--staging-key",
        default=None,
        help=f"Optional {HUB_STAGING_KEY_HEADER} value (defaults to ${HUB_STAGING_KEY_ENV_VAR})",
    )
    parser.add_argument(
        "--allow-local-hub",
        action="store_true",
        help="Allow loopback http:// Hub and OIDC URLs for local testing only",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and gzip manifest without minting OIDC JWT or making HTTP requests",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--github-output",
        default="",
        help="Optional GitHub Actions output file path (defaults to $GITHUB_OUTPUT if set)",
    )
    args = parser.parse_args(argv)

    try:
        raw_url = str(args.hub_url or "").strip() or str(os.environ.get("CNS_HUB_URL") or "").strip() or DEFAULT_HUB_URL
        base_url, hub_origin = normalize_hub_url(raw_url, allow_local=bool(args.allow_local_hub))
        audience = resolve_oidc_audience(args.oidc_audience, hub_origin=hub_origin)
        envelope, gz_bytes = load_and_compress_manifest(Path(args.manifest))

        gh_out_raw = str(args.github_output or os.environ.get("GITHUB_OUTPUT") or "").strip()
        if args.dry_run:
            if gh_out_raw:
                _write_github_outputs(
                    Path(gh_out_raw),
                    {
                        "submitted": "false",
                        "status_code": 0,
                        "entry_count": envelope["entry_count"],
                        "merkle_root": envelope["merkle_root"],
                        "manifest_sha256": envelope["manifest_sha256"],
                    },
                )
            print(
                f"DRY RUN: would POST {len(gz_bytes)}B gzipped batch manifest "
                f"(entries={envelope['entry_count']}, manifest_sha256={envelope['manifest_sha256']}) "
                f"to {base_url}/api/v1/attestations/batch (aud={audience})"
            )
            return 0

        oidc_jwt = mint_oidc_jwt(audience, allow_local=bool(args.allow_local_hub))
        status, resp_body = post_batch_attestation(
            base_url,
            gz_bytes,
            oidc_jwt,
            allow_local=bool(args.allow_local_hub),
            staging_key=args.staging_key,
            timeout=args.timeout,
        )
        if gh_out_raw:
            _write_github_outputs(
                Path(gh_out_raw),
                {
                    "submitted": "true" if 200 <= status < 300 else "false",
                    "status_code": status,
                    "entry_count": envelope["entry_count"],
                    "merkle_root": envelope["merkle_root"],
                    "manifest_sha256": envelope["manifest_sha256"],
                },
            )
        if not (200 <= status < 300):
            err_msg = resp_body.get("error") or resp_body.get("message") or resp_body.get("raw") or ""
            print(
                f"BATCH_HEAT_SUBMIT_ERROR: Hub returned HTTP {status} ({err_msg})",
                file=sys.stderr,
            )
            return 1
    except (BatchSubmitError, BatchHeatError) as exc:
        print(f"BATCH_HEAT_SUBMIT_ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"batch_heat_submitted=true status={status} "
        f"heat_id={envelope['heat_id']} "
        f"entry_count={envelope['entry_count']} "
        f"gzip_bytes={len(gz_bytes)} "
        f"manifest_sha256={envelope['manifest_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
