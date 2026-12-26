#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-stage split blind holdout runner for SwarmCNS Hub.

Pure Python 3.9+ stdlib (zero external dependencies, zero network imports).

Supports:
  1. Pure ``100644`` source tarball extraction (``<= 256 KiB`` archive cap,
     rejecting path traversal, absolute paths, backslashes, dotfiles,
     symlinks, hardlinks, FIFOs, devices, executables, duplicates, and
     control/BiDi characters).
  2. ``empirical_repro`` blind CI re-seeding via
     ``HMAC-SHA256(season_salt, swarm_id || commit_sha || idx)`` (``K >= 3``).
  3. Lower Confidence Bound (LCB) floor scoring.
  4. Label-shuffle canary check (detects benchmark leakage / overfitting).
  5. Hardened ``--network=none --read-only --user 65534:65534`` Docker argv
     builder with suppressed raw stdout (digest + length only).
  6. Emits ``cns-hub-eval.json`` matching ``actions/cns-hub-report``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import os
import re
import shlex
import site
import subprocess
import sys
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MAX_TARBALL_BYTES: int = 256 * 1024  # 256 KiB compressed archive cap
MAX_EXTRACTED_BYTES: int = 1024 * 1024  # 1 MiB total uncompressed cap
MAX_TARBALL_ENTRIES: int = 64
MIN_EMPIRICAL_SEEDS: int = 3
ALLOWED_FILE_MODE: int = 0o644

_BIDI_CTRL_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
)
_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class HoldoutValidationError(ValueError):
    """Raised on any unsafe tarball, seed, canary, or isolation violation."""


def _validate_member_path(raw_name: str) -> str:
    if not raw_name or "\x00" in raw_name or _BIDI_CTRL_RE.search(raw_name):
        raise HoldoutValidationError(f"Control/BiDi character forbidden in tar entry: {raw_name!r}")
    if "\\" in raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
        raise HoldoutValidationError(f"Absolute or backslash path forbidden in tar entry: {raw_name!r}")
    # Strip optional leading "./" from standard tar archives produced by tar -cf
    cleaned = raw_name[2:] if raw_name.startswith("./") else raw_name
    cleaned = cleaned.rstrip("/")
    if not cleaned:
        raise HoldoutValidationError(f"Empty tar entry path: {raw_name!r}")
    parts = cleaned.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise HoldoutValidationError(f"Path traversal segment forbidden in tar entry: {raw_name!r}")
        if seg.startswith("."):
            raise HoldoutValidationError(f"Dotfile/hidden entry forbidden in tar entry: {raw_name!r}")
        if not _SAFE_SEG_RE.fullmatch(seg):
            raise HoldoutValidationError(f"Unsafe path segment {seg!r} in tar entry: {raw_name!r}")
    return "/".join(parts)


def extract_pure_source_tarball(
    tar_bytes: bytes,
    dest_dir: Path | str,
    *,
    max_archive_bytes: int = MAX_TARBALL_BYTES,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
    max_entries: int = MAX_TARBALL_ENTRIES,
) -> list[str]:
    """Safely extract pure ``100644`` regular source files from a bounded tarball.

    Strictly rejects symlinks, hardlinks, FIFOs, devices, executables (any ``0o111``
    bit), non-``0o644`` file modes, path traversal, dotfiles, and duplicate entries.
    """
    if len(tar_bytes) > max_archive_bytes:
        raise HoldoutValidationError(
            f"Source tarball exceeds {max_archive_bytes} bytes (got {len(tar_bytes)})"
        )
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    extracted: list[str] = []
    seen_paths: set[str] = set()
    total_bytes = 0

    try:
        tf_obj = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*")
    except (tarfile.TarError, OSError) as exc:
        raise HoldoutValidationError(f"Invalid source tarball: {exc}") from exc

    with tf_obj as tf:
        members = tf.getmembers()
        if len(members) > max_entries:
            raise HoldoutValidationError(
                f"Source tarball exceeds {max_entries} entries (got {len(members)})"
            )
        for member in members:
            if member.isdir():
                if member.name.strip() in (".", "./"):
                    continue
                _validate_member_path(member.name)
                continue
            if member.issym():
                raise HoldoutValidationError(f"Symlink entry forbidden: {member.name!r}")
            if member.islnk():
                raise HoldoutValidationError(f"Hardlink entry forbidden: {member.name!r}")
            if not member.isreg():
                raise HoldoutValidationError(f"Non-regular entry forbidden: {member.name!r}")

            rel = _validate_member_path(member.name)
            if rel in seen_paths:
                raise HoldoutValidationError(f"Duplicate tar entry forbidden: {rel!r}")
            seen_paths.add(rel)

            perm = member.mode & 0o777
            if perm & 0o111:
                raise HoldoutValidationError(
                    f"Executable file mode {oct(perm)} forbidden (100644 only): {rel!r}"
                )
            if perm != ALLOWED_FILE_MODE:
                raise HoldoutValidationError(
                    f"Invalid file mode {oct(perm)} (strictly 100644 / 0o644 required): {rel!r}"
                )
            if member.size < 0:
                raise HoldoutValidationError(f"Negative file size for {rel!r}")
            total_bytes += member.size
            if total_bytes > max_extracted_bytes:
                raise HoldoutValidationError(
                    f"Extracted source exceeds {max_extracted_bytes} bytes"
                )

            target = (dest / rel).resolve()
            if not target.is_relative_to(dest):
                raise HoldoutValidationError(f"Extracted path escapes destination: {rel!r}")
            stream = tf.extractfile(member)
            if stream is None:
                raise HoldoutValidationError(f"Unreadable tar member: {rel!r}")
            data = stream.read(max_extracted_bytes + 1)
            if len(data) != member.size:
                raise HoldoutValidationError(f"Size mismatch while extracting {rel!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            os.chmod(target, ALLOWED_FILE_MODE)
            extracted.append(rel)

    return sorted(extracted)


def derive_blind_seeds(
    season_salt: bytes | str,
    swarm_id: str,
    commit_sha: str,
    *,
    count: int = MIN_EMPIRICAL_SEEDS,
) -> list[int]:
    """Derive deterministic blind seeds via ``HMAC-SHA256(season_salt, swarm_id || commit_sha || idx)``."""
    if isinstance(count, bool) or not isinstance(count, int) or count < MIN_EMPIRICAL_SEEDS:
        raise HoldoutValidationError(
            f"empirical_repro requires K >= {MIN_EMPIRICAL_SEEDS} blind seeds (got {count!r})"
        )
    salt_bytes = season_salt.encode("utf-8") if isinstance(season_salt, str) else bytes(season_salt)
    if not salt_bytes:
        raise HoldoutValidationError("season_salt must be non-empty")
    if not swarm_id or "||" in swarm_id:
        raise HoldoutValidationError(f"Invalid swarm_id: {swarm_id!r}")
    if not commit_sha or "||" in commit_sha:
        raise HoldoutValidationError(f"Invalid commit_sha: {commit_sha!r}")

    seeds: list[int] = []
    for idx in range(count):
        msg = f"{swarm_id}||{commit_sha}||{idx}".encode("utf-8")
        digest = hmac.new(salt_bytes, msg, hashlib.sha256).digest()
        seeds.append(int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFFFFFF)
    return seeds


def derive_blind_seed_digests(
    season_salt: str | bytes,
    swarm_id: str,
    commit_sha: str,
    *,
    count: int = MIN_EMPIRICAL_SEEDS,
) -> list[dict[str, Any]]:
    """Return ``[{"idx": i, "digest": <64-hex>}, ...]`` matching Hub ``verifyBlindReseedDigests``."""
    if isinstance(count, bool) or not isinstance(count, int) or count < MIN_EMPIRICAL_SEEDS:
        raise HoldoutValidationError(
            f"empirical_repro requires K >= {MIN_EMPIRICAL_SEEDS} blind seeds (got {count!r})"
        )
    salt_bytes = season_salt.encode("utf-8") if isinstance(season_salt, str) else bytes(season_salt)
    if not salt_bytes:
        raise HoldoutValidationError("season_salt must be non-empty")
    if not swarm_id or "||" in swarm_id:
        raise HoldoutValidationError(f"Invalid swarm_id: {swarm_id!r}")
    if not commit_sha or "||" in commit_sha:
        raise HoldoutValidationError(f"Invalid commit_sha: {commit_sha!r}")

    out: list[dict[str, Any]] = []
    for idx in range(count):
        msg = f"{swarm_id}||{commit_sha}||{idx}".encode("utf-8")
        out.append({"idx": idx, "digest": hmac.new(salt_bytes, msg, hashlib.sha256).hexdigest()})
    return out


def compute_lcb_score(values: Sequence[float], *, z: float = 1.96) -> dict[str, float]:
    """Compute mean, sample std, and Lower Confidence Bound (``mean - z * std / sqrt(n)``)."""
    if len(values) < MIN_EMPIRICAL_SEEDS:
        raise HoldoutValidationError(
            f"LCB calculation requires at least {MIN_EMPIRICAL_SEEDS} observations (got {len(values)})"
        )
    nums = [float(v) for v in values]
    mean = sum(nums) / len(nums)
    variance = sum((v - mean) ** 2 for v in nums) / (len(nums) - 1)
    std = math.sqrt(variance)
    lcb = mean - z * (std / math.sqrt(len(nums)))
    return {
        "n": float(len(nums)),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "lcb": round(lcb, 6),
    }


def check_label_shuffle_canary(
    canary_score: float,
    *,
    max_allowed_score: float = 0.55,
) -> dict[str, Any]:
    """Verify shuffled-label canary score stays near chance (detects holdout leakage)."""
    score = float(canary_score)
    passed = score <= float(max_allowed_score)
    return {
        "ok": passed,
        "canary_score": round(score, 6),
        "max_allowed_score": round(float(max_allowed_score), 6),
        "reason": "ok" if passed else "label_shuffle_canary_exceeded",
    }


def suppress_raw_stdout(raw_stdout: bytes | str) -> dict[str, Any]:
    """Scrub raw container stdout to length + SHA-256 digest only (zero public leakage)."""
    data = raw_stdout.encode("utf-8", errors="replace") if isinstance(raw_stdout, str) else bytes(raw_stdout)
    return {
        "stdout_suppressed": True,
        "stdout_bytes": len(data),
        "stdout_sha256": hashlib.sha256(data).hexdigest(),
    }


def build_holdout_docker_argv(
    *,
    image_ref: str,
    source_dir: Path,
    holdout_dir: Path,
    entrypoint: Sequence[str],
    docker_bin: str = "docker",
    memory: str = "256m",
    cpus: str = "1",
    pids_limit: int = 32,
) -> list[str]:
    """Build hardened ``--network=none --read-only --user 65534:65534`` Docker argv."""
    if not image_ref or any(ch.isspace() for ch in image_ref):
        raise HoldoutValidationError(f"Invalid Docker image_ref: {image_ref!r}")
    if not entrypoint:
        raise HoldoutValidationError("entrypoint must be non-empty")
    return [
        docker_bin,
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={pids_limit}",
        f"--memory={memory}",
        f"--memory-swap={memory}",
        f"--cpus={cpus}",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONNOUSERSITE=1",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{source_dir.resolve()}:/workspace/src:ro",
        "-v",
        f"{holdout_dir.resolve()}:/workspace/holdout:ro",
        image_ref,
        *entrypoint,
    ]


def _locate_holdout_command(
    *,
    holdout_dir: Path | None,
    holdout_cmd: Sequence[str] | str | None,
) -> tuple[list[str] | None, str]:
    """Locate the holdout command from explicit arg, ``holdout_runner.py``, or ``tests/``."""
    if holdout_cmd:
        if isinstance(holdout_cmd, str):
            try:
                parsed = shlex.split(holdout_cmd)
            except ValueError:
                return None, "invalid_holdout_cmd"
            if parsed:
                return parsed, "explicit_cmd"
        else:
            parsed_seq = [str(part) for part in holdout_cmd if str(part)]
            if parsed_seq:
                return parsed_seq, "explicit_cmd"

    if holdout_dir is None or not holdout_dir.exists() or holdout_dir.is_symlink():
        return None, "no_holdout_suite_found"
    if not holdout_dir.is_dir():
        return None, "invalid_holdout_dir"

    runner_py = holdout_dir / "holdout_runner.py"
    if runner_py.is_file() and not runner_py.is_symlink():
        return [sys.executable, str(runner_py.resolve())], "holdout_runner_py"

    tests_dir = holdout_dir / "tests"
    if tests_dir.is_dir() and not tests_dir.is_symlink():
        has_tests = any(
            p.is_file() and not p.is_symlink() and (p.name.startswith("test_") or p.name.endswith("_test.py"))
            for p in tests_dir.rglob("*.py")
        )
        if has_tests:
            return [sys.executable, "-m", "pytest", "-q", "--tb=no", str(tests_dir.resolve())], "pytest_suite"

    return None, "no_holdout_suite_found"


def _parse_json_object_from_output(stdout_text: str) -> dict[str, Any] | None:
    stripped = stdout_text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        cand = line.strip()
        if not cand.startswith("{") or not cand.endswith("}"):
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def execute_holdout_suite(
    *,
    holdout_dir: Path | None,
    holdout_cmd: Sequence[str] | str | None = None,
    submission_dir: Path | None = None,
    seeds: Sequence[int] = (),
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute the blind holdout suite in a scrubbed-env subprocess and fail closed."""
    cmd, source = _locate_holdout_command(holdout_dir=holdout_dir, holdout_cmd=holdout_cmd)
    if cmd is None:
        return {
            "passed": False,
            "metric_name": "holdout_score",
            "metric_value": 0.0,
            "metric_direction": "maximize",
            "wall_clock_s": 0.0,
            "stdout_meta": suppress_raw_stdout(b""),
            "lcb_stats": None,
            "canary": None,
            "reason": source,
        }

    cwd_path = (
        holdout_dir.resolve()
        if holdout_dir is not None and holdout_dir.is_dir() and not holdout_dir.is_symlink()
        else (submission_dir.resolve() if submission_dir is not None and submission_dir.is_dir() else Path.cwd())
    )
    scrubbed_env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HOME": "/tmp",
        "CNS_HOLDOUT_SEEDS_JSON": json.dumps(list(seeds)),
    }
    if source == "pytest_suite":
        try:
            user_site = site.getusersitepackages()
            if isinstance(user_site, str) and user_site and Path(user_site, "pytest").is_dir():
                scrubbed_env["PYTHONPATH"] = user_site
        except Exception:
            pass
    if submission_dir is not None:
        scrubbed_env["CNS_SUBMISSION_DIR"] = str(submission_dir.resolve())
    if holdout_dir is not None:
        scrubbed_env["CNS_HOLDOUT_DIR"] = str(holdout_dir.resolve())

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd_path),
            env=scrubbed_env,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - t0
        return {
            "passed": False,
            "metric_name": "holdout_score",
            "metric_value": 0.0,
            "metric_direction": "maximize",
            "wall_clock_s": elapsed,
            "stdout_meta": suppress_raw_stdout(exc.stdout or b""),
            "lcb_stats": None,
            "canary": None,
            "reason": "holdout_timeout",
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        elapsed = time.monotonic() - t0
        return {
            "passed": False,
            "metric_name": "holdout_score",
            "metric_value": 0.0,
            "metric_direction": "maximize",
            "wall_clock_s": elapsed,
            "stdout_meta": suppress_raw_stdout(b""),
            "lcb_stats": None,
            "canary": None,
            "reason": "holdout_exec_error",
        }

    elapsed = time.monotonic() - t0
    stdout_text = proc.stdout or ""
    stdout_meta = suppress_raw_stdout(stdout_text)

    json_obj = _parse_json_object_from_output(stdout_text)
    if json_obj is not None:
        metric_name = str(json_obj.get("metric_name") or "holdout_score").strip()[:64] or "holdout_score"
        raw_dir = str(json_obj.get("metric_direction") or "maximize").strip()
        metric_direction = raw_dir if raw_dir in ("maximize", "minimize", "pass_fail") else "maximize"
        lcb_stats: dict[str, float] | None = None
        canary: dict[str, Any] | None = None
        metric_value: float | None = None
        passed = False
        reason = "ok"

        raw_scores = json_obj.get("scores")
        if isinstance(raw_scores, list) and len(raw_scores) >= MIN_EMPIRICAL_SEEDS and all(_is_real_number(v) for v in raw_scores):
            lcb_stats = compute_lcb_score([float(v) for v in raw_scores])

        if _is_real_number(json_obj.get("metric_value")):
            metric_value = float(json_obj["metric_value"])
        elif _is_real_number(json_obj.get("score")):
            metric_value = float(json_obj["score"])
        elif lcb_stats is not None:
            metric_value = float(lcb_stats["lcb"])

        if isinstance(json_obj.get("passed"), bool):
            passed = bool(json_obj["passed"]) and proc.returncode == 0
            if metric_value is None:
                metric_value = 1.0 if passed else 0.0
            if not passed:
                reason = str(json_obj.get("reason") or ("holdout_nonzero_exit" if proc.returncode != 0 else "holdout_failed"))
        elif (
            _is_real_number(json_obj.get("passed_count"))
            and _is_real_number(json_obj.get("total"))
            and float(json_obj["total"]) > 0
        ):
            pc = float(json_obj["passed_count"])
            tot = float(json_obj["total"])
            metric_value = round(pc / tot, 6)
            passed = (pc == tot) and proc.returncode == 0
            if not passed:
                reason = "holdout_tests_failed" if pc != tot else "holdout_nonzero_exit"
        elif metric_value is not None:
            passed = proc.returncode == 0
            if not passed:
                reason = "holdout_nonzero_exit"
        else:
            metric_value = 0.0
            passed = False
            reason = "holdout_json_missing_verdict"

        if _is_real_number(json_obj.get("canary_score")):
            canary = check_label_shuffle_canary(float(json_obj["canary_score"]))
            if not canary["ok"]:
                passed = False
                reason = str(canary["reason"])

        return {
            "passed": passed,
            "metric_name": metric_name,
            "metric_value": round(float(metric_value), 6),
            "metric_direction": metric_direction,
            "wall_clock_s": elapsed,
            "stdout_meta": stdout_meta,
            "lcb_stats": lcb_stats,
            "canary": canary,
            "reason": reason,
        }

    # Parse pytest summary output if running a pytest suite
    is_pytest = (
        source == "pytest_suite"
        or Path(cmd[0]).name.startswith("pytest")
        or (len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "pytest")
    )
    if is_pytest:
        combined = f"{stdout_text}\n{proc.stderr or ''}"
        m_pass = re.search(r"\b(\d+)\s+passed\b", combined)
        m_fail = re.search(r"\b(\d+)\s+failed\b", combined)
        m_err = re.search(r"\b(\d+)\s+errors?\b", combined)
        passed_c = int(m_pass.group(1)) if m_pass else 0
        failed_c = int(m_fail.group(1)) if m_fail else 0
        error_c = int(m_err.group(1)) if m_err else 0
        total_c = passed_c + failed_c + error_c
        if total_c > 0:
            pass_rate = round(passed_c / total_c, 6)
            ok = proc.returncode == 0 and failed_c == 0 and error_c == 0 and passed_c > 0
            return {
                "passed": ok,
                "metric_name": "pytest_pass_rate",
                "metric_value": pass_rate,
                "metric_direction": "maximize",
                "wall_clock_s": elapsed,
                "stdout_meta": stdout_meta,
                "lcb_stats": None,
                "canary": None,
                "reason": "ok" if ok else "holdout_tests_failed",
            }
        return {
            "passed": False,
            "metric_name": "pytest_pass_rate",
            "metric_value": 0.0,
            "metric_direction": "maximize",
            "wall_clock_s": elapsed,
            "stdout_meta": stdout_meta,
            "lcb_stats": None,
            "canary": None,
            "reason": "holdout_pytest_no_tests_parsed",
        }

    return {
        "passed": False,
        "metric_name": "holdout_score",
        "metric_value": 0.0,
        "metric_direction": "maximize",
        "wall_clock_s": elapsed,
        "stdout_meta": stdout_meta,
        "lcb_stats": None,
        "canary": None,
        "reason": "holdout_nonzero_exit" if proc.returncode != 0 else "holdout_unparseable_output",
    }


def build_eval_payload(
    *,
    oracle: str = "deterministic_sandbox",
    metric_name: str = "holdout_score",
    metric_value: float = 0.0,
    metric_direction: str = "maximize",
    passed: bool = False,
    weight_class: str = "open",
    provisional_window_days: int = 0,
    wall_clock_s: float = 0.0,
    seeds: Sequence[int] = (),
    reseed_digests: Sequence[dict[str, Any]] | None = None,
    lcb_stats: dict[str, float] | None = None,
    canary: dict[str, Any] | None = None,
    compute_profile: str = "cpu_standard",
    panel_blinded: bool = False,
    skeptic_families: Sequence[str] = (),
    writer_model_family: str = "",
    artifact_size_mib: float | None = None,
    stdout_meta: dict[str, Any] | None = None,
    reason: str = "ok",
) -> dict[str, Any]:
    """Emit strict ``cns-hub-eval.json`` payload compatible with ``actions/cns-hub-report``."""
    eff_oracle = oracle if oracle in ("deterministic_sandbox", "empirical_repro") else "deterministic_sandbox"
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "github_action",
        "verification_oracle": eff_oracle,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "metric_direction": metric_direction,
        "passed": bool(passed),
        "weight_class": weight_class,
        "provisional_window_days": max(0, min(30, int(provisional_window_days))),
        "wall_clock_s": round(max(0.0, float(wall_clock_s)), 4),
        "telemetry_trust": "no_net_sandbox_attested",
        "holdout_details": {
            "seed_count": len(seeds),
            "seeds_sha256": hashlib.sha256(
                json.dumps(list(seeds)).encode("ascii")
            ).hexdigest()
            if seeds
            else "",
            "lcb": lcb_stats,
            "canary": canary,
            "stdout": stdout_meta or suppress_raw_stdout(b""),
            "reason": reason,
        },
    }
    if eff_oracle == "empirical_repro":
        lcb_val = (
            float(lcb_stats["lcb"])
            if isinstance(lcb_stats, dict) and isinstance(lcb_stats.get("lcb"), (int, float))
            else float(metric_value)
        )
        emp: dict[str, Any] = {
            "blind_reseed_count": len(reseed_digests) if reseed_digests else len(seeds),
            "lcb_score": round(lcb_val, 6),
            "compute_profile": compute_profile if compute_profile in ("cpu_micro", "cpu_standard", "external_artifact_eval") else "cpu_standard",
            "label_shuffle_canary_passed": bool(canary.get("ok")) if isinstance(canary, dict) else False,
            "panel_blinded": bool(panel_blinded),
            "skeptic_families": [str(f).strip().lower() for f in skeptic_families if str(f).strip()],
        }
        if reseed_digests:
            emp["reseed_digests"] = list(reseed_digests)
        if writer_model_family.strip():
            emp["writer_model_family"] = writer_model_family.strip().lower()
        if artifact_size_mib is not None:
            emp["artifact_size_mib"] = float(artifact_size_mib)
        payload["empirical_audit"] = emp
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmCNS Hub blind holdout evaluator")
    parser.add_argument("--oracle", default="deterministic_sandbox", choices=("deterministic_sandbox", "empirical_repro"))
    parser.add_argument("--swarm-id", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--seed-pack", default="", help="Optional epoch seed pack JSON path")
    parser.add_argument("--season-salt-env", default="CNS_SEASON_SALT")
    parser.add_argument("--seed-count", type=int, default=MIN_EMPIRICAL_SEEDS)
    parser.add_argument("--holdout-dir", default="", help="Directory containing holdout_runner.py or tests/")
    parser.add_argument("--holdout-cmd", default="", help="Explicit holdout executable command string")
    parser.add_argument("--submission-dir", default="", help="Directory containing submission source")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="Subprocess timeout in seconds")
    parser.add_argument("--compute-profile", default="cpu_standard", choices=("cpu_micro", "cpu_standard", "external_artifact_eval"))
    parser.add_argument("--panel-blinded", action="store_true", help="Mark blinded Skeptic panel verified")
    parser.add_argument("--skeptic-families", default="", help="Comma-separated blinded Skeptic model families")
    parser.add_argument("--writer-model-family", default="", help="Optional writer model family for exclusion check")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    salt = os.environ.get(args.season_salt_env, "")
    if not salt and args.seed_pack and Path(args.seed_pack).is_file():
        pack = json.loads(Path(args.seed_pack).read_text(encoding="utf-8"))
        salt = str(pack.get("pack_digest_sha256") or "")
    if not salt:
        salt = "offline-dry-run-salt"

    seed_count = max(MIN_EMPIRICAL_SEEDS, args.seed_count)
    seeds = derive_blind_seeds(salt, args.swarm_id, args.commit_sha, count=seed_count)
    reseed_digests = derive_blind_seed_digests(salt, args.swarm_id, args.commit_sha, count=seed_count)
    outcome = execute_holdout_suite(
        holdout_dir=Path(args.holdout_dir) if args.holdout_dir else None,
        holdout_cmd=args.holdout_cmd or None,
        submission_dir=Path(args.submission_dir) if args.submission_dir else None,
        seeds=seeds,
        timeout_s=args.timeout_s,
    )
    skeptic_fams = [f.strip() for f in args.skeptic_families.split(",") if f.strip()]
    payload = build_eval_payload(
        oracle=args.oracle,
        metric_name=outcome["metric_name"],
        metric_value=outcome["metric_value"],
        metric_direction=outcome["metric_direction"],
        passed=outcome["passed"],
        wall_clock_s=outcome["wall_clock_s"],
        seeds=seeds,
        reseed_digests=reseed_digests,
        lcb_stats=outcome["lcb_stats"],
        canary=outcome["canary"],
        compute_profile=args.compute_profile,
        panel_blinded=args.panel_blinded,
        skeptic_families=skeptic_fams,
        writer_model_family=args.writer_model_family,
        stdout_meta=outcome["stdout_meta"],
        reason=outcome["reason"],
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
