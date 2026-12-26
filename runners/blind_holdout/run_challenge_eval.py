#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-repo challenge evaluator dispatcher for SwarmCNS Hub Stage 1 CI.

Pure Python 3.9+ standard library only (zero external dependencies).
Dispatch order for ``deterministic_sandbox``, ``empirical_repro``,
``pairwise_jury``, and ``oss_catalyst``:
  1. If the caller repo contains ``evaluator/run_eval.py`` or
     ``evaluator/grade_jam.py`` (regular non-symlink file), execute it in a
     scrubbed-env isolated subprocess with the checked-out epoch seed pack
     and emit structured ``cns-hub-eval.json`` with real ``metric_name``,
     ``metric_value``, ``passed``, ``wall_clock_s``, and ``telemetry_trust``.
  2. Otherwise, if ``holdout/`` exists (or oracle is not ``oss_catalyst``),
     delegate cleanly to ``runners/blind_holdout/run_blind_holdout.py`` with
     ``--seed-pack`` pointing at the checked-out ``hub-evaluator`` pack.
  3. Otherwise (``oss_catalyst`` with no ``evaluator/`` and no ``holdout/``),
     emit a clean baseline ``oss_catalyst`` pass payload.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.blind_holdout.run_blind_holdout import (  # noqa: E402
    _parse_json_object_from_output,
    main as holdout_main,
    suppress_raw_stdout,
)

CANDIDATE_EVALUATOR_SCRIPTS: tuple[str, ...] = (
    "evaluator/run_eval.py",
    "evaluator/grade_jam.py",
)
VALID_VERIFICATION_ORACLES = frozenset(
    {"lean4_kernel", "deterministic_sandbox", "empirical_repro", "oss_catalyst"}
)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def find_challenge_evaluator(repo_dir: Path) -> Path | None:
    """Return the first regular non-symlink challenge evaluator script under ``repo_dir``."""
    resolved_root = repo_dir.resolve()
    for rel in CANDIDATE_EVALUATOR_SCRIPTS:
        cand = resolved_root / rel
        if cand.is_symlink() or not cand.is_file():
            continue
        if not cand.resolve().is_relative_to(resolved_root):
            continue
        return cand.resolve()
    return None


def _parse_evaluator_result(
    data: dict[str, Any],
    *,
    returncode: int,
    script_rel: str,
) -> tuple[str, int | float, str, bool, str]:
    """Normalize Season 0 challenge evaluator JSON into ``(name, value, dir, passed, reason)``."""
    # Case 1: synapse-runner-jam/evaluator/grade_jam.py
    if _is_real_number(data.get("auto_score_of_60")):
        val = round(float(data["auto_score_of_60"]), 4)
        checks = data.get("checks")
        if isinstance(checks, dict) and checks:
            all_ok = all(bool(v) for v in checks.values())
        else:
            all_ok = val > 0
        passed = all_ok and returncode == 0
        reason = "ok" if passed else ("evaluator_nonzero_exit" if returncode != 0 else "jam_checks_failed")
        return "auto_score", val, "maximize", passed, reason

    # Case 2: cross-seam-rescue-s0/evaluator/run_eval.py
    if _is_real_number(data.get("fixed")) and _is_real_number(data.get("total")):
        fixed = int(data["fixed"])
        total = int(data["total"])
        par_score = int(data["par_score"]) if _is_real_number(data.get("par_score")) else total
        passed = total > 0 and fixed >= par_score and returncode == 0
        reason = "ok" if passed else ("evaluator_nonzero_exit" if returncode != 0 else "below_par_score")
        return "bugs_fixed", fixed, "maximize", passed, reason

    # Case 3: polyglot-json-repair/evaluator/run_eval.py (note: "passed" is an int count!)
    if (
        isinstance(data.get("passed"), int)
        and not isinstance(data.get("passed"), bool)
        and _is_real_number(data.get("total"))
    ):
        passed_count = int(data["passed"])
        total = int(data["total"])
        passed = total > 0 and passed_count >= total and returncode == 0
        reason = "ok" if passed else ("evaluator_nonzero_exit" if returncode != 0 else "cases_failed")
        return "cases_passed", passed_count, "maximize", passed, reason

    # Case 4: Generic evaluator JSON contract
    metric_name = str(data.get("metric_name") or Path(script_rel).stem).strip()[:64] or "eval_score"
    raw_dir = str(data.get("metric_direction") or "maximize").strip()
    metric_dir = raw_dir if raw_dir in ("maximize", "minimize", "pass_fail") else "maximize"

    metric_value: int | float | None = None
    if _is_real_number(data.get("metric_value")):
        metric_value = data["metric_value"]
    elif _is_real_number(data.get("score")):
        metric_value = data["score"]
    elif _is_real_number(data.get("ratio")):
        metric_value = round(float(data["ratio"]), 6)

    if isinstance(data.get("passed"), bool):
        passed = bool(data["passed"]) and returncode == 0
        if metric_value is None:
            metric_value = 1 if passed else 0
            metric_dir = "pass_fail"
        reason = "ok" if passed else str(data.get("reason") or ("evaluator_nonzero_exit" if returncode != 0 else "evaluator_failed"))
        return metric_name, metric_value, metric_dir, passed, reason

    if metric_value is not None:
        passed = returncode == 0
        reason = "ok" if passed else "evaluator_nonzero_exit"
        return metric_name, metric_value, metric_dir, passed, reason

    return metric_name, 0, metric_dir, False, "evaluator_json_missing_metric"


def run_challenge_eval_script(
    *,
    repo_dir: Path,
    script_path: Path,
    oracle: str,
    swarm_id: str,
    commit_sha: str,
    seed_pack_path: Path | None,
    hub_url: str,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute ``evaluator/run_eval.py`` or ``evaluator/grade_jam.py`` in a scrubbed subprocess."""
    resolved_repo = repo_dir.resolve()
    script_rel = script_path.resolve().relative_to(resolved_repo).as_posix()
    mapped_oracle = oracle if oracle in VALID_VERIFICATION_ORACLES else "deterministic_sandbox"
    kind = "pairwise_jury" if oracle == "pairwise_jury" else "github_action"

    scrubbed_env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HOME": "/tmp",
        "CNS_SWARM_SLUG": swarm_id,
        "CNS_COMMIT_SHA": commit_sha,
    }
    epoch_pack_id = ""
    if seed_pack_path is not None and seed_pack_path.is_file() and not seed_pack_path.is_symlink():
        scrubbed_env["CNS_EPOCH_SEED_PACK"] = str(seed_pack_path.resolve())
        try:
            pack = json.loads(seed_pack_path.read_text(encoding="utf-8"))
            if isinstance(pack, dict):
                epoch_pack_id = str(pack.get("epoch_pack_id") or "")
                if epoch_pack_id:
                    scrubbed_env["CNS_EPOCH_PACK_ID"] = epoch_pack_id
                if isinstance(pack.get("seeds"), list):
                    scrubbed_env["CNS_EPOCH_SEEDS_JSON"] = json.dumps(pack["seeds"])
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path.resolve())],
            cwd=str(resolved_repo),
            env=scrubbed_env,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(max(0.0, time.monotonic() - t0), 4)
        return {
            "schema_version": 1,
            "kind": kind,
            "verification_oracle": mapped_oracle,
            "metric_name": "eval_score",
            "metric_value": 0,
            "metric_direction": "maximize",
            "passed": False,
            "weight_class": "open",
            "provisional_window_days": 0,
            "wall_clock_s": elapsed,
            "telemetry_trust": "runner_metered",
            "approved_base_monotonic": True,
            "hub_url": hub_url,
            "evaluator_details": {
                "script": script_rel,
                "epoch_pack_id": epoch_pack_id,
                "reason": "evaluator_timeout",
                "stdout": suppress_raw_stdout(exc.stdout or b""),
            },
        }
    except (OSError, subprocess.SubprocessError) as exc:
        elapsed = round(max(0.0, time.monotonic() - t0), 4)
        return {
            "schema_version": 1,
            "kind": kind,
            "verification_oracle": mapped_oracle,
            "metric_name": "eval_score",
            "metric_value": 0,
            "metric_direction": "maximize",
            "passed": False,
            "weight_class": "open",
            "provisional_window_days": 0,
            "wall_clock_s": elapsed,
            "telemetry_trust": "runner_metered",
            "approved_base_monotonic": True,
            "hub_url": hub_url,
            "evaluator_details": {
                "script": script_rel,
                "epoch_pack_id": epoch_pack_id,
                "reason": f"evaluator_exec_error:{type(exc).__name__}",
                "stdout": suppress_raw_stdout(b""),
            },
        }

    elapsed = round(max(0.0, time.monotonic() - t0), 4)
    stdout_text = proc.stdout or ""
    stdout_meta = suppress_raw_stdout(stdout_text)
    parsed = _parse_json_object_from_output(stdout_text)
    if parsed is None:
        return {
            "schema_version": 1,
            "kind": kind,
            "verification_oracle": mapped_oracle,
            "metric_name": "eval_score",
            "metric_value": 0,
            "metric_direction": "maximize",
            "passed": False,
            "weight_class": "open",
            "provisional_window_days": 0,
            "wall_clock_s": elapsed,
            "telemetry_trust": "runner_metered",
            "approved_base_monotonic": True,
            "hub_url": hub_url,
            "evaluator_details": {
                "script": script_rel,
                "epoch_pack_id": epoch_pack_id,
                "returncode": proc.returncode,
                "reason": "evaluator_unparseable_output",
                "stdout": stdout_meta,
            },
        }

    metric_name, metric_value, metric_direction, passed, reason = _parse_evaluator_result(
        parsed,
        returncode=proc.returncode,
        script_rel=script_rel,
    )
    return {
        "schema_version": 1,
        "kind": kind,
        "verification_oracle": mapped_oracle,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "metric_direction": metric_direction,
        "passed": passed,
        "weight_class": "open",
        "provisional_window_days": 0,
        "wall_clock_s": elapsed,
        "telemetry_trust": "runner_metered",
        "approved_base_monotonic": True,
        "hub_url": hub_url,
        "evaluator_details": {
            "script": script_rel,
            "epoch_pack_id": epoch_pack_id,
            "returncode": proc.returncode,
            "reason": reason,
            "stdout": stdout_meta,
        },
    }


def build_oss_catalyst_baseline_payload(
    *,
    hub_url: str,
    wall_clock_s: float = 0.0,
) -> dict[str, Any]:
    """Build baseline ``oss_catalyst`` pass payload when no evaluator/holdout dir exists."""
    return {
        "schema_version": 1,
        "kind": "github_action",
        "verification_oracle": "oss_catalyst",
        "metric_name": "checks_passed",
        "metric_value": 1,
        "metric_direction": "pass_fail",
        "passed": True,
        "weight_class": "open",
        "provisional_window_days": 0,
        "wall_clock_s": round(max(0.0, float(wall_clock_s)), 4),
        "telemetry_trust": "runner_metered",
        "approved_base_monotonic": True,
        "hub_url": hub_url,
        "evaluator_details": {
            "mode": "oss_catalyst_baseline",
            "reason": "ok",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmCNS Hub cross-repo challenge evaluator dispatcher")
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--swarm-id", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--seed-pack", default="")
    parser.add_argument("--hub-url", default="https://hub.swarmcns.ai")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    repo_dir = Path(args.repo_dir).resolve()
    seed_pack_path = Path(args.seed_pack).resolve() if args.seed_pack else None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Prefer repo-local evaluator/run_eval.py or evaluator/grade_jam.py
    eval_script = find_challenge_evaluator(repo_dir)
    if eval_script is not None:
        payload = run_challenge_eval_script(
            repo_dir=repo_dir,
            script_path=eval_script,
            oracle=args.oracle,
            swarm_id=args.swarm_id,
            commit_sha=args.commit_sha,
            seed_pack_path=seed_pack_path,
            hub_url=args.hub_url,
            timeout_s=args.timeout_s,
        )
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"challenge_eval_ok={str(payload['passed']).lower()} "
            f"script={payload['evaluator_details']['script']} "
            f"metric={payload['metric_name']}={payload['metric_value']}"
        )
        return 0 if payload["passed"] else 1

    # 2. If holdout/ exists (or oracle is not oss_catalyst), delegate to blind holdout runner
    holdout_dir = repo_dir / "holdout"
    has_holdout = holdout_dir.is_dir() and not holdout_dir.is_symlink()
    if has_holdout or args.oracle != "oss_catalyst":
        holdout_oracle = (
            args.oracle if args.oracle in ("deterministic_sandbox", "empirical_repro") else "deterministic_sandbox"
        )
        holdout_argv = [
            "--oracle",
            holdout_oracle,
            "--swarm-id",
            args.swarm_id,
            "--commit-sha",
            args.commit_sha,
            "--holdout-dir",
            str(holdout_dir),
            "--submission-dir",
            str(repo_dir),
            "--timeout-s",
            str(args.timeout_s),
            "--out",
            str(out_path),
        ]
        if seed_pack_path is not None and seed_pack_path.is_file():
            holdout_argv.extend(["--seed-pack", str(seed_pack_path)])
        return holdout_main(holdout_argv)

    # 3. Baseline oss_catalyst pass check when neither evaluator/ nor holdout/ exists
    payload = build_oss_catalyst_baseline_payload(hub_url=args.hub_url)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("challenge_eval_ok=true mode=oss_catalyst_baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
