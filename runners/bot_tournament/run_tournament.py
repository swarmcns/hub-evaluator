#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for cross-repo Code-a-Bot tournament evaluation.

Pure Python 3.9+ standard library only (zero external dependencies).
Runs the real ``runners.bot_tournament`` Swiss/Anchor engine against a
contributor bot under ``bots/u<id>/`` and baseline ``par_bots/`` using a
deterministic epoch seed pack, emitting:
  - ``cns-hub-eval.json`` with real Elo rating, ``replay_sha256``, and
    strictly numeric 20s HTML5 ``replay`` payload (matching
    ``swarmcns-hub/src/routes/attestations.ts``).
  - Optional standalone ``replay.json`` artifact for direct R2/viewer upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Support direct script execution (e.g. python3 _hub_evaluator/runners/bot_tournament/run_tournament.py)
if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[2])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from runners.bot_tournament.bracket import (  # noqa: E402
    AnchorBotSpec,
    DEFAULT_INITIAL_ELO,
    LadderBotSpec,
    run_swiss_placement,
)
from runners.bot_tournament.engine import (  # noqa: E402
    MAX_TURNS,
    WIN_SCORE,
    assert_replay_numeric_and_bounded,
    serialize_replay,
)
from runners.bot_tournament.slot_validator import validate_slot_directory  # noqa: E402

ANCHOR_DEFAULT_ELOS: dict[str, int] = {
    "greedy": 900,
    "defensive": 1100,
    "minimax": 1300,
}
FAST_GATE_MAX_TURNS: int = 25
_BOT_SLOT_DIR_RE = re.compile(r"^u([1-9][0-9]{0,18})$")
_CHANGED_SLOT_RE = re.compile(r"^bots/u([1-9][0-9]{0,18})/")
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]{0,18}$")


class TournamentRunnerError(ValueError):
    """Raised when tournament discovery, slot validation, or seed loading fails."""


def _has_bot_entrypoint(bot_dir: Path) -> bool:
    if not bot_dir.is_dir() or bot_dir.is_symlink():
        return False
    return any(
        (bot_dir / name).is_file() and not (bot_dir / name).is_symlink()
        for name in ("bot.py", "bot.js", "bot")
    )


def load_epoch_seed_pack(seed_pack_path: Path) -> tuple[str, int, list[int]]:
    """Load ``(epoch_pack_id, base_seed, seeds)`` from a deterministic seed pack JSON."""
    if not seed_pack_path.is_file() or seed_pack_path.is_symlink():
        raise TournamentRunnerError(f"Epoch seed pack not found: {seed_pack_path}")
    try:
        doc = json.loads(seed_pack_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TournamentRunnerError(f"Invalid epoch seed pack JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise TournamentRunnerError("Epoch seed pack must be a JSON object.")
    raw_seeds = doc.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise TournamentRunnerError("Epoch seed pack is missing a non-empty 'seeds' list.")
    seeds: list[int] = []
    for item in raw_seeds:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TournamentRunnerError("Epoch seed pack 'seeds' entries must be integers.")
        seeds.append(int(item))
    epoch_id = str(doc.get("epoch_pack_id") or seed_pack_path.stem).strip() or "E01"
    return epoch_id, seeds[0], seeds


def discover_anchor_bots(repo_dir: Path) -> list[AnchorBotSpec]:
    """Discover baseline anchor bots under ``<repo_dir>/par_bots/``."""
    par_root = repo_dir / "par_bots"
    if not par_root.is_dir() or par_root.is_symlink():
        raise TournamentRunnerError(f"Missing par_bots/ directory in {repo_dir}")
    anchors: list[AnchorBotSpec] = []
    next_id = -1
    for child in sorted(par_root.iterdir(), key=lambda p: p.name):
        if not _has_bot_entrypoint(child):
            continue
        label = child.name
        anchor_elo = ANCHOR_DEFAULT_ELOS.get(label.lower(), DEFAULT_INITIAL_ELO)
        anchors.append(
            AnchorBotSpec(
                bot_id=next_id,
                submission_id=f"par_{label}",
                label=label,
                bot_dir=child.resolve(),
                anchor_elo=anchor_elo,
            )
        )
        next_id -= 1
    if not anchors:
        raise TournamentRunnerError(f"No valid anchor bots found in {par_root}")
    return anchors


def _detect_changed_slot_ids(repo_dir: Path) -> list[int]:
    """Detect modified ``bots/u<id>/`` slots from the caller repo's git diff."""
    base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()
    diff_target = f"origin/{base_ref}...HEAD" if base_ref else "HEAD~1..HEAD"
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", diff_target],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        return []
    found: set[int] = set()
    for line in proc.stdout.splitlines():
        rel = line.strip().replace("\\", "/")
        m = _CHANGED_SLOT_RE.match(rel)
        if m:
            found.add(int(m.group(1)))
    return sorted(found)


def discover_challenger_and_ladder(
    repo_dir: Path,
    *,
    explicit_bot_dir: Path | None = None,
    pr_author_id: str | int | None = None,
    changed_files: Sequence[str] | None = None,
) -> tuple[LadderBotSpec, list[LadderBotSpec]]:
    """Resolve the challenger bot in ``bots/u<id>/`` and any other ladder opponents."""
    bots_root = repo_dir / "bots"
    all_slots: dict[int, Path] = {}
    if bots_root.is_dir() and not bots_root.is_symlink():
        for child in sorted(bots_root.iterdir(), key=lambda p: p.name):
            m = _BOT_SLOT_DIR_RE.fullmatch(child.name)
            if m and _has_bot_entrypoint(child):
                all_slots[int(m.group(1))] = child.resolve()

    challenger_id: int | None = None
    challenger_dir: Path | None = None

    if explicit_bot_dir is not None:
        resolved = explicit_bot_dir.resolve()
        if not _has_bot_entrypoint(resolved):
            raise TournamentRunnerError(f"Explicit bot directory has no entrypoint: {resolved}")
        m = _BOT_SLOT_DIR_RE.fullmatch(resolved.name)
        challenger_id = int(m.group(1)) if m else 10001
        challenger_dir = resolved
    elif pr_author_id is not None and str(pr_author_id).strip():
        raw_id = str(pr_author_id).strip()
        if not _POSITIVE_INT_RE.fullmatch(raw_id):
            raise TournamentRunnerError(f"Invalid --pr-author-id: {raw_id!r}")
        cid = int(raw_id)
        candidate = bots_root / f"u{cid}"
        if not _has_bot_entrypoint(candidate):
            raise TournamentRunnerError(f"Author bot slot not found or missing entrypoint: {candidate}")
        challenger_id = cid
        challenger_dir = candidate.resolve()
    else:
        changed_ids: list[int] = []
        if changed_files is not None:
            seen: set[int] = set()
            for f in changed_files:
                m = _CHANGED_SLOT_RE.match(str(f).strip().replace("\\", "/"))
                if m:
                    seen.add(int(m.group(1)))
            changed_ids = sorted(seen)
        else:
            changed_ids = _detect_changed_slot_ids(repo_dir)

        if len(changed_ids) > 1:
            raise TournamentRunnerError(
                f"PR modifies multiple bot slots ({changed_ids}); expected at most one."
            )
        if len(changed_ids) == 1:
            cid = changed_ids[0]
            candidate = bots_root / f"u{cid}"
            if not _has_bot_entrypoint(candidate):
                raise TournamentRunnerError(
                    f"Modified bot slot bots/u{cid}/ has no valid entrypoint."
                )
            challenger_id = cid
            challenger_dir = candidate.resolve()
        elif all_slots:
            challenger_id = max(all_slots.keys())
            challenger_dir = all_slots[challenger_id]

    if challenger_id is None or challenger_dir is None:
        raise TournamentRunnerError(f"No valid challenger bot found under {bots_root}")

    # Enforce author-slot integrity when bot lives under <repo_dir>/bots/u<id>
    expected_slot_dir = bots_root / f"u{challenger_id}"
    if expected_slot_dir.exists() and challenger_dir == expected_slot_dir.resolve():
        slot_res = validate_slot_directory(repo_dir, challenger_id)
        if not slot_res.ok:
            raise TournamentRunnerError(
                f"Bot slot bots/u{challenger_id}/ failed validation: {'; '.join(slot_res.errors)}"
            )

    challenger = LadderBotSpec(
        bot_id=challenger_id,
        submission_id=f"u{challenger_id}",
        bot_dir=challenger_dir,
        elo=DEFAULT_INITIAL_ELO,
    )
    ladder = [
        LadderBotSpec(
            bot_id=bid,
            submission_id=f"u{bid}",
            bot_dir=bdir,
            elo=DEFAULT_INITIAL_ELO,
        )
        for bid, bdir in sorted(all_slots.items())
        if bid != challenger_id
    ]
    return challenger, ladder


def run_tournament_eval(
    *,
    repo_dir: Path,
    seed_pack_path: Path,
    swarm_id: str,
    hub_url: str = "https://hub.swarmcns.ai",
    explicit_bot_dir: Path | None = None,
    pr_author_id: str | int | None = None,
    changed_files: Sequence[str] | None = None,
    mode: str = "subprocess",
    max_turns: int = MAX_TURNS,
    win_score: int = WIN_SCORE,
    swiss_rounds: int = 3,
    seeds_per_opponent: int = 1,
    fast_gate: bool = False,
    attested_run_id: str = "local",
    created_at_ms: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bytes, str]:
    """Execute a real Swiss/Anchor bot tournament and return eval + replay artifacts.

    When ``fast_gate=True``, runs a lightweight 1-match smoke test against the
    first baseline anchor bot (1 round, 1 seed, turns capped at
    ``FAST_GATE_MAX_TURNS``) with ``eval_mode="fast_gate"`` and
    ``ranked_eligible=False`` so smoke results are never confused with full
    ranked brackets.

    Returns ``(eval_payload, featured_replay, replay_bytes, replay_sha256)``.
    """
    t0 = time.monotonic()
    repo_resolved = repo_dir.resolve()
    epoch_pack_id, base_seed, _ = load_epoch_seed_pack(seed_pack_path.resolve())
    anchors = discover_anchor_bots(repo_resolved)
    challenger, ladder = discover_challenger_and_ladder(
        repo_resolved,
        explicit_bot_dir=explicit_bot_dir,
        pr_author_id=pr_author_id,
        changed_files=changed_files,
    )
    eff_mode = mode if mode in ("subprocess", "docker") else "subprocess"
    created_ts = int(created_at_ms if created_at_ms is not None else time.time() * 1000)

    if fast_gate:
        eval_mode = "fast_gate"
        ranked_eligible = False
        eff_anchors = anchors[:1]
        eff_ladder: list[LadderBotSpec] = []
        eff_swiss_rounds = 1
        eff_seeds_per_opponent = 1
        eff_max_turns = min(max_turns, FAST_GATE_MAX_TURNS)
    else:
        eval_mode = "full_bracket"
        ranked_eligible = True
        eff_anchors = anchors
        eff_ladder = ladder
        eff_swiss_rounds = swiss_rounds
        eff_seeds_per_opponent = seeds_per_opponent
        eff_max_turns = max_turns

    bracket = run_swiss_placement(
        challenger,
        eff_anchors,
        eff_ladder,
        swarm_id=swarm_id,
        epoch_pack_id=epoch_pack_id,
        base_seed=base_seed,
        swiss_rounds=eff_swiss_rounds,
        seeds_per_opponent=eff_seeds_per_opponent,
        mode=eff_mode,
        attested_run_id=attested_run_id,
        created_at=created_ts,
        max_turns=eff_max_turns,
        win_score=win_score,
    )
    elapsed = round(max(0.0, time.monotonic() - t0), 4)

    if not bracket.results or not bracket.matches:
        raise TournamentRunnerError("Tournament produced zero completed matches.")

    # Prefer the match against the highest-Elo anchor for the featured 20s replay
    anchor_elo_by_sub = {a.submission_id: a.anchor_elo for a in eff_anchors}
    featured_idx = max(
        range(len(bracket.matches)),
        key=lambda i: (
            anchor_elo_by_sub.get(bracket.matches[i].bot_b_submission_id, 0)
            + anchor_elo_by_sub.get(bracket.matches[i].bot_a_submission_id, 0),
            bracket.matches[i].turns,
            -i,
        ),
    )
    featured_replay = bracket.results[featured_idx].replay
    raw_len, gz_len = assert_replay_numeric_and_bounded(featured_replay)
    replay_bytes = serialize_replay(featured_replay)
    replay_sha256 = hashlib.sha256(replay_bytes).hexdigest()

    challenger_elo = int(bracket.standings[challenger.submission_id])
    wins = draws = losses = 0
    for rec in bracket.matches:
        is_a = rec.bot_a_submission_id == challenger.submission_id
        if rec.winner == "draw":
            draws += 1
        elif (rec.winner == "a" and is_a) or (rec.winner == "b" and not is_a):
            wins += 1
        else:
            losses += 1

    telemetry_trust = "no_net_sandbox_attested" if eff_mode == "docker" else "runner_metered"
    eval_payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "bot_tournament",
        "verification_oracle": "deterministic_sandbox",
        "eval_mode": eval_mode,
        "ranked_eligible": ranked_eligible,
        "metric_name": "elo_rating",
        "metric_value": challenger_elo,
        "metric_direction": "maximize",
        "passed": True,
        "weight_class": "bot_bracket",
        "provisional_window_days": 0,
        "wall_clock_s": elapsed,
        "telemetry_trust": telemetry_trust,
        "approved_base_monotonic": True,
        "hub_url": hub_url,
        "replay_sha256": replay_sha256,
        "replay": featured_replay,
        "tournament_summary": {
            "eval_mode": eval_mode,
            "ranked_eligible": ranked_eligible,
            "epoch_pack_id": epoch_pack_id,
            "base_seed": base_seed,
            "challenger_bot_id": challenger.bot_id,
            "challenger_submission_id": challenger.submission_id,
            "matches_played": len(bracket.matches),
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "standings": dict(sorted(bracket.standings.items(), key=lambda kv: (-kv[1], kv[0]))),
            "featured_match_id": bracket.matches[featured_idx].id,
            "replay_bytes": raw_len,
            "replay_gzip_bytes": gz_len,
            "execution_mode": eff_mode,
        },
    }
    return eval_payload, featured_replay, replay_bytes, replay_sha256


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmCNS Hub Code-a-Bot tournament evaluator")
    parser.add_argument("--repo-dir", required=True, help="Caller challenge repository root")
    parser.add_argument("--seed-pack", required=True, help="Epoch seed pack JSON path")
    parser.add_argument("--swarm-id", required=True, help="Canonical swarm slug (owner/repo)")
    parser.add_argument("--hub-url", default="https://hub.swarmcns.ai")
    parser.add_argument("--bot-dir", default="", help="Optional explicit challenger bot directory")
    parser.add_argument("--pr-author-id", default="", help="Optional PR author GitHub user ID")
    parser.add_argument("--mode", default="subprocess", choices=("subprocess", "docker"))
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--win-score", type=int, default=WIN_SCORE)
    parser.add_argument("--swiss-rounds", type=int, default=3)
    parser.add_argument("--seeds-per-opponent", type=int, default=1)
    parser.add_argument(
        "--fast-gate",
        action="store_true",
        help="Run lightweight 1-match baseline anchor smoke check (non-ranked)",
    )
    parser.add_argument("--replay-out", default="", help="Optional standalone replay.json output path")
    parser.add_argument("--out", required=True, help="Output cns-hub-eval.json path")
    args = parser.parse_args(argv)

    try:
        eval_payload, _, replay_bytes, replay_sha256 = run_tournament_eval(
            repo_dir=Path(args.repo_dir),
            seed_pack_path=Path(args.seed_pack),
            swarm_id=args.swarm_id,
            hub_url=args.hub_url,
            explicit_bot_dir=Path(args.bot_dir) if args.bot_dir else None,
            pr_author_id=args.pr_author_id or None,
            mode=args.mode,
            max_turns=max(1, args.max_turns),
            win_score=max(1, args.win_score),
            swiss_rounds=max(1, args.swiss_rounds),
            seeds_per_opponent=max(1, args.seeds_per_opponent),
            fast_gate=bool(args.fast_gate),
            attested_run_id=os.environ.get("GITHUB_RUN_ID", "local"),
        )
    except TournamentRunnerError as exc:
        print(f"TOURNAMENT_ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(eval_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.replay_out:
        replay_path = Path(args.replay_out)
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        replay_path.write_bytes(replay_bytes)

    summary = eval_payload["tournament_summary"]
    print(
        f"tournament_ok=true eval_mode={eval_payload['eval_mode']} "
        f"ranked_eligible={str(eval_payload['ranked_eligible']).lower()} "
        f"epoch={summary['epoch_pack_id']} "
        f"challenger={summary['challenger_submission_id']} "
        f"elo={eval_payload['metric_value']} "
        f"matches={summary['matches_played']} "
        f"replay_sha256={replay_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
