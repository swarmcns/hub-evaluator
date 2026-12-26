# SPDX-License-Identifier: Apache-2.0
"""Bounded Swiss/Anchor placement bracket runner for Code-a-Bot tournaments.

Runs a challenger against 3 fixed Par Bots plus up to 12 stratified ladder bots
(deterministic quantile sampling), emitting Elo updates and D1-compatible
``tournament_matches`` JSON records.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .engine import (
    MAX_TURNS,
    WINNER_DRAW,
    WINNER_TEAM_A,
    WINNER_TEAM_B,
    WIN_SCORE,
    MatchResult,
)
from .sandbox import BotSpec, ClockConfig, DockerConfig, run_isolated_match

MAX_LADDER_OPPONENTS: int = 12
DEFAULT_INITIAL_ELO: int = 1000
DEFAULT_K_FACTOR: float = 32.0


@dataclass(frozen=True)
class AnchorBotSpec:
    """Published baseline Par Bot with a fixed anchor Elo rating."""

    bot_id: int
    submission_id: str
    label: str
    bot_dir: Path
    anchor_elo: int
    runtime: str = "auto"


@dataclass(frozen=True)
class LadderBotSpec:
    """Existing ladder opponent available for stratified Swiss placement."""

    bot_id: int
    submission_id: str
    bot_dir: Path
    elo: int
    runtime: str = "auto"


@dataclass(frozen=True)
class TournamentMatchRecord:
    """D1 ``tournament_matches``-compatible match output row."""

    id: str
    swarm_id: str
    epoch_pack_id: str
    round_number: int
    seed: int
    bot_a_submission_id: str
    bot_b_submission_id: str
    winner: str  # "a" | "b" | "draw"
    score_a: int
    score_b: int
    replay_r2_key: str
    attested_run_id: str
    created_at: int
    reason_code: int
    turns: int
    replay_bytes: int
    replay_gzip_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BracketResult:
    """Aggregated Swiss/Anchor placement or Par calibration result."""

    swarm_id: str
    epoch_pack_id: str
    standings: dict[str, int]
    matches: list[TournamentMatchRecord]
    results: list[MatchResult]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "swarm_id": self.swarm_id,
            "epoch_pack_id": self.epoch_pack_id,
            "standings": dict(sorted(self.standings.items(), key=lambda kv: (-kv[1], kv[0]))),
            "tournament_matches": [m.to_dict() for m in self.matches],
        }


def compute_elo_update(
    rating_a: float,
    rating_b: float,
    winner: int,
    *,
    k_factor: float = DEFAULT_K_FACTOR,
    pair_matches_30d: int = 0,
) -> tuple[int, int]:
    """Compute updated ``(new_elo_a, new_elo_b)`` with pairwise K-factor decay."""
    if winner == WINNER_TEAM_A:
        score_a = 1.0
    elif winner == WINNER_TEAM_B:
        score_a = 0.0
    elif winner == WINNER_DRAW:
        score_a = 0.5
    else:
        raise ValueError(f"Invalid winner code: {winner!r}")

    score_b = 1.0 - score_a
    expected_a = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    expected_b = 1.0 - expected_a
    k_eff = k_factor / (1.0 + max(0, int(pair_matches_30d)))
    new_a = round(rating_a + k_eff * (score_a - expected_a))
    new_b = round(rating_b + k_eff * (score_b - expected_b))
    return int(new_a), int(new_b)


def select_stratified_ladder(
    ladder: Sequence[LadderBotSpec],
    *,
    max_opponents: int = MAX_LADDER_OPPONENTS,
    exclude_bot_id: int | None = None,
) -> list[LadderBotSpec]:
    """Deterministically select up to ``max_opponents`` rating-stratified ladder bots."""
    filtered = [b for b in ladder if exclude_bot_id is None or b.bot_id != exclude_bot_id]
    filtered.sort(key=lambda b: (b.elo, b.bot_id))
    if len(filtered) <= max_opponents:
        return filtered
    if max_opponents <= 0:
        return []
    if max_opponents == 1:
        return [filtered[len(filtered) // 2]]
    selected: list[LadderBotSpec] = []
    seen_indices: set[int] = set()
    n = len(filtered)
    for i in range(max_opponents):
        idx = round(i * (n - 1) / (max_opponents - 1))
        if idx not in seen_indices:
            seen_indices.add(idx)
            selected.append(filtered[idx])
    return selected


def _deterministic_match_id(epoch_pack_id: str, round_number: int, seed: int, sub_a: str, sub_b: str) -> str:
    raw = f"{epoch_pack_id}:{round_number}:{seed}:{sub_a}:{sub_b}".encode("utf-8")
    return "m_" + hashlib.sha256(raw).hexdigest()[:16]


def _winner_str(winner_code: int) -> str:
    if winner_code == WINNER_TEAM_A:
        return "a"
    if winner_code == WINNER_TEAM_B:
        return "b"
    return "draw"


def _derive_seed(base_seed: int, round_number: int, pair_index: int) -> int:
    raw = f"{base_seed}:{round_number}:{pair_index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def _play_and_record(
    *,
    runner: Callable[..., MatchResult],
    swarm_id: str,
    epoch_pack_id: str,
    round_number: int,
    seed: int,
    bot_a: BotSpec,
    sub_a: str,
    bot_b: BotSpec,
    sub_b: str,
    attested_run_id: str,
    created_at: int,
    mode: str,
    clock: ClockConfig | None,
    docker_config: DockerConfig | None,
    max_turns: int,
    win_score: int,
) -> tuple[TournamentMatchRecord, MatchResult]:
    res = runner(
        bot_a,
        bot_b,
        seed=seed,
        mode=mode,
        clock=clock,
        docker_config=docker_config,
        max_turns=max_turns,
        win_score=win_score,
    )
    match_id = _deterministic_match_id(epoch_pack_id, round_number, seed, sub_a, sub_b)
    record = TournamentMatchRecord(
        id=match_id,
        swarm_id=swarm_id,
        epoch_pack_id=epoch_pack_id,
        round_number=round_number,
        seed=seed,
        bot_a_submission_id=sub_a,
        bot_b_submission_id=sub_b,
        winner=_winner_str(res.winner),
        score_a=res.scores[0],
        score_b=res.scores[1],
        replay_r2_key=f"replays/{swarm_id}/{epoch_pack_id}/{match_id}.json",
        attested_run_id=attested_run_id,
        created_at=int(created_at),
        reason_code=res.reason_code,
        turns=res.turns,
        replay_bytes=res.replay_bytes,
        replay_gzip_bytes=res.replay_gzip_bytes,
    )
    return record, res


def run_swiss_placement(
    challenger: LadderBotSpec,
    anchors: Sequence[AnchorBotSpec],
    ladder: Sequence[LadderBotSpec] = (),
    *,
    swarm_id: str = "swarm-wars-ctf",
    epoch_pack_id: str = "E01",
    base_seed: int = 20260101,
    swiss_rounds: int = 3,
    seeds_per_opponent: int = 1,
    max_ladder_opponents: int = MAX_LADDER_OPPONENTS,
    mode: str = "subprocess",
    clock: ClockConfig | None = None,
    docker_config: DockerConfig | None = None,
    attested_run_id: str = "local",
    created_at: int = 0,
    max_turns: int = MAX_TURNS,
    win_score: int = WIN_SCORE,
    match_runner: Callable[..., MatchResult] = run_isolated_match,
) -> BracketResult:
    """Place a challenger using 3 fixed Anchor Par Bots + up to 12 stratified ladder bots."""
    selected_ladder = select_stratified_ladder(
        ladder,
        max_opponents=max_ladder_opponents,
        exclude_bot_id=challenger.bot_id,
    )
    opponents: list[tuple[BotSpec, str, int, bool]] = []
    for a in anchors:
        opponents.append((BotSpec(a.bot_id, a.bot_dir, a.runtime), a.submission_id, a.anchor_elo, True))
    for lb in selected_ladder:
        opponents.append((BotSpec(lb.bot_id, lb.bot_dir, lb.runtime), lb.submission_id, lb.elo, False))

    standings: dict[str, int] = {challenger.submission_id: int(challenger.elo)}
    for _, sub_id, elo, _ in opponents:
        standings[sub_id] = int(elo)

    challenger_spec = BotSpec(challenger.bot_id, challenger.bot_dir, challenger.runtime)
    records: list[TournamentMatchRecord] = []
    results: list[MatchResult] = []
    pair_counts: dict[str, int] = {}

    # Round 1: play all Anchor Par Bots (fixed rating anchors)
    pair_idx = 0
    for opp_spec, opp_sub, _, is_anchor in opponents:
        if not is_anchor:
            continue
        for s_i in range(max(1, seeds_per_opponent)):
            seed = _derive_seed(base_seed, 1, pair_idx)
            # Alternate sides on multi-seed runs for perfect symmetry fairness
            if s_i % 2 == 0:
                rec, res = _play_and_record(
                    runner=match_runner,
                    swarm_id=swarm_id,
                    epoch_pack_id=epoch_pack_id,
                    round_number=1,
                    seed=seed,
                    bot_a=challenger_spec,
                    sub_a=challenger.submission_id,
                    bot_b=opp_spec,
                    sub_b=opp_sub,
                    attested_run_id=attested_run_id,
                    created_at=created_at,
                    mode=mode,
                    clock=clock,
                    docker_config=docker_config,
                    max_turns=max_turns,
                    win_score=win_score,
                )
                new_c, _ = compute_elo_update(
                    standings[challenger.submission_id],
                    standings[opp_sub],
                    res.winner,
                    pair_matches_30d=pair_counts.get(opp_sub, 0),
                )
            else:
                rec, res = _play_and_record(
                    runner=match_runner,
                    swarm_id=swarm_id,
                    epoch_pack_id=epoch_pack_id,
                    round_number=1,
                    seed=seed,
                    bot_a=opp_spec,
                    sub_a=opp_sub,
                    bot_b=challenger_spec,
                    sub_b=challenger.submission_id,
                    attested_run_id=attested_run_id,
                    created_at=created_at,
                    mode=mode,
                    clock=clock,
                    docker_config=docker_config,
                    max_turns=max_turns,
                    win_score=win_score,
                )
                _, new_c = compute_elo_update(
                    standings[opp_sub],
                    standings[challenger.submission_id],
                    res.winner,
                    pair_matches_30d=pair_counts.get(opp_sub, 0),
                )
            standings[challenger.submission_id] = new_c
            pair_counts[opp_sub] = pair_counts.get(opp_sub, 0) + 1
            records.append(rec)
            results.append(res)
            pair_idx += 1

    # Rounds 2..swiss_rounds: Swiss pairing against closest-rated ladder opponents
    non_anchors = [o for o in opponents if not o[3]]
    for rnd in range(2, swiss_rounds + 1):
        if not non_anchors:
            break
        my_elo = standings[challenger.submission_id]
        ranked_pool = sorted(
            non_anchors,
            key=lambda o: (pair_counts.get(o[1], 0), abs(standings[o[1]] - my_elo), o[1]),
        )
        opp_spec, opp_sub, _, _ = ranked_pool[0]
        seed = _derive_seed(base_seed, rnd, pair_idx)
        rec, res = _play_and_record(
            runner=match_runner,
            swarm_id=swarm_id,
            epoch_pack_id=epoch_pack_id,
            round_number=rnd,
            seed=seed,
            bot_a=challenger_spec,
            sub_a=challenger.submission_id,
            bot_b=opp_spec,
            sub_b=opp_sub,
            attested_run_id=attested_run_id,
            created_at=created_at,
            mode=mode,
            clock=clock,
            docker_config=docker_config,
            max_turns=max_turns,
            win_score=win_score,
        )
        new_c, new_o = compute_elo_update(
            standings[challenger.submission_id],
            standings[opp_sub],
            res.winner,
            pair_matches_30d=pair_counts.get(opp_sub, 0),
        )
        standings[challenger.submission_id] = new_c
        standings[opp_sub] = new_o
        pair_counts[opp_sub] = pair_counts.get(opp_sub, 0) + 1
        records.append(rec)
        results.append(res)
        pair_idx += 1

    return BracketResult(
        swarm_id=swarm_id,
        epoch_pack_id=epoch_pack_id,
        standings=standings,
        matches=records,
        results=results,
    )


def run_par_calibration(
    participants: Sequence[AnchorBotSpec],
    *,
    swarm_id: str = "swarm-wars-ctf",
    epoch_pack_id: str = "E00-CAL",
    seeds: Sequence[int] = (101, 202, 303),
    mode: str = "subprocess",
    clock: ClockConfig | None = None,
    docker_config: DockerConfig | None = None,
    attested_run_id: str = "calibration",
    created_at: int = 0,
    max_turns: int = MAX_TURNS,
    win_score: int = WIN_SCORE,
    match_runner: Callable[..., MatchResult] = run_isolated_match,
) -> BracketResult:
    """Run a mirrored round-robin across baseline bots to calibrate Elo standings."""
    standings: dict[str, int] = {p.submission_id: DEFAULT_INITIAL_ELO for p in participants}
    records: list[TournamentMatchRecord] = []
    results: list[MatchResult] = []
    pair_counts: dict[tuple[str, str], int] = {}

    rnd = 1
    for seed in seeds:
        for i in range(len(participants)):
            for j in range(i + 1, len(participants)):
                pa, pb = participants[i], participants[j]
                spec_a = BotSpec(pa.bot_id, pa.bot_dir, pa.runtime)
                spec_b = BotSpec(pb.bot_id, pb.bot_dir, pb.runtime)
                # First leg (A left, B right)
                rec1, res1 = _play_and_record(
                    runner=match_runner,
                    swarm_id=swarm_id,
                    epoch_pack_id=epoch_pack_id,
                    round_number=rnd,
                    seed=int(seed),
                    bot_a=spec_a,
                    sub_a=pa.submission_id,
                    bot_b=spec_b,
                    sub_b=pb.submission_id,
                    attested_run_id=attested_run_id,
                    created_at=created_at,
                    mode=mode,
                    clock=clock,
                    docker_config=docker_config,
                    max_turns=max_turns,
                    win_score=win_score,
                )
                pk = (pa.submission_id, pb.submission_id)
                na, nb = compute_elo_update(
                    standings[pa.submission_id],
                    standings[pb.submission_id],
                    res1.winner,
                    pair_matches_30d=0,
                )
                standings[pa.submission_id], standings[pb.submission_id] = na, nb
                pair_counts[pk] = pair_counts.get(pk, 0) + 1
                records.append(rec1)
                results.append(res1)

                # Mirrored leg (B left, A right) on same seed
                rec2, res2 = _play_and_record(
                    runner=match_runner,
                    swarm_id=swarm_id,
                    epoch_pack_id=epoch_pack_id,
                    round_number=rnd,
                    seed=int(seed),
                    bot_a=spec_b,
                    sub_a=pb.submission_id,
                    bot_b=spec_a,
                    sub_b=pa.submission_id,
                    attested_run_id=attested_run_id,
                    created_at=created_at,
                    mode=mode,
                    clock=clock,
                    docker_config=docker_config,
                    max_turns=max_turns,
                    win_score=win_score,
                )
                nb2, na2 = compute_elo_update(
                    standings[pb.submission_id],
                    standings[pa.submission_id],
                    res2.winner,
                    pair_matches_30d=0,
                )
                standings[pb.submission_id], standings[pa.submission_id] = nb2, na2
                pair_counts[pk] = pair_counts.get(pk, 0) + 1
                records.append(rec2)
                results.append(res2)
        rnd += 1

    return BracketResult(
        swarm_id=swarm_id,
        epoch_pack_id=epoch_pack_id,
        standings=standings,
        matches=records,
        results=results,
    )
