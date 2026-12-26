# SPDX-License-Identifier: Apache-2.0
"""Deterministic seeded 2D grid Packet Capture-the-Flag (swarm-wars-ctf) engine.

Protocol invariants:
  - Pure integer JSON lines between Referee and Bots (zero bot strings accepted).
  - Strictly numeric, bot-string-free JSON replay output (every leaf value is an ``int``).
  - Bounded replay size: ``<= 512 KiB`` raw UTF-8 JSON and ``<= 256 KiB`` gzipped.
  - Seed-deterministic symmetric maps with BFS-verified connectivity.

Wire Protocol (v1):
  Init line (Referee -> Bot, once at match start):
    [1, team_id, width, height, max_turns, my_base_x, my_base_y,
     opp_base_x, opp_base_y, num_walls, wx0, wy0, ...]

  Turn line (Referee -> Bot, every turn):
    [turn, score_me, score_opp,
     my_flag_x, my_flag_y, my_flag_carrier,
     opp_flag_x, opp_flag_y, opp_flag_carrier,
     a0_x, a0_y, a0_carry, a1_x, a1_y, a1_carry,
     e0_x, e0_y, e0_carry, e1_x, e1_y, e1_carry,
     num_packets, px0, py0, ...]
    where carrier is -1 if at home, 0/1 if held by own agent, 2/3 if held by opponent.

  Action line (Bot -> Referee, every turn):
    [a0, a1] where each action is an int in {0:STAY, 1:UP, 2:DOWN, 3:LEFT, 4:RIGHT}.
"""

from __future__ import annotations

import gzip
import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

PROTOCOL_VERSION: int = 1
GRID_WIDTH: int = 13
GRID_HEIGHT: int = 9
MAX_TURNS: int = 120
WIN_SCORE: int = 15
REPLAY_DURATION_MS: int = 20000

FLAG_SCORE: int = 5
PACKET_SCORE: int = 1
TAG_SCORE: int = 1
PACKET_RESPAWN_TURNS: int = 10
MAX_PACKETS: int = 3

ACTION_STAY: int = 0
ACTION_UP: int = 1
ACTION_DOWN: int = 2
ACTION_LEFT: int = 3
ACTION_RIGHT: int = 4

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    ACTION_STAY: (0, 0),
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
}

MAX_ACTION_LINE_BYTES: int = 256
MAX_REPLAY_BYTES: int = 512 * 1024  # 512 KiB
MAX_REPLAY_GZIP_BYTES: int = 256 * 1024  # 256 KiB

# Numeric winner codes
WINNER_TEAM_A: int = 0
WINNER_TEAM_B: int = 1
WINNER_DRAW: int = 2

# Numeric termination reason codes (zero strings in replay JSON)
REASON_SCORE_LIMIT: int = 0
REASON_TURN_LIMIT: int = 1
REASON_TIMEOUT_CPU: int = 2
REASON_TIMEOUT_WALL: int = 3
REASON_INVALID_IO: int = 4
REASON_CRASH: int = 5
REASON_SANDBOX_ERROR: int = 6

REASON_CODES: dict[int, str] = {
    REASON_SCORE_LIMIT: "score_limit",
    REASON_TURN_LIMIT: "turn_limit",
    REASON_TIMEOUT_CPU: "timeout_cpu",
    REASON_TIMEOUT_WALL: "timeout_wall",
    REASON_INVALID_IO: "invalid_io",
    REASON_CRASH: "crash",
    REASON_SANDBOX_ERROR: "sandbox_error",
}

# Numeric frame event codes
EVENT_PACKET_PICKUP_A: int = 1
EVENT_PACKET_PICKUP_B: int = 2
EVENT_FLAG_STEAL_A: int = 3
EVENT_FLAG_STEAL_B: int = 4
EVENT_FLAG_CAPTURE_A: int = 5
EVENT_FLAG_CAPTURE_B: int = 6
EVENT_TAG_BY_A: int = 7
EVENT_TAG_BY_B: int = 8

BASE_A: tuple[int, int] = (1, 4)
BASE_B: tuple[int, int] = (GRID_WIDTH - 2, 4)
SPAWNS_A: tuple[tuple[int, int], tuple[int, int]] = ((2, 3), (2, 5))
SPAWNS_B: tuple[tuple[int, int], tuple[int, int]] = ((GRID_WIDTH - 3, 3), (GRID_WIDTH - 3, 5))
MID_X: int = GRID_WIDTH // 2


class BotFaultError(Exception):
    """Raised internally when a bot violates I/O, clock, or runtime limits."""

    def __init__(self, reason_code: int, detail: str = "") -> None:
        super().__init__(detail or REASON_CODES.get(reason_code, "fault"))
        self.reason_code = int(reason_code)


class BotTransport(Protocol):
    """Abstract turn-by-turn transport implemented by sandbox runners."""

    def send_init(self, line: str) -> None: ...

    def step(self, line: str) -> str: ...

    @property
    def cpu_time_us(self) -> int: ...

    def close(self) -> None: ...


@dataclass
class GameState:
    """Mutable deterministic simulation state owned solely by the Referee."""

    seed: int
    width: int = GRID_WIDTH
    height: int = GRID_HEIGHT
    max_turns: int = MAX_TURNS
    walls: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    turn: int = 0
    scores: list[int] = field(default_factory=lambda: [0, 0])
    # Agents: [team0_a0, team0_a1, team1_a0, team1_a1]
    agents: list[list[int]] = field(
        default_factory=lambda: [
            [SPAWNS_A[0][0], SPAWNS_A[0][1]],
            [SPAWNS_A[1][0], SPAWNS_A[1][1]],
            [SPAWNS_B[0][0], SPAWNS_B[0][1]],
            [SPAWNS_B[1][0], SPAWNS_B[1][1]],
        ]
    )
    # Flag carrier global agent index (-1 means at home base)
    flag_carrier: list[int] = field(default_factory=lambda: [-1, -1])
    packets: list[tuple[int, int]] = field(default_factory=list)
    packet_cooldowns: list[int] = field(default_factory=list)
    captures: list[int] = field(default_factory=lambda: [0, 0])
    tags: list[int] = field(default_factory=lambda: [0, 0])
    packets_collected: list[int] = field(default_factory=lambda: [0, 0])
    packet_slots: tuple[tuple[int, int], ...] = ()

    def flag_pos(self, team: int) -> tuple[int, int]:
        carrier = self.flag_carrier[team]
        if carrier == -1:
            return BASE_A if team == 0 else BASE_B
        return (self.agents[carrier][0], self.agents[carrier][1])

    def is_passable(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height and (x, y) not in self.walls


@dataclass(frozen=True)
class MatchResult:
    """Completed match summary returned by the Referee."""

    seed: int
    bot_a_id: int
    bot_b_id: int
    winner: int  # 0=A, 1=B, 2=draw
    reason_code: int
    scores: tuple[int, int]
    turns: int
    cpu_us: tuple[int, int]
    replay: dict[str, Any]
    replay_bytes: int
    replay_gzip_bytes: int


def _bfs_reachable(
    start: tuple[int, int],
    walls: set[tuple[int, int]],
    width: int = GRID_WIDTH,
    height: int = GRID_HEIGHT,
) -> set[tuple[int, int]]:
    if start in walls:
        return set()
    visited = {start}
    q = deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append((nx, ny))
    return visited


def generate_map(seed: int) -> tuple[frozenset[tuple[int, int]], tuple[tuple[int, int], ...]]:
    """Generate a symmetric, BFS-connected CTF grid and initial packet slots."""
    rng = random.Random(int(seed) & 0xFFFFFFFFFFFFFFFF)
    reserved = {
        BASE_A,
        BASE_B,
        SPAWNS_A[0],
        SPAWNS_A[1],
        SPAWNS_B[0],
        SPAWNS_B[1],
        (MID_X, 4),
        (1, 3),
        (1, 5),
        (GRID_WIDTH - 2, 3),
        (GRID_WIDTH - 2, 5),
        (2, 4),
        (GRID_WIDTH - 3, 4),
    }

    walls: set[tuple[int, int]] = set()
    # Deterministic symmetric candidate pillars on left half + mirror
    candidates: list[tuple[int, int]] = []
    for x in range(3, MID_X):
        for y in range(1, GRID_HEIGHT - 1):
            if (x, y) not in reserved:
                candidates.append((x, y))
    rng.shuffle(candidates)

    target_pairs = 5 + rng.randint(0, 3)
    for x, y in candidates:
        if len(walls) >= target_pairs * 2:
            break
        mx = GRID_WIDTH - 1 - x
        trial = walls | {(x, y), (mx, y)}
        reach = _bfs_reachable(BASE_A, trial)
        total_open = GRID_WIDTH * GRID_HEIGHT - len(trial)
        if BASE_B in reach and (MID_X, 4) in reach and len(reach) == total_open:
            walls = trial

    # Symmetric center obstacle occasionally (leaves top/bottom lanes open)
    if rng.randint(0, 1) == 1:
        for cy in (2, GRID_HEIGHT - 3):
            trial = walls | {(MID_X, cy)}
            reach = _bfs_reachable(BASE_A, trial)
            if len(reach) == GRID_WIDTH * GRID_HEIGHT - len(trial):
                walls = trial

    # 3 symmetric neutral packet slots on center line (fallback to mirrored open cells)
    preferred_mid = [(MID_X, 4), (MID_X, 1), (MID_X, GRID_HEIGHT - 2)]
    slots: list[tuple[int, int]] = []
    for cell in preferred_mid:
        if cell not in walls and cell not in reserved or cell == (MID_X, 4):
            if cell not in walls and cell not in slots:
                slots.append(cell)
    if len(slots) < MAX_PACKETS:
        for y in range(GRID_HEIGHT):
            cell = (MID_X, y)
            if cell not in walls and cell not in slots:
                slots.append(cell)
            if len(slots) >= MAX_PACKETS:
                break

    return frozenset(walls), tuple(slots[:MAX_PACKETS])


def create_initial_state(seed: int) -> GameState:
    walls, packet_slots = generate_map(seed)
    return GameState(
        seed=int(seed),
        walls=walls,
        packets=list(packet_slots),
        packet_slots=packet_slots,
    )


def format_init_line(state: GameState, team: int) -> str:
    my_base = BASE_A if team == 0 else BASE_B
    opp_base = BASE_B if team == 0 else BASE_A
    sorted_walls = sorted(state.walls)
    payload: list[int] = [
        PROTOCOL_VERSION,
        int(team),
        state.width,
        state.height,
        state.max_turns,
        my_base[0],
        my_base[1],
        opp_base[0],
        opp_base[1],
        len(sorted_walls),
    ]
    for wx, wy in sorted_walls:
        payload.append(wx)
        payload.append(wy)
    return json.dumps(payload, separators=(",", ":"))


def _perspective_carrier(global_carrier: int, team: int) -> int:
    if global_carrier == -1:
        return -1
    if team == 0:
        return global_carrier
    # Team 1 sees agents 2,3 as 0,1 and agents 0,1 as 2,3
    return global_carrier - 2 if global_carrier >= 2 else global_carrier + 2


def format_turn_line(state: GameState, team: int) -> str:
    opp = 1 - team
    my_fx, my_fy = state.flag_pos(team)
    opp_fx, opp_fy = state.flag_pos(opp)
    my_fc = _perspective_carrier(state.flag_carrier[team], team)
    opp_fc = _perspective_carrier(state.flag_carrier[opp], team)

    my_indices = (0, 1) if team == 0 else (2, 3)
    opp_indices = (2, 3) if team == 0 else (0, 1)

    payload: list[int] = [
        state.turn,
        state.scores[team],
        state.scores[opp],
        my_fx,
        my_fy,
        my_fc,
        opp_fx,
        opp_fy,
        opp_fc,
    ]
    for idx in my_indices:
        ax, ay = state.agents[idx]
        carrying = 1 if state.flag_carrier[opp] == idx else 0
        payload.extend((ax, ay, carrying))
    for idx in opp_indices:
        ex, ey = state.agents[idx]
        carrying = 1 if state.flag_carrier[team] == idx else 0
        payload.extend((ex, ey, carrying))

    payload.append(len(state.packets))
    for px, py in sorted(state.packets):
        payload.extend((px, py))

    return json.dumps(payload, separators=(",", ":"))


def parse_bot_actions(raw_line: str) -> tuple[int, int]:
    """Strictly parse a bot's stdout response as two integers in ``0..4``.

    Rejects strings, booleans, floats, extra elements, trailing garbage, or oversize lines.
    """
    if not isinstance(raw_line, str):
        raise BotFaultError(REASON_INVALID_IO, "non_string_frame")
    encoded = raw_line.encode("utf-8", errors="strict")
    if len(encoded) > MAX_ACTION_LINE_BYTES:
        raise BotFaultError(REASON_INVALID_IO, "line_too_large")
    stripped = raw_line.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        raise BotFaultError(REASON_INVALID_IO, "empty_or_multiline")
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError) as exc:
        raise BotFaultError(REASON_INVALID_IO, "invalid_json") from exc
    if not isinstance(parsed, list) or len(parsed) != 2:
        raise BotFaultError(REASON_INVALID_IO, "expected_pair")
    out: list[int] = []
    for item in parsed:
        if isinstance(item, bool) or not isinstance(item, int):
            raise BotFaultError(REASON_INVALID_IO, "non_integer_action")
        if item not in ACTION_DELTAS:
            raise BotFaultError(REASON_INVALID_IO, "action_out_of_range")
        out.append(item)
    return (out[0], out[1])


def _agent_team(idx: int) -> int:
    return 0 if idx < 2 else 1


def _agent_spawn(idx: int) -> tuple[int, int]:
    if idx == 0:
        return SPAWNS_A[0]
    if idx == 1:
        return SPAWNS_A[1]
    if idx == 2:
        return SPAWNS_B[0]
    return SPAWNS_B[1]


def _encode_frame(state: GameState, events: list[int]) -> list[Any]:
    fa_x, fa_y = state.flag_pos(0)
    fb_x, fb_y = state.flag_pos(1)
    flat_packets: list[int] = []
    for px, py in sorted(state.packets):
        flat_packets.extend((px, py))

    return [
        state.turn,
        state.scores[0],
        state.scores[1],
        fa_x,
        fa_y,
        state.flag_carrier[0],
        fb_x,
        fb_y,
        state.flag_carrier[1],
        state.agents[0][0],
        state.agents[0][1],
        1 if state.flag_carrier[1] == 0 else 0,
        state.agents[1][0],
        state.agents[1][1],
        1 if state.flag_carrier[1] == 1 else 0,
        state.agents[2][0],
        state.agents[2][1],
        1 if state.flag_carrier[0] == 2 else 0,
        state.agents[3][0],
        state.agents[3][1],
        1 if state.flag_carrier[0] == 3 else 0,
        flat_packets,
        events,
    ]


def step_state(
    state: GameState,
    actions_a: tuple[int, int],
    actions_b: tuple[int, int],
) -> list[int]:
    """Advance the simulation by one deterministic turn. Returns numeric event codes."""
    events: list[int] = []
    prev_pos = [(a[0], a[1]) for a in state.agents]
    desired: list[tuple[int, int]] = []
    all_actions = (actions_a[0], actions_a[1], actions_b[0], actions_b[1])

    for i, act in enumerate(all_actions):
        dx, dy = ACTION_DELTAS[act]
        px, py = prev_pos[i]
        nx, ny = px + dx, py + dy
        if state.is_passable(nx, ny):
            desired.append((nx, ny))
        else:
            desired.append((px, py))

    # Resolve friendly collisions deterministically (stay if contesting same tile)
    for team_start in (0, 2):
        i0, i1 = team_start, team_start + 1
        if desired[i0] == desired[i1]:
            desired[i0] = prev_pos[i0]
            desired[i1] = prev_pos[i1]
        elif desired[i0] == prev_pos[i1] and desired[i1] == prev_pos[i0]:
            desired[i0] = prev_pos[i0]
            desired[i1] = prev_pos[i1]

    # Detect opposing collisions / swaps
    to_respawn: set[int] = set()
    bounced: set[int] = set()
    for a_idx in (0, 1):
        for b_idx in (2, 3):
            same_cell = desired[a_idx] == desired[b_idx]
            swap = desired[a_idx] == prev_pos[b_idx] and desired[b_idx] == prev_pos[a_idx]
            if not (same_cell or swap):
                continue
            meet_x = desired[a_idx][0] if same_cell else prev_pos[a_idx][0]
            if meet_x < MID_X:
                # Team 0 territory: Team 0 tags Team 1
                to_respawn.add(b_idx)
                state.tags[0] += 1
                state.scores[0] += TAG_SCORE
                events.append(EVENT_TAG_BY_A)
            elif meet_x > MID_X:
                # Team 1 territory: Team 1 tags Team 0
                to_respawn.add(a_idx)
                state.tags[1] += 1
                state.scores[1] += TAG_SCORE
                events.append(EVENT_TAG_BY_B)
            else:
                bounced.add(a_idx)
                bounced.add(b_idx)

    # Apply final positions
    for i in range(4):
        if i in to_respawn:
            sx, sy = _agent_spawn(i)
            state.agents[i] = [sx, sy]
            opp_team = 1 - _agent_team(i)
            if state.flag_carrier[opp_team] == i:
                state.flag_carrier[opp_team] = -1
        elif i in bounced:
            state.agents[i] = [prev_pos[i][0], prev_pos[i][1]]
        else:
            state.agents[i] = [desired[i][0], desired[i][1]]

    # Packet pickups (deterministic agent index order)
    if state.packets:
        remaining: list[tuple[int, int]] = []
        claimed_packets: set[int] = set()
        for p_idx, ppos in enumerate(state.packets):
            picked_by = -1
            for a_idx in range(4):
                if a_idx in to_respawn:
                    continue
                if (state.agents[a_idx][0], state.agents[a_idx][1]) == ppos:
                    picked_by = a_idx
                    break
            if picked_by != -1:
                team = _agent_team(picked_by)
                state.scores[team] += PACKET_SCORE
                state.packets_collected[team] += 1
                state.packet_cooldowns.append(PACKET_RESPAWN_TURNS)
                claimed_packets.add(p_idx)
                events.append(EVENT_PACKET_PICKUP_A if team == 0 else EVENT_PACKET_PICKUP_B)
            else:
                remaining.append(ppos)
        state.packets = remaining

    # Packet respawns
    if state.packet_cooldowns:
        next_cd: list[int] = []
        occupied = {(a[0], a[1]) for a in state.agents} | set(state.packets)
        for cd in state.packet_cooldowns:
            rem = cd - 1
            if rem <= 0:
                spawned = False
                for slot in state.packet_slots:
                    if slot not in occupied and slot not in state.walls:
                        state.packets.append(slot)
                        occupied.add(slot)
                        spawned = True
                        break
                if not spawned:
                    next_cd.append(1)
            else:
                next_cd.append(rem)
        state.packet_cooldowns = next_cd

    # Flag steals & captures
    for a_idx in range(4):
        if a_idx in to_respawn:
            continue
        team = _agent_team(a_idx)
        opp = 1 - team
        pos = (state.agents[a_idx][0], state.agents[a_idx][1])
        opp_base = BASE_B if team == 0 else BASE_A
        my_base = BASE_A if team == 0 else BASE_B

        if state.flag_carrier[opp] == -1 and pos == opp_base:
            state.flag_carrier[opp] = a_idx
            events.append(EVENT_FLAG_STEAL_A if team == 0 else EVENT_FLAG_STEAL_B)
        elif state.flag_carrier[opp] == a_idx and pos == my_base:
            state.flag_carrier[opp] = -1
            state.captures[team] += 1
            state.scores[team] += FLAG_SCORE
            events.append(EVENT_FLAG_CAPTURE_A if team == 0 else EVENT_FLAG_CAPTURE_B)

    state.turn += 1
    return events


def _decide_score_winner(state: GameState) -> int:
    if state.scores[0] != state.scores[1]:
        return WINNER_TEAM_A if state.scores[0] > state.scores[1] else WINNER_TEAM_B
    if state.captures[0] != state.captures[1]:
        return WINNER_TEAM_A if state.captures[0] > state.captures[1] else WINNER_TEAM_B
    if state.tags[0] != state.tags[1]:
        return WINNER_TEAM_A if state.tags[0] > state.tags[1] else WINNER_TEAM_B
    if state.packets_collected[0] != state.packets_collected[1]:
        return WINNER_TEAM_A if state.packets_collected[0] > state.packets_collected[1] else WINNER_TEAM_B
    return WINNER_DRAW


def _assert_numeric_leaf(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or not isinstance(value, (int, list, dict)):
        raise ValueError(f"Non-integer leaf value at {path}: type={type(value).__name__}")
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_numeric_leaf(item, f"{path}[{idx}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Replay dict key must be str at {path}")
            _assert_numeric_leaf(item, f"{path}.{key}")


def serialize_replay(replay: dict[str, Any]) -> bytes:
    """Serialize replay JSON compactly with sorted keys for byte-level determinism."""
    return json.dumps(replay, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")


def assert_replay_numeric_and_bounded(replay: dict[str, Any]) -> tuple[int, int]:
    """Enforce zero bot strings (strictly numeric leaves) and size caps.

    Returns ``(raw_bytes, gzip_bytes)``.
    """
    _assert_numeric_leaf(replay)
    raw = serialize_replay(replay)
    if len(raw) > MAX_REPLAY_BYTES:
        raise ValueError(f"Replay exceeds raw cap: {len(raw)} > {MAX_REPLAY_BYTES} bytes")
    gz = gzip.compress(raw, compresslevel=6, mtime=0)
    if len(gz) > MAX_REPLAY_GZIP_BYTES:
        raise ValueError(f"Replay exceeds gzip cap: {len(gz)} > {MAX_REPLAY_GZIP_BYTES} bytes")
    return len(raw), len(gz)


def _build_replay(
    state: GameState,
    bot_a_id: int,
    bot_b_id: int,
    winner: int,
    reason_code: int,
    cpu_us: tuple[int, int],
    frames: list[list[Any]],
) -> dict[str, Any]:
    wall_coords = [[wx, wy] for (wx, wy) in sorted(state.walls)]
    return {
        "v": PROTOCOL_VERSION,
        "seed": int(state.seed),
        "grid": [state.width, state.height],
        "max_turns": state.max_turns,
        "duration_ms": REPLAY_DURATION_MS,
        "win_score": WIN_SCORE,
        "bots": [int(bot_a_id), int(bot_b_id)],
        "winner": int(winner),
        "reason": int(reason_code),
        "scores": [int(state.scores[0]), int(state.scores[1])],
        "turns": int(state.turn),
        "stats": [
            [
                int(state.captures[0]),
                int(state.tags[0]),
                int(state.packets_collected[0]),
                int(cpu_us[0]),
            ],
            [
                int(state.captures[1]),
                int(state.tags[1]),
                int(state.packets_collected[1]),
                int(cpu_us[1]),
            ],
        ],
        "bases": [[BASE_A[0], BASE_A[1]], [BASE_B[0], BASE_B[1]]],
        "walls": wall_coords,
        "frames": frames,
    }


def run_match(
    transport_a: BotTransport,
    transport_b: BotTransport,
    *,
    seed: int,
    bot_a_id: int,
    bot_b_id: int,
    max_turns: int = MAX_TURNS,
    win_score: int = WIN_SCORE,
) -> MatchResult:
    """Execute a complete deterministic match using two isolated bot transports."""
    state = create_initial_state(seed)
    state.max_turns = int(max_turns)
    frames: list[list[Any]] = [_encode_frame(state, [])]
    winner = WINNER_DRAW
    reason_code = REASON_TURN_LIMIT

    try:
        try:
            transport_a.send_init(format_init_line(state, 0))
        except BotFaultError as exc:
            winner, reason_code = WINNER_TEAM_B, exc.reason_code
        else:
            try:
                transport_b.send_init(format_init_line(state, 1))
            except BotFaultError as exc:
                winner, reason_code = WINNER_TEAM_A, exc.reason_code
            else:
                while state.turn < state.max_turns:
                    obs_a = format_turn_line(state, 0)
                    obs_b = format_turn_line(state, 1)

                    try:
                        raw_a = transport_a.step(obs_a)
                        act_a = parse_bot_actions(raw_a)
                    except BotFaultError as exc:
                        winner, reason_code = WINNER_TEAM_B, exc.reason_code
                        break

                    try:
                        raw_b = transport_b.step(obs_b)
                        act_b = parse_bot_actions(raw_b)
                    except BotFaultError as exc:
                        winner, reason_code = WINNER_TEAM_A, exc.reason_code
                        break

                    events = step_state(state, act_a, act_b)
                    frames.append(_encode_frame(state, events))

                    if state.scores[0] >= win_score or state.scores[1] >= win_score:
                        winner = _decide_score_winner(state)
                        reason_code = REASON_SCORE_LIMIT
                        break
                else:
                    winner = _decide_score_winner(state)
                    reason_code = REASON_TURN_LIMIT
    finally:
        cpu_a = max(0, int(transport_a.cpu_time_us))
        cpu_b = max(0, int(transport_b.cpu_time_us))
        transport_a.close()
        transport_b.close()

    cpu_us = (cpu_a, cpu_b)
    replay = _build_replay(state, bot_a_id, bot_b_id, winner, reason_code, cpu_us, frames)
    raw_bytes, gz_bytes = assert_replay_numeric_and_bounded(replay)
    return MatchResult(
        seed=int(seed),
        bot_a_id=int(bot_a_id),
        bot_b_id=int(bot_b_id),
        winner=winner,
        reason_code=reason_code,
        scores=(int(state.scores[0]), int(state.scores[1])),
        turns=int(state.turn),
        cpu_us=cpu_us,
        replay=replay,
        replay_bytes=raw_bytes,
        replay_gzip_bytes=gz_bytes,
    )
