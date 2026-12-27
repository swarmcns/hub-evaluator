# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for the swarm-wars-ctf Code-a-Bot Tournament runner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runners.bot_tournament import (  # noqa: E402
    AnchorBotSpec,
    BotSpec,
    ClockConfig,
    DockerConfig,
    LadderBotSpec,
    LocalSubprocessBotTransport,
    MAX_REPLAY_BYTES,
    MAX_REPLAY_GZIP_BYTES,
    MAX_SLOT_BYTES,
    MAX_SLOT_FILES,
    REASON_CRASH,
    REASON_INVALID_IO,
    REASON_TIMEOUT_CPU,
    REASON_TIMEOUT_WALL,
    SlotEntry,
    WINNER_TEAM_A,
    WINNER_TEAM_B,
    assert_replay_numeric_and_bounded,
    build_docker_create_argv,
    compute_elo_update,
    generate_map,
    parse_bot_actions,
    run_isolated_match,
    run_match,
    run_swiss_placement,
    select_stratified_ladder,
    serialize_replay,
    validate_git_diff_entries,
    validate_slot_changes,
    validate_slot_directory,
)
from runners.bot_tournament.engine import BotFaultError  # noqa: E402
from runners.bot_tournament.sandbox import (  # noqa: E402
    DockerBotTransport,
    InMemoryBotTransport,
    parse_cgroup_cpu_stat_usec,
)
from runners.bot_tournament.engine import REASON_SANDBOX_ERROR  # noqa: E402

CHALLENGE_ROOT = REPO_ROOT / "challenges" / "swarm-wars-ctf"
PAR_GREEDY = CHALLENGE_ROOT / "par_bots" / "greedy"
PAR_DEFENSIVE = CHALLENGE_ROOT / "par_bots" / "defensive"
PAR_MINIMAX = CHALLENGE_ROOT / "par_bots" / "minimax"
BOT_U10001 = CHALLENGE_ROOT / "bots" / "u10001"
FIXTURE_REPLAY = CHALLENGE_ROOT / "fixtures" / "sample_replay.json"


def _write_temp_bot(tmp_path: Path, name: str, code: str) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    bot_file = d / "bot.py"
    bot_file.write_text(textwrap.dedent(code), encoding="utf-8")
    os.chmod(bot_file, 0o644)
    return d


def _deterministic_runner_stub(bot_a: BotSpec, bot_b: BotSpec, *, seed: int, **kwargs):
    if bot_a.bot_id > bot_b.bot_id:
        ta = InMemoryBotTransport(lambda _obs: "[0,0]")
        tb = InMemoryBotTransport(lambda _obs: "BAD_IO")
    else:
        ta = InMemoryBotTransport(lambda _obs: "BAD_IO")
        tb = InMemoryBotTransport(lambda _obs: "[0,0]")
    return run_match(ta, tb, seed=seed, bot_a_id=bot_a.bot_id, bot_b_id=bot_b.bot_id, max_turns=20)


# ---------------------------------------------------------------------------
# 1. Seed determinism & replay invariants
# ---------------------------------------------------------------------------


def test_map_generation_deterministic_and_symmetric() -> None:
    walls_a, slots_a = generate_map(2026)
    walls_b, slots_b = generate_map(2026)
    walls_c, _ = generate_map(2027)
    assert walls_a == walls_b
    assert slots_a == slots_b
    assert walls_a != walls_c
    # Horizontal mirror symmetry check (GRID_WIDTH = 13)
    for wx, wy in walls_a:
        assert (12 - wx, wy) in walls_a


def test_match_seed_determinism_byte_for_byte() -> None:
    res1 = run_isolated_match(BotSpec(10001, BOT_U10001), BotSpec(-3, PAR_MINIMAX), seed=404)
    res2 = run_isolated_match(BotSpec(10001, BOT_U10001), BotSpec(-3, PAR_MINIMAX), seed=404)

    # Zero out non-deterministic host CPU timing before comparing replay hashes
    r1 = dict(res1.replay)
    r2 = dict(res2.replay)
    r1["stats"] = [r1["stats"][0][:3] + [0], r1["stats"][1][:3] + [0]]
    r2["stats"] = [r2["stats"][0][:3] + [0], r2["stats"][1][:3] + [0]]

    b1 = serialize_replay(r1)
    b2 = serialize_replay(r2)
    assert b1 == b2
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
    assert res1.winner == res2.winner
    assert res1.scores == res2.scores
    assert res1.turns == res2.turns
    assert res1.replay_bytes <= MAX_REPLAY_BYTES
    assert res1.replay_gzip_bytes <= MAX_REPLAY_GZIP_BYTES


def test_replay_rejects_strings_booleans_floats_and_oversize() -> None:
    res = run_match(
        InMemoryBotTransport(lambda _o: "[4,4]"),
        InMemoryBotTransport(lambda _o: "[3,3]"),
        seed=7,
        bot_a_id=1,
        bot_b_id=2,
        max_turns=5,
    )
    raw_len, gz_len = assert_replay_numeric_and_bounded(res.replay)
    assert 0 < raw_len <= MAX_REPLAY_BYTES
    assert 0 < gz_len <= MAX_REPLAY_GZIP_BYTES

    bad_str = dict(res.replay)
    bad_str["leak"] = "pwned"
    with pytest.raises(ValueError, match="Non-integer"):
        assert_replay_numeric_and_bounded(bad_str)

    bad_bool = dict(res.replay)
    bad_bool["flag"] = True
    with pytest.raises(ValueError, match="Non-integer"):
        assert_replay_numeric_and_bounded(bad_bool)

    bad_float = dict(res.replay)
    bad_float["elo"] = 1234.5
    with pytest.raises(ValueError, match="Non-integer"):
        assert_replay_numeric_and_bounded(bad_float)

    huge = dict(res.replay)
    huge["frames"] = [[0] * 100 for _ in range(3000)]
    with pytest.raises(ValueError, match="raw cap"):
        assert_replay_numeric_and_bounded(huge)


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "hello world",
        '["1", 0]',
        "[1.0, 2]",
        "[true, 0]",
        "[0]",
        "[0, 1, 2]",
        "[0, 5]",
        "[-1, 0]",
        "[0, 0]\nextra",
        " " * 300,
    ],
)
def test_parse_bot_actions_strict_numeric_only(bad_output: str) -> None:
    with pytest.raises(BotFaultError) as exc_info:
        parse_bot_actions(bad_output)
    assert exc_info.value.reason_code == REASON_INVALID_IO


def test_malicious_bot_stdout_and_stderr_never_leak_into_replay(tmp_path: Path) -> None:
    secret_marker = "TOP_SECRET_CANARY_98765"
    evil = _write_temp_bot(
        tmp_path,
        "evil",
        f"""
        import sys
        sys.stdin.readline()
        sys.stdin.readline()
        sys.stderr.write("{secret_marker}\\n")
        sys.stderr.flush()
        sys.stdout.write("{secret_marker}\\n")
        sys.stdout.flush()
        """,
    )
    res = run_isolated_match(BotSpec(99, evil), BotSpec(-1, PAR_GREEDY), seed=12, max_turns=10)
    assert res.winner == WINNER_TEAM_B
    assert res.reason_code == REASON_INVALID_IO
    serialized = serialize_replay(res.replay).decode("utf-8")
    assert secret_marker not in serialized
    assert_replay_numeric_and_bounded(res.replay)


# ---------------------------------------------------------------------------
# 2. 3-way container isolation & chess clock
# ---------------------------------------------------------------------------


def test_docker_argv_enforces_hardened_3way_isolation(tmp_path: Path) -> None:
    py_dir = _write_temp_bot(tmp_path, "pybot", "print('[0,0]')\n")
    js_dir = tmp_path / "jsbot"
    js_dir.mkdir()
    (js_dir / "bot.js").write_text("console.log('[0,0]')\n", encoding="utf-8")
    rs_dir = tmp_path / "rsbot"
    rs_dir.mkdir()
    (rs_dir / "bot").write_text("", encoding="utf-8")

    argv_py = build_docker_create_argv(
        container_name="cns-bot-1-abc",
        bot_dir=py_dir,
        config=DockerConfig(),
    )
    for flag in (
        "--interactive",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=128m",
        "--memory-swap=128m",
        "--cpus=1",
    ):
        assert flag in argv_py
    assert argv_py[argv_py.index("--user") + 1] == "65534:65534"
    assert f"{py_dir.resolve()}:/bot:ro" in argv_py
    assert argv_py[-4:] == ["python3", "-I", "-u", "/bot/bot.py"]

    argv_js = build_docker_create_argv(container_name="cns-bot-2-def", bot_dir=js_dir)
    assert argv_js[-2:] == ["node", "/bot/bot.js"]

    argv_rs = build_docker_create_argv(container_name="cns-bot-3-ghi", bot_dir=rs_dir)
    assert argv_rs[-1] == "/bot/bot"

    assert parse_cgroup_cpu_stat_usec("usage_usec 48219\nuser_usec 30000\n") == 48219


def test_local_subprocess_isolation_scrubs_host_env_and_uses_separate_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CNS_HUB_SECRET_CANARY", "should_not_leak")
    env_probe = _write_temp_bot(
        tmp_path,
        "envprobe",
        """
        import json, os, sys
        sys.stdin.readline()
        leaked = "CNS_HUB_SECRET_CANARY" in os.environ
        for line in sys.stdin:
            if not line.strip():
                continue
            out = [9, 9] if leaked else [0, 0]
            sys.stdout.write(json.dumps(out) + "\\n")
            sys.stdout.flush()
        """,
    )
    ta = LocalSubprocessBotTransport(BotSpec(1, env_probe))
    tb = LocalSubprocessBotTransport(BotSpec(2, PAR_GREEDY))
    try:
        assert ta.pid is not None and tb.pid is not None
        assert ta.pid != tb.pid
        assert ta.pid != os.getpid()
        res = run_match(ta, tb, seed=5, bot_a_id=1, bot_b_id=2, max_turns=5)
        assert res.reason_code != REASON_INVALID_IO
    finally:
        ta.close()
        tb.close()


def test_wall_clock_deadlock_watchdog_forfeit(tmp_path: Path) -> None:
    sleeper = _write_temp_bot(
        tmp_path,
        "sleeper",
        """
        import sys, time
        sys.stdin.readline()
        sys.stdin.readline()
        time.sleep(2.0)
        """,
    )
    clock = ClockConfig(cpu_per_turn_ms=100, cpu_per_match_ms=5000, wall_timeout_ms=150, startup_timeout_ms=250)
    res = run_isolated_match(BotSpec(1, sleeper), BotSpec(-1, PAR_GREEDY), seed=3, clock=clock, max_turns=5)
    assert res.winner == WINNER_TEAM_B
    assert res.reason_code == REASON_TIMEOUT_WALL


def test_cpu_chess_clock_timeout_forfeit(tmp_path: Path) -> None:
    burner = _write_temp_bot(
        tmp_path,
        "burner",
        """
        import json, sys, time
        sys.stdin.readline()
        turn = 0
        for line in sys.stdin:
            if not line.strip():
                continue
            if turn >= 1:
                t0 = time.process_time()
                while time.process_time() - t0 < 0.25:
                    pass
            turn += 1
            sys.stdout.write("[0,0]\\n")
            sys.stdout.flush()
        """,
    )
    clock = ClockConfig(cpu_per_turn_ms=60, cpu_per_match_ms=5000, wall_timeout_ms=800, startup_timeout_ms=1500)
    res = run_isolated_match(BotSpec(1, burner), BotSpec(-1, PAR_GREEDY), seed=4, clock=clock, max_turns=5)
    assert res.winner == WINNER_TEAM_B
    assert res.reason_code == REASON_TIMEOUT_CPU


def test_crash_bot_forfeits_cleanly(tmp_path: Path) -> None:
    crasher = _write_temp_bot(
        tmp_path,
        "crasher",
        """
        import sys
        sys.exit(2)
        """,
    )
    res = run_isolated_match(BotSpec(1, crasher), BotSpec(-1, PAR_GREEDY), seed=9, max_turns=5)
    assert res.winner == WINNER_TEAM_B
    assert res.reason_code == REASON_CRASH


class _FakeDockerProc:
    def __init__(self, *, preloaded_stdout: bytes = b"") -> None:
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self._in_r = in_r
        self._out_w = out_w
        self.stdin = os.fdopen(in_w, "wb", buffering=0)
        self.stdout = os.fdopen(out_r, "rb", buffering=0)
        self.killed = False
        self.returncode: int | None = None
        if preloaded_stdout:
            os.write(self._out_w, preloaded_stdout)

    def push_stdout(self, data: bytes) -> None:
        os.write(self._out_w, data)

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode if self.returncode is not None else 0

    def close_pipes(self) -> None:
        for fd in (self._in_r, self._out_w):
            try:
                os.close(fd)
            except OSError:
                pass


def test_docker_start_fails_closed_when_pause_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import runners.bot_tournament.sandbox as sandbox_mod

    bot_dir = _write_temp_bot(tmp_path, "dbot", "print('[0,0]')\n")
    calls: list[list[str]] = []
    fake_proc = _FakeDockerProc()

    def fake_run(argv, **kwargs):
        cmd = list(argv)
        calls.append(cmd)
        if len(cmd) >= 2 and cmd[1] == "pause":
            return subprocess.CompletedProcess(cmd, returncode=1, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(sandbox_mod.time, "sleep", lambda _s: None)

    try:
        with pytest.raises(BotFaultError) as exc_info:
            DockerBotTransport(BotSpec(1, bot_dir))
        assert exc_info.value.reason_code == REASON_SANDBOX_ERROR
        assert any(c[1] == "pause" for c in calls if len(c) >= 2)
        assert any(c[1:3] == ["rm", "-f"] for c in calls)
        assert fake_proc.killed is True
    finally:
        fake_proc.close_pipes()

    # Transient pause failure during container boot recovers cleanly once running
    calls.clear()
    pause_attempts = 0
    retry_proc = _FakeDockerProc()

    def fake_run_retry(argv, **kwargs):
        nonlocal pause_attempts
        cmd = list(argv)
        calls.append(cmd)
        if len(cmd) >= 2 and cmd[1] == "pause":
            pause_attempts += 1
            rc = 1 if pause_attempts < 3 else 0
            return subprocess.CompletedProcess(cmd, returncode=rc, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run_retry)
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *a, **kw: retry_proc)
    transport = DockerBotTransport(BotSpec(2, bot_dir))
    try:
        assert transport._paused is True
        assert pause_attempts == 3
    finally:
        transport.close()
        retry_proc.close_pipes()


def test_docker_step_enforces_cgroup_turn_and_match_cpu_and_wall_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import runners.bot_tournament.sandbox as sandbox_mod

    bot_dir = _write_temp_bot(tmp_path, "dbot_cpu", "print('[0,0]')\n")

    def _make_transport(
        clock: ClockConfig,
        stat_reader,
        *,
        preloaded: bytes = b"",
    ) -> tuple[DockerBotTransport, _FakeDockerProc, list[str]]:
        events: list[str] = []
        proc = _FakeDockerProc(preloaded_stdout=preloaded)

        def fake_run(argv, **kwargs):
            cmd = list(argv)
            if len(cmd) >= 2:
                events.append(cmd[1])
            return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

        monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
        monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *a, **kw: proc)
        tr = DockerBotTransport(
            BotSpec(1, bot_dir),
            clock=clock,
            cgroup_stat_reader=lambda name: (events.append("stat"), stat_reader(name))[1],
        )
        events.clear()
        return tr, proc, events

    # 1. Per-turn CPU limit enforced from cgroup cpu.stat (even when wall time < 10ms)
    readings_turn = iter(["usage_usec 10000\nuser_usec 8000\n", "usage_usec 70000\nuser_usec 65000\n"])
    tr, proc, events = _make_transport(
        ClockConfig(cpu_per_turn_ms=50, cpu_per_match_ms=5000, wall_timeout_ms=500, startup_timeout_ms=1500),
        lambda _name: next(readings_turn),
    )
    try:
        proc.push_stdout(b"[0,0]\n")
        assert tr.step("[]") == "[0,0]"
        assert tr.cpu_time_us == 10000
        # cgroup stat must be sampled before docker pause (while container is unpaused)
        assert events == ["unpause", "stat", "pause"]
        proc.push_stdout(b"[0,0]\n")
        with pytest.raises(BotFaultError) as exc_info:
            tr.step("[]")
        assert exc_info.value.reason_code == REASON_TIMEOUT_CPU
        assert str(exc_info.value) == "cpu_turn_exceeded"
        assert tr.cpu_time_us == 70000
    finally:
        tr.close()
        proc.close_pipes()

    # 2. Cumulative match CPU limit enforced across turns under per-turn limit
    readings_match = iter(
        [
            "usage_usec 25000\n",
            "usage_usec 50000\n",
            "usage_usec 75000\n",
        ]
    )
    tr, proc, _ = _make_transport(
        ClockConfig(cpu_per_turn_ms=50, cpu_per_match_ms=60, wall_timeout_ms=500, startup_timeout_ms=1500),
        lambda _name: next(readings_match),
    )
    try:
        proc.push_stdout(b"[0,0]\n")
        assert tr.step("[]") == "[0,0]"
        proc.push_stdout(b"[0,0]\n")
        assert tr.step("[]") == "[0,0]"
        proc.push_stdout(b"[0,0]\n")
        with pytest.raises(BotFaultError) as exc_info:
            tr.step("[]")
        assert exc_info.value.reason_code == REASON_TIMEOUT_CPU
        assert str(exc_info.value) == "cpu_match_exceeded"
        assert tr.cpu_time_us == 75000
    finally:
        tr.close()
        proc.close_pipes()

    # 3. Wall-clock deadlock watchdog triggers on turn 1 when container produces no output
    tr, proc, _ = _make_transport(
        ClockConfig(cpu_per_turn_ms=100, cpu_per_match_ms=5000, wall_timeout_ms=100, startup_timeout_ms=300),
        lambda _name: "usage_usec 1000\n",
    )
    try:
        proc.push_stdout(b"[0,0]\n")
        assert tr.step("[]") == "[0,0]"
        with pytest.raises(BotFaultError) as exc_info:
            tr.step("[]")
        assert exc_info.value.reason_code == REASON_TIMEOUT_WALL
    finally:
        tr.close()
        proc.close_pipes()

    # 4. Falls back to active wall duration when cgroup stat is unavailable
    tr, proc, _ = _make_transport(
        ClockConfig(cpu_per_turn_ms=500, cpu_per_match_ms=5000, wall_timeout_ms=500, startup_timeout_ms=1500),
        lambda _name: None,
    )
    try:
        proc.push_stdout(b"[0,0]\n")
        assert tr.step("[]") == "[0,0]"
        assert tr.cpu_time_us >= 0
    finally:
        tr.close()
        proc.close_pipes()


def test_local_subprocess_cumulative_cpu_enforced_for_fast_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runners.bot_tournament.sandbox as sandbox_mod

    fast_bot = _write_temp_bot(
        tmp_path,
        "fastbot",
        """
        import sys
        sys.stdin.readline()
        for line in sys.stdin:
            if not line.strip():
                continue
            sys.stdout.write("[0,0]\\n")
            sys.stdout.flush()
        """,
    )
    cpu_counter = {"us": 0}

    def fake_read_cpu(_pid: int) -> int:
        cpu_counter["us"] += 15_000
        return cpu_counter["us"]

    monkeypatch.setattr(sandbox_mod, "_read_process_cpu_us", fake_read_cpu)
    clock = ClockConfig(cpu_per_turn_ms=100, cpu_per_match_ms=50, wall_timeout_ms=500, startup_timeout_ms=1500)
    tr = LocalSubprocessBotTransport(BotSpec(1, fast_bot), clock=clock)
    try:
        tr.send_init("[1,0,13,9,10,1,4,11,4,0]")
        assert tr.step("[]") == "[0,0]"
        assert tr.step("[]") == "[0,0]"
        assert tr.step("[]") == "[0,0]"
        with pytest.raises(BotFaultError) as exc_info:
            tr.step("[]")
        assert exc_info.value.reason_code == REASON_TIMEOUT_CPU
        assert str(exc_info.value) == "cpu_match_exceeded"
        assert tr.cpu_time_us == 60_000
    finally:
        tr.close()


# ---------------------------------------------------------------------------
# 3. slot_validator invariants
# ---------------------------------------------------------------------------


def test_slot_validator_accepts_valid_slot_and_rejects_violations() -> None:
    ok_res = validate_slot_changes(
        [SlotEntry("bots/u12345/bot.py", "100644", 1024), SlotEntry("bots/u12345/helper.py", "100644", 512)],
        12345,
    )
    assert ok_res.ok
    assert ok_res.slot_prefix == "bots/u12345/"
    assert ok_res.file_count == 2
    assert ok_res.total_bytes == 1536

    # Cross-user slot
    r = validate_slot_changes([SlotEntry("bots/u99999/bot.py", "100644", 10)], 12345)
    assert not r.ok and any("Cross-user" in e for e in r.errors)

    # Protected par_bots/ & control-plane dirs
    for protected_path in (
        "par_bots/greedy/bot.py",
        ".github/workflows/ci.yml",
        "cns/hub.yaml",
        "evaluator/run.py",
        "holdout/secret.json",
        "runners/bot_tournament/engine.py",
        "fixtures/sample_replay.json",
        "viewer/index.html",
    ):
        pr = validate_slot_changes([SlotEntry(protected_path, "100644", 10)], 12345)
        assert not pr.ok, f"Expected rejection for {protected_path}"

    # Dotfile, traversal, uppercase, symlink, submodule, executable
    assert not validate_slot_changes([SlotEntry("bots/u12345/.env", "100644", 10)], 12345).ok
    assert not validate_slot_changes([SlotEntry("bots/u12345/../u99999/bot.py", "100644", 10)], 12345).ok
    assert not validate_slot_changes([SlotEntry("bots/u12345/Bot.py", "100644", 10)], 12345).ok
    assert not validate_slot_changes([SlotEntry("bots/u12345/link", "120000", 10)], 12345).ok
    assert not validate_slot_changes([SlotEntry("bots/u12345/sub", "160000", 10)], 12345).ok
    assert not validate_slot_changes([SlotEntry("bots/u12345/run.sh", "100755", 10)], 12345).ok

    # Too many files (>15)
    many = [SlotEntry(f"bots/u12345/f{i}.py", "100644", 10) for i in range(MAX_SLOT_FILES + 1)]
    assert not validate_slot_changes(many, 12345).ok

    # Too many bytes (>256 KiB)
    big = [SlotEntry("bots/u12345/bot.py", "100644", MAX_SLOT_BYTES + 1)]
    assert not validate_slot_changes(big, 12345).ok

    # git diff helper
    diff_res = validate_git_diff_entries([("bots/u12345/bot.py", "100644", 128)], 12345)
    assert diff_res.ok


def test_slot_directory_on_disk_and_reference_bot(tmp_path: Path) -> None:
    assert validate_slot_directory(CHALLENGE_ROOT, 10001).ok

    bad_root = tmp_path / "repo"
    slot = bad_root / "bots" / "u42"
    slot.mkdir(parents=True)
    (slot / "bot.py").write_text("pass\n", encoding="utf-8")
    os.chmod(slot / "bot.py", 0o644)
    os.symlink("/etc/hosts", slot / "evil")
    res = validate_slot_directory(bad_root, 42)
    assert not res.ok
    assert any("120000" in e or "Symlink" in e for e in res.errors)


# ---------------------------------------------------------------------------
# 4. Bracket, stratified ladder & Elo decay
# ---------------------------------------------------------------------------


def test_stratified_ladder_and_swiss_placement() -> None:
    pool = [LadderBotSpec(i, f"sub_{i}", BOT_U10001, 800 + i * 35) for i in range(1, 26)]
    selected = select_stratified_ladder(pool, max_opponents=12, exclude_bot_id=13)
    assert len(selected) == 12
    assert all(b.bot_id != 13 for b in selected)
    # Spans lowest to highest rating quantiles
    assert selected[0].elo == 835
    assert selected[-1].elo == 1675

    # Elo decay check
    win_fresh, _ = compute_elo_update(1000, 1000, WINNER_TEAM_A, pair_matches_30d=0)
    win_repeat, _ = compute_elo_update(1000, 1000, WINNER_TEAM_A, pair_matches_30d=3)
    assert win_fresh > win_repeat > 1000

    anchors = [
        AnchorBotSpec(-1, "par_greedy", "Greedy", PAR_GREEDY, 900),
        AnchorBotSpec(-2, "par_defensive", "Defensive", PAR_DEFENSIVE, 1100),
        AnchorBotSpec(-3, "par_minimax", "Minimax", PAR_MINIMAX, 1300),
    ]
    challenger = LadderBotSpec(10001, "sub_10001", BOT_U10001, 1000)
    bracket = run_swiss_placement(
        challenger,
        anchors,
        pool,
        swiss_rounds=3,
        match_runner=_deterministic_runner_stub,
    )
    payload = bracket.to_json_dict()
    assert payload["swarm_id"] == "swarm-wars-ctf"
    assert len(payload["tournament_matches"]) == 5  # 3 anchors + 2 Swiss rounds
    assert payload["standings"]["sub_10001"] > 1000
    for row in payload["tournament_matches"]:
        assert row["winner"] in ("a", "b", "draw")
        assert row["replay_r2_key"].startswith("replays/swarm-wars-ctf/")
        assert row["replay_bytes"] <= MAX_REPLAY_BYTES


# ---------------------------------------------------------------------------
# 5. cns/hub.yaml, sample fixture, and static viewer hygiene
# ---------------------------------------------------------------------------


def test_challenge_hub_manifest_passes_cns_hub_validator() -> None:
    swarmcns_framework = Path(os.environ.get("SWARMCNS_DIR") or (REPO_ROOT.parent / "swarmcns")) / "framework"
    if not swarmcns_framework.is_dir():
        pytest.skip("swarmcns framework checkout not present")
    if str(swarmcns_framework) not in sys.path:
        sys.path.insert(0, str(swarmcns_framework))
    import cns_hub  # type: ignore[import-not-found]

    manifest_path = CHALLENGE_ROOT / "cns" / "hub.yaml"
    text = manifest_path.read_text(encoding="utf-8")
    parsed, parse_errs, bidi_errs = cns_hub.parse_hub_manifest_text(text)
    assert parsed is not None
    assert parse_errs == []
    assert bidi_errs == []
    res = cns_hub.validate_hub_manifest(parsed, raw_errors=parse_errs, raw_bidi_errors=bidi_errs)
    assert res["ok"] is True, res["errors"]
    assert res["manifest"]["evaluator"]["kind"] == "bot_tournament"
    assert res["manifest"]["join_policy"]["auto_merge_mode"] == "author_slot_dir"
    assert res["manifest"]["join_policy"]["author_slot_prefix"] == "bots/u"


def test_sample_replay_fixture_and_viewer_hygiene() -> None:
    assert FIXTURE_REPLAY.is_file()
    raw = FIXTURE_REPLAY.read_bytes()
    assert len(raw) <= MAX_REPLAY_BYTES
    doc = json.loads(raw.decode("utf-8"))
    raw_len, gz_len = assert_replay_numeric_and_bounded(doc)
    assert raw_len == len(raw)
    assert gz_len <= MAX_REPLAY_GZIP_BYTES
    assert doc["duration_ms"] == 20000
    assert len(doc["frames"]) >= 2

    html = (CHALLENGE_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    js = (CHALLENGE_ROOT / "viewer" / "replay.js").read_text(encoding="utf-8")
    css = (CHALLENGE_ROOT / "viewer" / "styles.css").read_text(encoding="utf-8")

    # Zero inline <script> bodies
    inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S | re.I)
    assert inline_scripts == []
    # Zero innerHTML / dangerous sinks
    for sink in ("innerHTML", "outerHTML", "document.write", "eval(", "new Function"):
        assert sink not in js
    # Navy & Coral theme + ?beat= deep link
    assert "#0F1B2D" in css
    assert "#E2553F" in css
    assert "beat" in js


def test_run_tournament_eval_fast_gate_single_anchor_smoke(tmp_path: Path) -> None:
    import subprocess
    from runners.bot_tournament.engine import assert_replay_numeric_and_bounded
    from runners.bot_tournament.run_tournament import FAST_GATE_MAX_TURNS, run_tournament_eval

    seed_pack = REPO_ROOT / "epoch_seeds" / "E01.json"
    eval_payload, replay, replay_bytes, replay_sha = run_tournament_eval(
        repo_dir=CHALLENGE_ROOT,
        seed_pack_path=seed_pack,
        swarm_id="swarmcns/swarm-wars-ctf",
        mode="subprocess",
        fast_gate=True,
    )
    assert eval_payload["eval_mode"] == "fast_gate"
    assert eval_payload["ranked_eligible"] is False
    assert eval_payload["passed"] is True
    assert eval_payload["replay_sha256"] == replay_sha
    summary = eval_payload["tournament_summary"]
    assert summary["eval_mode"] == "fast_gate"
    assert summary["ranked_eligible"] is False
    assert summary["matches_played"] == 1
    assert summary["wins"] + summary["draws"] + summary["losses"] == 1
    # Replay remains strictly numeric and bounded
    raw_len, gz_len = assert_replay_numeric_and_bounded(replay)
    assert raw_len == len(replay_bytes)
    assert gz_len > 0
    assert replay["frames"][-1][0] <= FAST_GATE_MAX_TURNS

    # CLI --fast-gate flag round-trip
    out_file = tmp_path / "fast-eval.json"
    replay_file = tmp_path / "fast-replay.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "runners" / "bot_tournament" / "run_tournament.py"),
            "--repo-dir",
            str(CHALLENGE_ROOT),
            "--seed-pack",
            str(seed_pack),
            "--swarm-id",
            "swarmcns/swarm-wars-ctf",
            "--fast-gate",
            "--replay-out",
            str(replay_file),
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI --fast-gate failed: {proc.stdout}\n{proc.stderr}"
    assert "eval_mode=fast_gate" in proc.stdout
    assert "ranked_eligible=false" in proc.stdout
    cli_doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_doc["eval_mode"] == "fast_gate"
    assert cli_doc["ranked_eligible"] is False
    assert cli_doc["tournament_summary"]["matches_played"] == 1
    assert replay_file.is_file()
