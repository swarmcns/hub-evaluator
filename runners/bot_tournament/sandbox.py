# SPDX-License-Identifier: Apache-2.0
"""3-way container-isolated match runner for Code-a-Bot tournaments.

Architecture:
  - Referee runs strictly outside bot sandboxes.
  - Bot A and Bot B run in separate ephemeral environments (never sharing
    memory, pipes, working directories, or temporary storage).
  - Supports two execution modes:
      1. ``docker`` (production CI): separate ``--network=none --read-only
         --cap-drop=ALL --pids-limit=32 --memory=128m --cpus=1 --user 65534:65534``
         containers paused between turns via ``docker pause`` / ``docker unpause``.
      2. ``subprocess`` (offline unit/CI without Docker): separate restricted
         child processes with scrubbed minimal env, POSIX ``setrlimit``,
         ``SIGSTOP`` / ``SIGCONT`` idle-bot pause, CPU-time chess clock, and
         ``500ms`` wall-clock deadlock watchdog.
"""

from __future__ import annotations

import os
import resource
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .engine import (
    MAX_ACTION_LINE_BYTES,
    MAX_TURNS,
    WIN_SCORE,
    BotFaultError,
    BotTransport,
    MatchResult,
    REASON_CRASH,
    REASON_INVALID_IO,
    REASON_SANDBOX_ERROR,
    REASON_TIMEOUT_CPU,
    REASON_TIMEOUT_WALL,
    run_match,
)

DEFAULT_DOCKER_IMAGE_PYTHON = "python:3.12-slim"
DEFAULT_DOCKER_IMAGE_NODE = "node:22-slim"
DEFAULT_DOCKER_IMAGE_RUST = "debian:bookworm-slim"

DOCKER_HARDENING_FLAGS: tuple[str, ...] = (
    "--interactive",
    "--network=none",
    "--read-only",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--pids-limit=32",
    "--memory=128m",
    "--memory-swap=128m",
    "--cpus=1",
    "--user",
    "65534:65534",
    "--tmpfs",
    "/tmp:rw,noexec,nosuid,size=16m",
)


@dataclass(frozen=True)
class ClockConfig:
    """CPU chess-clock and wall-clock deadlock watchdog limits."""

    cpu_per_turn_ms: int = 100
    cpu_per_match_ms: int = 5000
    wall_timeout_ms: int = 500
    startup_timeout_ms: int = 1500


@dataclass(frozen=True)
class DockerConfig:
    """Resource and isolation settings for ephemeral bot containers."""

    docker_bin: str = "docker"
    image_override: str | None = None
    pids_limit: int = 32
    memory: str = "128m"
    cpus: str = "1"
    user: str = "65534:65534"


@dataclass(frozen=True)
class BotSpec:
    """Immutable descriptor of a single bot entry."""

    bot_id: int
    bot_dir: Path
    runtime: str = "auto"  # "auto" | "python" | "node" | "rust"


def detect_bot_command(bot_dir: Path, runtime: str = "auto") -> tuple[str, tuple[str, ...]]:
    """Resolve ``(runtime_kind, container_cmd)`` for Python, JS, or compiled Rust bots."""
    resolved = bot_dir.resolve()
    rt = runtime.lower().strip()
    if rt == "auto":
        if (resolved / "bot.py").is_file():
            rt = "python"
        elif (resolved / "bot.js").is_file():
            rt = "node"
        elif (resolved / "bot").is_file():
            rt = "rust"
        else:
            raise BotFaultError(REASON_SANDBOX_ERROR, "no_bot_entrypoint")

    if rt == "python":
        return "python", ("python3", "-I", "-u", "/bot/bot.py")
    if rt == "node":
        return "node", ("node", "/bot/bot.js")
    if rt == "rust":
        return "rust", ("/bot/bot",)
    raise BotFaultError(REASON_SANDBOX_ERROR, "unsupported_runtime")


def _default_image_for_runtime(runtime_kind: str, config: DockerConfig) -> str:
    if config.image_override:
        return config.image_override
    if runtime_kind == "python":
        return DEFAULT_DOCKER_IMAGE_PYTHON
    if runtime_kind == "node":
        return DEFAULT_DOCKER_IMAGE_NODE
    return DEFAULT_DOCKER_IMAGE_RUST


def build_docker_create_argv(
    *,
    container_name: str,
    bot_dir: Path,
    runtime: str = "auto",
    config: DockerConfig | None = None,
) -> list[str]:
    """Construct the exact hardened ``docker create`` argv list (zero shell)."""
    cfg = config or DockerConfig()
    rt_kind, inner_cmd = detect_bot_command(bot_dir, runtime)
    image = _default_image_for_runtime(rt_kind, cfg)
    resolved_dir = str(bot_dir.resolve())
    return [
        cfg.docker_bin,
        "create",
        "--name",
        container_name,
        "--interactive",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={cfg.pids_limit}",
        f"--memory={cfg.memory}",
        f"--memory-swap={cfg.memory}",
        f"--cpus={cfg.cpus}",
        "--user",
        cfg.user,
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONNOUSERSITE=1",
        "-e",
        "LANG=C.UTF-8",
        "-v",
        f"{resolved_dir}:/bot:ro",
        image,
        *inner_cmd,
    ]


def parse_cgroup_cpu_stat_usec(text: str) -> int:
    """Parse ``usage_usec <N>`` from Linux cgroup v2 ``cpu.stat`` content."""
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] == "usage_usec":
            try:
                return max(0, int(parts[1]))
            except ValueError:
                return 0
    return 0


def _read_process_cpu_us(pid: int) -> int | None:
    """Best-effort live CPU time query for a child process (microseconds)."""
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            raw = proc_stat.read_text(encoding="ascii", errors="ignore")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 2 :].split()
                if len(fields) > 13:
                    utime = int(fields[11])
                    stime = int(fields[12])
                    clk = os.sysconf("SC_CLK_TCK")
                    if clk > 0:
                        return int((utime + stime) * 1_000_000 / clk)
        except OSError:
            return None
        except ValueError:
            return None

    # macOS / BSD fallback via ps (zero shell)
    ps_bin = shutil.which("ps")
    if not ps_bin:
        return None
    try:
        out = subprocess.check_output(
            [ps_bin, "-o", "cputime=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            timeout=0.5,
        ).decode("ascii", errors="ignore").strip()
    except Exception:
        return None
    if not out:
        return None
    return _parse_ps_cputime_us(out)


def _parse_ps_cputime_us(text: str) -> int | None:
    """Parse ``ps`` CPU time (``MM:SS.cc`` or ``HH:MM:SS.cc`` or ``D-HH:MM:SS``)."""
    days = 0
    rem = text.strip()
    if "-" in rem:
        d_part, rem = rem.split("-", 1)
        try:
            days = int(d_part)
        except ValueError:
            return None
    parts = rem.split(":")
    try:
        if len(parts) == 2:
            hours = 0
            minutes = int(parts[0])
            seconds = float(parts[1])
        elif len(parts) == 3:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
        else:
            return None
    except ValueError:
        return None
    total_s = days * 86400 + hours * 3600 + minutes * 60 + seconds
    return max(0, int(total_s * 1_000_000))


def _scrubbed_env() -> dict[str, str]:
    """Minimal allowlisted environment preventing secret leakage into bots."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _apply_posix_rlimits() -> None:
    """Child-side resource limits applied strictly before exec."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ValueError, OSError):
        pass
    if sys.platform.startswith("linux"):
        mem_cap = 128 * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_cap, mem_cap))
        except (ValueError, OSError):
            pass


def _read_bounded_line(
    fd: int,
    deadline_ns: int,
    *,
    max_bytes: int = MAX_ACTION_LINE_BYTES,
) -> str:
    """Read a single newline-terminated UTF-8 line with strict byte and wall-clock caps."""
    buf = bytearray()
    while True:
        remaining_s = (deadline_ns - time.monotonic_ns()) / 1_000_000_000.0
        if remaining_s <= 0:
            raise BotFaultError(REASON_TIMEOUT_WALL, "wall_timeout")
        try:
            readable, _, _ = select.select([fd], [], [], remaining_s)
        except (OSError, ValueError) as exc:
            raise BotFaultError(REASON_CRASH, "pipe_error") from exc
        if not readable:
            raise BotFaultError(REASON_TIMEOUT_WALL, "wall_timeout")
        try:
            chunk = os.read(fd, min(128, max_bytes + 2 - len(buf)))
        except BlockingIOError:
            continue
        except OSError as exc:
            raise BotFaultError(REASON_CRASH, "read_error") from exc
        if not chunk:
            raise BotFaultError(REASON_CRASH, "unexpected_eof")
        nl_idx = chunk.find(b"\n")
        if nl_idx != -1:
            buf.extend(chunk[:nl_idx])
            if len(buf) > max_bytes:
                raise BotFaultError(REASON_INVALID_IO, "line_too_large")
            try:
                return buf.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise BotFaultError(REASON_INVALID_IO, "non_utf8") from exc
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise BotFaultError(REASON_INVALID_IO, "line_too_large")


def _signal_process(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


class LocalSubprocessBotTransport:
    """Offline restricted-subprocess bot runner with SIGSTOP/SIGCONT chess clock.

    Each bot runs in its own isolated child process and empty read-only temp cwd,
    with scrubbed env, ``stderr=DEVNULL``, POSIX rlimits, idle pause between turns,
    per-turn/per-match CPU chess clock, and a 500ms wall-clock deadlock watchdog.
    """

    def __init__(
        self,
        spec: BotSpec,
        clock: ClockConfig | None = None,
        *,
        python_bin: str | None = None,
    ) -> None:
        self.spec = spec
        self.clock = clock or ClockConfig()
        self._python_bin = python_bin or sys.executable
        self._tmpdir: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._paused: bool = False
        self._closed: bool = False
        self._turn_index: int = 0
        self._last_cpu_us: int = 0
        self._active_wall_us: int = 0
        self._start()

    def _resolve_local_argv(self) -> list[str]:
        bot_dir = self.spec.bot_dir.resolve()
        rt = self.spec.runtime.lower().strip()
        if rt == "auto":
            if (bot_dir / "bot.py").is_file():
                rt = "python"
            elif (bot_dir / "bot.js").is_file():
                rt = "node"
            elif (bot_dir / "bot").is_file():
                rt = "rust"
            else:
                raise BotFaultError(REASON_SANDBOX_ERROR, "no_bot_entrypoint")

        if rt == "python":
            return [self._python_bin, "-I", "-u", str(bot_dir / "bot.py")]
        if rt == "node":
            node_bin = shutil.which("node")
            if not node_bin:
                raise BotFaultError(REASON_SANDBOX_ERROR, "node_missing")
            return [node_bin, str(bot_dir / "bot.js")]
        if rt == "rust":
            return [str(bot_dir / "bot")]
        raise BotFaultError(REASON_SANDBOX_ERROR, "unsupported_runtime")

    def _start(self) -> None:
        argv = self._resolve_local_argv()
        self._tmpdir = tempfile.mkdtemp(prefix="cns-bot-")
        try:
            os.chmod(self._tmpdir, 0o500)
        except OSError:
            pass
        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=self._tmpdir,
                env=_scrubbed_env(),
                close_fds=True,
                start_new_session=True,
                preexec_fn=_apply_posix_rlimits if os.name == "posix" else None,
            )
            if self._proc.stdout is not None:
                os.set_blocking(self._proc.stdout.fileno(), False)
            # Freeze immediately until Referee grants first turn
            if os.name == "posix":
                _signal_process(self._proc.pid, signal.SIGSTOP)
                self._paused = True
        except Exception as exc:
            self.close()
            raise BotFaultError(REASON_SANDBOX_ERROR, "spawn_failed") from exc

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def cpu_time_us(self) -> int:
        return max(self._last_cpu_us, self._active_wall_us if self._last_cpu_us == 0 else self._last_cpu_us)

    def _resume(self) -> None:
        if self._proc is not None and self._paused and os.name == "posix":
            _signal_process(self._proc.pid, signal.SIGCONT)
            self._paused = False

    def _pause(self) -> None:
        if self._proc is not None and not self._paused and os.name == "posix":
            _signal_process(self._proc.pid, signal.SIGSTOP)
            self._paused = True

    def _write_line(self, line: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise BotFaultError(REASON_CRASH, "stdin_closed")
        if self._proc.poll() is not None:
            raise BotFaultError(REASON_CRASH, "process_exited")
        try:
            self._proc.stdin.write((line + "\n").encode("ascii"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise BotFaultError(REASON_CRASH, "write_failed") from exc

    def send_init(self, line: str) -> None:
        self._resume()
        try:
            self._write_line(line)
        finally:
            self._pause()

    def step(self, line: str) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise BotFaultError(REASON_CRASH, "stdout_closed")
        if self._proc.poll() is not None:
            raise BotFaultError(REASON_CRASH, "process_exited")

        self._resume()
        start_ns = time.monotonic_ns()
        timeout_ms = (
            max(self.clock.wall_timeout_ms, self.clock.startup_timeout_ms)
            if self._turn_index == 0
            else self.clock.wall_timeout_ms
        )
        deadline_ns = start_ns + timeout_ms * 1_000_000
        try:
            self._write_line(line)
            response = _read_bounded_line(self._proc.stdout.fileno(), deadline_ns)
        finally:
            end_ns = time.monotonic_ns()
            turn_wall_us = max(0, (end_ns - start_ns) // 1000)
            self._active_wall_us += turn_wall_us
            self._pause()

        self._turn_index += 1
        # Sample live CPU usage unconditionally on every turn so fast (<20ms/turn)
        # or multi-threaded bots cannot bypass cumulative match CPU limits.
        # Fall back to active SIGCONT->SIGSTOP duration if OS CPU counters
        # (/proc or ps) are unavailable in a restricted sandbox.
        sampled = _read_process_cpu_us(self._proc.pid)
        if sampled is not None:
            prev = self._last_cpu_us
            self._last_cpu_us = max(prev, sampled)
            turn_cpu_us = self._last_cpu_us - prev
            cum_cpu_us = self._last_cpu_us
        else:
            turn_cpu_us = turn_wall_us
            cum_cpu_us = self._active_wall_us
        # On turn 0 allow interpreter boot overhead unless wildly excessive (>4x)
        turn_limit_us = self.clock.cpu_per_turn_ms * 1000
        if self._turn_index == 1:
            turn_limit_us = max(turn_limit_us * 4, turn_limit_us)
        if turn_cpu_us > turn_limit_us:
            raise BotFaultError(REASON_TIMEOUT_CPU, "cpu_turn_exceeded")
        if cum_cpu_us > self.clock.cpu_per_match_ms * 1000:
            raise BotFaultError(REASON_TIMEOUT_CPU, "cpu_match_exceeded")
        return response

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            sampled = _read_process_cpu_us(self._proc.pid)
            if sampled is not None:
                self._last_cpu_us = max(self._last_cpu_us, sampled)
            if self._paused and os.name == "posix":
                _signal_process(self._proc.pid, signal.SIGCONT)
                self._paused = False
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.kill()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            self._proc = None
        if self._tmpdir:
            try:
                os.chmod(self._tmpdir, 0o700)
            except OSError:
                pass
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None


class DockerBotTransport:
    """Ephemeral ``--network=none`` Docker container transport with cgroup pause."""

    def __init__(
        self,
        spec: BotSpec,
        clock: ClockConfig | None = None,
        docker_config: DockerConfig | None = None,
        *,
        cgroup_stat_reader: Callable[[str], str | None] | None = None,
    ) -> None:
        self.spec = spec
        self.clock = clock or ClockConfig()
        self.docker_config = docker_config or DockerConfig()
        self._cgroup_stat_reader = cgroup_stat_reader
        self.container_name = f"cns-bot-{spec.bot_id}-{uuid.uuid4().hex[:12]}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._paused: bool = False
        self._closed: bool = False
        self._turn_index: int = 0
        self._last_cpu_us: int = 0
        self._active_wall_us: int = 0
        self._cpu_us: int = 0
        self._start()

    def _run_docker(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        timeout: float = 10.0,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [self.docker_config.docker_bin, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=check,
            timeout=timeout,
        )

    def _start(self) -> None:
        create_argv = build_docker_create_argv(
            container_name=self.container_name,
            bot_dir=self.spec.bot_dir,
            runtime=self.spec.runtime,
            config=self.docker_config,
        )
        try:
            subprocess.run(
                create_argv,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=15.0,
            )
            self._proc = subprocess.Popen(
                [self.docker_config.docker_bin, "start", "--attach", "--interactive", self.container_name],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=_scrubbed_env(),
                close_fds=True,
            )
            if self._proc.stdout is not None:
                os.set_blocking(self._proc.stdout.fileno(), False)
            self._pause(strict=True, retries=10, retry_delay_s=0.05)
        except Exception as exc:
            self.close()
            raise BotFaultError(REASON_SANDBOX_ERROR, "docker_start_failed") from exc

    @property
    def cpu_time_us(self) -> int:
        return self._cpu_us

    def _read_cgroup_cpu_us(self) -> int | None:
        """Read container cgroup v2 CPU usage in microseconds via ``cpu.stat``."""
        if self._cgroup_stat_reader is not None:
            raw = self._cgroup_stat_reader(self.container_name)
            if not raw or not isinstance(raw, str):
                return None
        else:
            if self._paused or self._closed:
                return None
            try:
                res = self._run_docker(
                    ["exec", self.container_name, "cat", "/sys/fs/cgroup/cpu.stat"],
                    check=False,
                    timeout=1.0,
                )
            except Exception:
                return None
            if res.returncode != 0:
                return None
            raw = res.stdout.decode("ascii", errors="ignore")

        has_usage = any(
            len(parts) == 2 and parts[0] == "usage_usec" and parts[1].isdigit()
            for parts in (line.strip().split() for line in raw.splitlines())
        )
        if not has_usage:
            return None
        return parse_cgroup_cpu_stat_usec(raw)

    def _pause(
        self,
        *,
        strict: bool = True,
        retries: int = 0,
        retry_delay_s: float = 0.05,
    ) -> None:
        if self._paused or self._closed:
            return
        last_err: Exception | None = None
        attempts = max(1, retries + 1)
        for attempt in range(attempts):
            if self._proc is None or self._proc.poll() is not None:
                if strict:
                    raise BotFaultError(REASON_SANDBOX_ERROR, "docker_container_exited")
                return
            try:
                res = self._run_docker(["pause", self.container_name], check=True)
                if res.returncode == 0:
                    self._paused = True
                    return
                last_err = RuntimeError(f"docker pause exited {res.returncode}")
            except Exception as exc:
                last_err = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay_s)
        if strict:
            raise BotFaultError(REASON_SANDBOX_ERROR, "docker_pause_failed") from last_err

    def _resume(self) -> None:
        if not self._paused or self._closed:
            return
        try:
            res = self._run_docker(["unpause", self.container_name], check=True)
            if res.returncode != 0:
                raise RuntimeError(f"docker unpause exited {res.returncode}")
            self._paused = False
        except BotFaultError:
            raise
        except Exception as exc:
            raise BotFaultError(REASON_SANDBOX_ERROR, "docker_unpause_failed") from exc

    def _write_line(self, line: str) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise BotFaultError(REASON_CRASH, "container_exited")
        try:
            self._proc.stdin.write((line + "\n").encode("ascii"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise BotFaultError(REASON_CRASH, "container_write_failed") from exc

    def send_init(self, line: str) -> None:
        self._resume()
        try_failed = False
        try:
            self._write_line(line)
        except BaseException:
            try_failed = True
            raise
        finally:
            self._pause(strict=not try_failed)

    def step(self, line: str) -> str:
        if self._proc is None or self._proc.stdout is None or self._proc.poll() is not None:
            raise BotFaultError(REASON_CRASH, "container_exited")
        self._resume()
        start_ns = time.monotonic_ns()
        timeout_ms = (
            max(self.clock.wall_timeout_ms, self.clock.startup_timeout_ms)
            if self._turn_index == 0
            else self.clock.wall_timeout_ms
        )
        deadline_ns = start_ns + timeout_ms * 1_000_000
        sampled: int | None = None
        turn_wall_us = 0
        try_failed = False
        try:
            self._write_line(line)
            response = _read_bounded_line(self._proc.stdout.fileno(), deadline_ns)
            sampled = self._read_cgroup_cpu_us()
        except BaseException:
            try_failed = True
            raise
        finally:
            end_ns = time.monotonic_ns()
            turn_wall_us = max(0, (end_ns - start_ns) // 1000)
            self._active_wall_us += turn_wall_us
            if try_failed:
                self._cpu_us += turn_wall_us
            self._pause(strict=not try_failed)

        self._turn_index += 1
        if sampled is not None:
            prev = self._last_cpu_us
            self._last_cpu_us = max(prev, sampled)
            turn_cpu_us = self._last_cpu_us - prev
            cum_cpu_us = max(self._cpu_us, self._last_cpu_us)
        else:
            turn_cpu_us = turn_wall_us
            cum_cpu_us = self._cpu_us + turn_wall_us
        self._cpu_us = max(self._cpu_us, cum_cpu_us)

        # On turn 0 allow interpreter boot overhead unless wildly excessive (>4x)
        turn_limit_us = self.clock.cpu_per_turn_ms * 1000
        if self._turn_index == 1:
            turn_limit_us = max(turn_limit_us * 4, turn_limit_us)
        if turn_cpu_us > turn_limit_us:
            raise BotFaultError(REASON_TIMEOUT_CPU, "cpu_turn_exceeded")
        if cum_cpu_us > self.clock.cpu_per_match_ms * 1000:
            raise BotFaultError(REASON_TIMEOUT_CPU, "cpu_match_exceeded")
        return response

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._proc.poll() is None:
                try:
                    self._proc.kill()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            self._proc = None
        try:
            self._run_docker(["rm", "-f", self.container_name], check=False)
        except Exception:
            pass


class InMemoryBotTransport:
    """Deterministic in-process transport used strictly for unit tests."""

    def __init__(
        self,
        step_fn: Callable[[str], str],
        *,
        init_fn: Callable[[str], None] | None = None,
        cpu_us_per_turn: int = 100,
    ) -> None:
        self._step_fn = step_fn
        self._init_fn = init_fn
        self._cpu_us_per_turn = cpu_us_per_turn
        self._cpu_us = 0
        self.closed = False

    @property
    def cpu_time_us(self) -> int:
        return self._cpu_us

    def send_init(self, line: str) -> None:
        if self._init_fn is not None:
            self._init_fn(line)

    def step(self, line: str) -> str:
        self._cpu_us += self._cpu_us_per_turn
        return self._step_fn(line)

    def close(self) -> None:
        self.closed = True


def run_isolated_match(
    bot_a: BotSpec,
    bot_b: BotSpec,
    *,
    seed: int,
    mode: str = "subprocess",
    clock: ClockConfig | None = None,
    docker_config: DockerConfig | None = None,
    max_turns: int = MAX_TURNS,
    win_score: int = WIN_SCORE,
) -> MatchResult:
    """Run a 3-way isolated match between ``bot_a`` and ``bot_b``."""
    eff_clock = clock or ClockConfig()
    if mode == "docker":
        ta: BotTransport = DockerBotTransport(bot_a, eff_clock, docker_config)
        tb: BotTransport = DockerBotTransport(bot_b, eff_clock, docker_config)
    elif mode == "subprocess":
        ta = LocalSubprocessBotTransport(bot_a, eff_clock)
        tb = LocalSubprocessBotTransport(bot_b, eff_clock)
    else:
        raise ValueError(f"Unsupported sandbox mode: {mode!r}")

    return run_match(
        ta,
        tb,
        seed=seed,
        bot_a_id=bot_a.bot_id,
        bot_b_id=bot_b.bot_id,
        max_turns=max_turns,
        win_score=win_score,
    )
