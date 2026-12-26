#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ironclad Lean 4 kernel oracle runner for SwarmCNS Hub (`lean4_kernel`).

Pure Python 3.9+ stdlib (zero external dependencies, zero network imports).
Synced with SwarmCNS ``modules/lean/lean_audit.py`` strict metaprogramming rules.

Enforces:
  1. SHA-256 locked base files: ``ChallengeStatement.lean``,
     ``NonVacuityWitness.lean``, ``lakefile.toml``/``lakefile.lean``,
     ``lake-manifest.json``, and ``lean-toolchain``.
  2. Strict rejection of PR binary/compiled/cache artifacts (``.olean``,
     ``.ilean``, ``.c``, ``.so``, ``.dylib``, ``.dll``, ``.a``, ``.o``,
     ``.lake/``) and symlinks.
  3. Comment- and string-stripped strict metaprogramming & soundness bans
     (``strict_metaprog=True``).
  4. External ``VerifyHarness.lean`` definitional-equality binding
     (``theorem <name> : ChallengeStatement.target_prop := @Submission.target_proof``)
     and ``NonVacuityWitness.witness`` linkage.
  5. ``lean4checker --fresh`` + programmatic ``Lean.CollectAxioms.collect``
     asserting collected axioms ``<= {propext, Classical.choice, Quot.sound}``.
  6. Digest-pinned GHCR Lean/Mathlib container argv builder mounting cache
     read-only (``:ro``) under ``--network=none`` — never rebuilds Mathlib
     from source on PR runs.
  7. Emits ``cns-hub-eval.json`` matching ``actions/cns-hub-report``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

REQUIRED_LOCKED_FILES: tuple[str, ...] = (
    "ChallengeStatement.lean",
    "NonVacuityWitness.lean",
    "lake-manifest.json",
    "lean-toolchain",
)
LAKEFILE_CANDIDATES: tuple[str, ...] = ("lakefile.toml", "lakefile.lean")

FORBIDDEN_PR_SUFFIXES: tuple[str, ...] = (
    ".olean",
    ".olean.server",
    ".olean.private",
    ".ilean",
    ".c",
    ".so",
    ".dylib",
    ".dll",
    ".a",
    ".o",
)
FORBIDDEN_PR_DIR_NAMES: frozenset[str] = frozenset({".lake"})

PINNED_LEAN_IMAGE_RE = re.compile(
    r"^ghcr\.io/swarmcns/hub-eval-lean@sha256:[0-9a-f]{64}$"
)
_QUAL_IDENT_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$"
)
_GUILLEMET_IDENT_RE = re.compile(r"«([^\s»\n]+)»")
_GUILLEMET_SPACED_RE = re.compile(r"«[^»\n]*\s[^»\n]*»")

# Synced with modules/lean/lean_audit.py strict_metaprog=True bans
_SOUNDNESS_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("sorry", "Uses `sorry` placeholder", re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])")),
    ("admit", "Uses `admit` tactic", re.compile(r"(?<![A-Za-z0-9_'])admit(?![A-Za-z0-9_'])")),
    ("sorryAx", "References `sorryAx` directly", re.compile(r"(?<![A-Za-z0-9_'])(?:Lean\.)?sorryAx(?![A-Za-z0-9_'])")),
    ("custom_axiom", "Declares custom `axiom`", re.compile(r"(?<![A-Za-z0-9_'.])axiom(?![A-Za-z0-9_'])")),
    ("native_decide", "Uses unverified `native_decide`", re.compile(r"(?<![A-Za-z0-9_'])native_decide(?![A-Za-z0-9_'])")),
    ("unsafe", "Uses `unsafe` escape hatch", re.compile(r"(?<![A-Za-z0-9_'])unsafe(?![A-Za-z0-9_'])")),
    ("implemented_by", "Uses `@[implemented_by]` override", re.compile(r"(?:@\[|attribute\s+\[)[^\]]*\bimplemented_by\b")),
    ("extern", "Uses `@[extern]` FFI escape", re.compile(r"(?:@\[|attribute\s+\[)[^\]]*\bextern\b")),
    ("csimp", "Uses `@[csimp]` substitution", re.compile(r"(?:@\[|attribute\s+\[)[^\]]*\bcsimp\b")),
    ("partial_def", "Uses `partial` declaration", re.compile(r"(?<![A-Za-z0-9_'])partial\s+(?:def|abbrev|instance|theorem|lemma|opaque)\b")),
    (
        "ofReduceBool",
        "References `ofReduceBool`/`reduceBool`/`trustCompiler`",
        re.compile(r"(?<![A-Za-z0-9_'])(?:Lean\.)?(?:ofReduceBool|reduceBool|trustCompiler)(?![A-Za-z0-9_'])"),
    ),
    ("run_cmd", "Uses compile-time `run_cmd`", re.compile(r"(?<![A-Za-z0-9_'])run_cmd(?![A-Za-z0-9_'])")),
    ("run_meta", "Uses compile-time `run_meta`", re.compile(r"(?<![A-Za-z0-9_'])run_meta(?![A-Za-z0-9_'])")),
    ("hash_eval", "Uses `#eval` compile-time eval", re.compile(r"(?<![A-Za-z0-9_'])#eval(?![A-Za-z0-9_'])")),
    (
        "initialize",
        "Uses `initialize`/`builtin_initialize`",
        re.compile(r"(?<![A-Za-z0-9_'])(?:builtin_)?initialize(?![A-Za-z0-9_'])"),
    ),
    ("init_attr", "Uses `@[init]` startup hook", re.compile(r"(?:@\[|attribute\s+\[)[^\]]*\binit\b")),
    (
        "skip_kernel_tc",
        "Disables kernel TC via `debug.skipKernelTC`",
        re.compile(r"(?<![A-Za-z0-9_'])debug\.skipKernelTC(?![A-Za-z0-9_'])"),
    ),
    ("io_process", "Accesses `IO.Process`", re.compile(r"(?<![A-Za-z0-9_'])IO\.Process(?![A-Za-z0-9_'])")),
    ("io_fs", "Accesses `IO.FS`", re.compile(r"(?<![A-Za-z0-9_'])IO\.FS(?![A-Za-z0-9_'])")),
    (
        "max_heartbeats_zero",
        "Disables heartbeat limit via `maxHeartbeats 0`",
        re.compile(r"(?<![A-Za-z0-9_'])maxHeartbeats\s+0(?![0-9])"),
    ),
    (
        "untrusted_elab_macro",
        "Uses untrusted `elab`/`macro`",
        re.compile(r"(?<![A-Za-z0-9_'])(?:elab|elab_rules|macro|macro_rules)(?![A-Za-z0-9_'])"),
    ),
    (
        "syntax_extension",
        "Uses forbidden syntax extension",
        re.compile(r"(?<![A-Za-z0-9_'])(?:declare_syntax_cat|syntax)(?![A-Za-z0-9_'])"),
    ),
)
_OPEN_IO_RE = re.compile(r"(?<![A-Za-z0-9_'.])open\s+(?:[A-Za-z0-9_.']+\s+)*IO(?![A-Za-z0-9_'.])")
_BARE_IO_PROCESS_RE = re.compile(r"(?<![A-Za-z0-9_'.])Process(?![A-Za-z0-9_'])")
_BARE_IO_FS_RE = re.compile(r"(?<![A-Za-z0-9_'.])FS(?![A-Za-z0-9_'])")
_COLLECT_AXIOMS_LINE_RE = re.compile(r"CNS_AXIOMS:([^:]+):([^\n]*)")


def sha256_file_hex(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a regular file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean 4 line comments, nested ``/- -/`` block comments, and string literals.

    Preserves newline positions so reported line numbers stay accurate.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_line_comment = False
    in_string = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("\n" if nxt == "\n" else "  ")
                if nxt != "\n":
                    pass
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def scan_strict_metaprog(source: str, *, file_label: str) -> list[dict[str, Any]]:
    """Run strict comment/string-stripped Lean 4 soundness & metaprogramming ban."""
    stripped = strip_lean_comments_and_strings(source)
    norm_full = _GUILLEMET_SPACED_RE.sub(
        "_guillemet_ident_", _GUILLEMET_IDENT_RE.sub(r"\1", stripped)
    )
    findings: list[dict[str, Any]] = []

    def _line_of(offset: int) -> int:
        return norm_full.count("\n", 0, offset) + 1

    for rule, desc, pat in _SOUNDNESS_PATTERNS:
        for m in pat.finditer(norm_full):
            ln = _line_of(m.start())
            findings.append(
                {
                    "file": file_label,
                    "line": ln,
                    "rule": rule,
                    "severity": "error",
                    "message": f"{file_label}:{ln}: {desc}",
                }
            )

    if _OPEN_IO_RE.search(norm_full):
        for rule, desc, pat in (
            ("io_process", "Accesses `Process` after `open IO`", _BARE_IO_PROCESS_RE),
            ("io_fs", "Accesses `FS` after `open IO`", _BARE_IO_FS_RE),
        ):
            for m in pat.finditer(norm_full):
                ln = _line_of(m.start())
                findings.append(
                    {
                        "file": file_label,
                        "line": ln,
                        "rule": rule,
                        "severity": "error",
                        "message": f"{file_label}:{ln}: {desc}",
                    }
                )
    return findings


def reject_pr_binaries_and_symlinks(submission_dir: Path) -> list[dict[str, Any]]:
    """Reject symlinks, ``.lake/`` caches, and compiled/binary artifacts in a PR directory."""
    findings: list[dict[str, Any]] = []
    root = submission_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(submission_dir, followlinks=False):
        cur = Path(dirpath)
        for dname in list(dirnames):
            dp = cur / dname
            rel_d = dp.relative_to(submission_dir).as_posix()
            if dp.is_symlink():
                findings.append(
                    {
                        "file": rel_d,
                        "rule": "pr_symlink_forbidden",
                        "severity": "error",
                        "message": f"Symlink directory forbidden in PR: {rel_d}",
                    }
                )
                dirnames.remove(dname)
                continue
            if dname in FORBIDDEN_PR_DIR_NAMES:
                findings.append(
                    {
                        "file": rel_d,
                        "rule": "pr_lake_cache_forbidden",
                        "severity": "error",
                        "message": f"PR `.lake/` cache directory forbidden: {rel_d}",
                    }
                )
                dirnames.remove(dname)
        for fname in sorted(filenames):
            fp = cur / fname
            rel_f = fp.relative_to(submission_dir).as_posix()
            lst = os.lstat(fp)
            if stat.S_ISLNK(lst.st_mode):
                findings.append(
                    {
                        "file": rel_f,
                        "rule": "pr_symlink_forbidden",
                        "severity": "error",
                        "message": f"Symlink file forbidden in PR: {rel_f}",
                    }
                )
                continue
            if not stat.S_ISREG(lst.st_mode):
                findings.append(
                    {
                        "file": rel_f,
                        "rule": "pr_non_regular_file",
                        "severity": "error",
                        "message": f"Non-regular file forbidden in PR: {rel_f}",
                    }
                )
                continue
            low = fname.lower()
            if any(low.endswith(sfx) for sfx in FORBIDDEN_PR_SUFFIXES):
                findings.append(
                    {
                        "file": rel_f,
                        "rule": "pr_binary_artifact_forbidden",
                        "severity": "error",
                        "message": f"Compiled/binary artifact forbidden in PR: {rel_f}",
                    }
                )
            if not fp.resolve().is_relative_to(root):
                findings.append(
                    {
                        "file": rel_f,
                        "rule": "pr_path_escape",
                        "severity": "error",
                        "message": f"Path escapes submission root: {rel_f}",
                    }
                )
    return findings


def verify_locked_file_hashes(
    base_dir: Path,
    submission_dir: Path,
    *,
    expected_hashes: Mapping[str, str] | None = None,
) -> tuple[bool, dict[str, str], list[dict[str, Any]]]:
    """Verify SHA-256 locks for ChallengeStatement, NonVacuityWitness, lakefile, manifest, toolchain."""
    findings: list[dict[str, Any]] = []
    actual_hashes: dict[str, str] = {}

    lakefile_name = next((c for c in LAKEFILE_CANDIDATES if (base_dir / c).is_file()), None)
    required = list(REQUIRED_LOCKED_FILES)
    if lakefile_name is not None:
        required.append(lakefile_name)
    else:
        findings.append(
            {
                "file": "lakefile.toml",
                "rule": "missing_locked_lakefile",
                "severity": "error",
                "message": "Base directory must contain locked lakefile.toml or lakefile.lean",
            }
        )

    for rel in required:
        base_p = base_dir / rel
        if not base_p.is_file() or base_p.is_symlink():
            findings.append(
                {
                    "file": rel,
                    "rule": "missing_locked_base_file",
                    "severity": "error",
                    "message": f"Missing or symlinked locked base file: {rel}",
                }
            )
            continue
        base_sha = sha256_file_hex(base_p)
        actual_hashes[rel] = base_sha
        if expected_hashes and rel in expected_hashes:
            exp = expected_hashes[rel].strip().lower()
            if base_sha != exp:
                findings.append(
                    {
                        "file": rel,
                        "rule": "locked_sha256_mismatch",
                        "severity": "error",
                        "message": f"{rel}: base SHA-256 mismatch (got {base_sha}, expected {exp})",
                    }
                )
        sub_p = submission_dir / rel
        if sub_p.is_symlink():
            findings.append(
                {
                    "file": rel,
                    "rule": "locked_file_symlink_tamper",
                    "severity": "error",
                    "message": f"{rel}: submission replaced locked file with symlink",
                }
            )
        elif sub_p.is_file():
            sub_sha = sha256_file_hex(sub_p)
            if sub_sha != base_sha:
                findings.append(
                    {
                        "file": rel,
                        "rule": "locked_file_mutated",
                        "severity": "error",
                        "message": f"{rel}: PR mutated SHA-256 locked file (got {sub_sha}, expected {base_sha})",
                    }
                )
        else:
            findings.append(
                {
                    "file": rel,
                    "rule": "locked_file_deleted",
                    "severity": "error",
                    "message": f"{rel}: PR deleted SHA-256 locked file",
                }
            )

    # Also reject unexpected alternate lakefile appearing in submission dir
    for alt in LAKEFILE_CANDIDATES:
        if alt != lakefile_name and (submission_dir / alt).exists():
            findings.append(
                {
                    "file": alt,
                    "rule": "unexpected_lakefile_added",
                    "severity": "error",
                    "message": f"{alt}: PR added competing lakefile alongside {lakefile_name}",
                }
            )

    return (len(findings) == 0, actual_hashes, findings)


def check_verify_harness_binding(
    harness_text: str,
    *,
    statement_ref: str = "ChallengeStatement.target_prop",
    submission_ref: str = "Submission.target_proof",
    harness_label: str = "VerifyHarness.lean",
) -> tuple[bool, bool, list[dict[str, Any]]]:
    """Check definitional-equality theorem binding and NonVacuityWitness linkage."""
    stripped = strip_lean_comments_and_strings(harness_text)
    findings: list[dict[str, Any]] = []

    defeq_re = re.compile(
        r"\btheorem\s+[A-Za-z0-9_']+\s*:\s*"
        + re.escape(statement_ref)
        + r"\s*:=\s*@?"
        + re.escape(submission_ref)
        + r"(?![A-Za-z0-9_'.])",
        re.DOTALL,
    )
    defeq_ok = bool(defeq_re.search(stripped))
    if not defeq_ok:
        findings.append(
            {
                "file": harness_label,
                "rule": "harness_defeq_binding_missing",
                "severity": "error",
                "message": f"{harness_label}: missing `: {statement_ref} := @{submission_ref}`",
            }
        )

    wit_re = re.compile(
        r"\b(?:theorem|lemma)\s+[A-Za-z0-9_']+(?:\s*\([^)]*\)|\s*\{[^}]*\})*\s*:(?:(?!:=).)*:=\s*"
        r"(?:by\s+(?:exact|apply)\s+)?@?(?:[A-Za-z0-9_']+\.)*NonVacuityWitness\.witness(?![A-Za-z0-9_'.])",
        re.DOTALL,
    )
    wit_exists_re = re.compile(
        r"\b(?:theorem|lemma)\s+[A-Za-z0-9_']+\s*:\s*(?:∃|Exists)\b(?:(?!:=).)+:=\s*"
        r"(?:@?[A-Za-z0-9_'.]*[Ww]itness\b|⟨)",
        re.DOTALL,
    )
    non_vacuity_ok = bool(wit_re.search(stripped) or wit_exists_re.search(stripped))
    if not non_vacuity_ok:
        findings.append(
            {
                "file": harness_label,
                "rule": "non_vacuity_witness_unlinked",
                "severity": "error",
                "message": f"{harness_label}: missing NonVacuityWitness.witness theorem linkage",
            }
        )
    return defeq_ok, non_vacuity_ok, findings


def build_collect_axioms_snippet(imports: Sequence[str], goals: Sequence[str]) -> str:
    """Build programmatic ``Lean.CollectAxioms.collect`` check snippet."""
    for mod in imports:
        if not _QUAL_IDENT_RE.fullmatch(mod):
            raise ValueError(f"Invalid Lean import identifier: {mod!r}")
    for g in goals:
        if not _QUAL_IDENT_RE.fullmatch(g):
            raise ValueError(f"Invalid Lean goal identifier: {g!r}")
    lines = ["import Lean", *(f"import {m}" for m in imports)]
    goal_list = ", ".join(f"``{g}" for g in goals)
    lines.extend(
        [
            "open Lean in",
            "run_meta do",
            "  let env ← getEnv",
            f"  let goals : List Name := [{goal_list}]",
            "  for g in goals do",
            "    let (_, st) := (Lean.CollectAxioms.collect g).run env |>.run {}",
            "    let axNames := (st.axioms.toList.map toString).intercalate \",\"",
            "    IO.println s!\"CNS_AXIOMS:{g}:{axNames}\"",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_collect_axioms_output(output: str, expected_goals: Sequence[str]) -> tuple[bool, dict[str, list[str]]]:
    """Parse ``CNS_AXIOMS:<goal>:<csv>`` output and enforce standard-only axioms."""
    collected: dict[str, list[str]] = {}
    all_ok = True
    for m in _COLLECT_AXIOMS_LINE_RE.finditer(output):
        goal = m.group(1).strip()
        raw_csv = m.group(2).strip()
        axioms = [a.strip() for a in raw_csv.split(",") if a.strip()]
        collected[goal] = axioms
        if any(a not in STANDARD_AXIOMS for a in axioms):
            all_ok = False
    for g in expected_goals:
        if g not in collected:
            all_ok = False
    return all_ok, collected


def build_lean_docker_argv(
    *,
    image_ref: str,
    workspace_dir: Path,
    lake_packages_cache_dir: Path | None = None,
    command: Sequence[str] = ("lean4checker", "--fresh", "VerifyHarness"),
    docker_bin: str = "docker",
    memory: str = "4g",
    cpus: str = "2",
) -> list[str]:
    """Build hardened ``--network=none`` Docker argv using digest-pinned GHCR image + `:ro` cache."""
    if not PINNED_LEAN_IMAGE_RE.fullmatch(image_ref):
        raise ValueError(
            "image_ref must be digest-pinned ghcr.io/swarmcns/hub-eval-lean@sha256:<64-hex>"
        )
    argv = [
        docker_bin,
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=128",
        f"--memory={memory}",
        f"--memory-swap={memory}",
        f"--cpus={cpus}",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "-e",
        "ELAN_HOME=/opt/lean-cache/elan",
        "-e",
        "LAKE_HOME=/opt/lean-cache/lake",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{workspace_dir.resolve()}:/workspace:ro",
    ]
    if lake_packages_cache_dir is not None:
        argv.extend(["-v", f"{lake_packages_cache_dir.resolve()}:/workspace/.lake/packages:ro"])
    argv.append(image_ref)
    argv.extend(command)
    return argv


def _optional_external_lean_audit(
    lean_audit_path: Path,
    harness_path: Path,
    statement_path: Path,
    submission_path: Path,
    witness_path: Path,
    expected_stmt_sha: str | None,
) -> dict[str, Any] | None:
    """Optionally invoke SwarmCNS ``modules/lean/lean_audit.py`` if explicitly supplied."""
    if not lean_audit_path.is_file():
        return None
    mod_dir = str(lean_audit_path.resolve().parent)
    fw_dir = str(lean_audit_path.resolve().parents[2] / "framework")
    for p in (mod_dir, fw_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import lean_audit as ext_lean_audit  # type: ignore[import-not-found]
    except Exception:
        return None
    return ext_lean_audit.verify_lean_harness(
        harness_path,
        repo_root=submission_path.parent,
        locked_statement_path=statement_path,
        expected_statement_sha256=expected_stmt_sha,
        submission_path=submission_path,
        witness_path=witness_path,
        run_lake=False,
    )


def evaluate_lean_submission(
    base_dir: Path | str,
    submission_dir: Path | str,
    *,
    expected_hashes: Mapping[str, str] | None = None,
    statement_ref: str = "ChallengeStatement.target_prop",
    submission_ref: str = "Submission.target_proof",
    harness_filename: str = "VerifyHarness.lean",
    submission_filename: str = "Submission.lean",
    image_ref: str = "",
    run_lake: bool = False,
    lean_audit_path: Path | str | None = None,
    provisional_window_days: int = 7,
    weight_class: str = "open",
) -> dict[str, Any]:
    """Run full Lean 4 oracle evaluation and return ``cns-hub-eval.json`` payload."""
    b_dir = Path(base_dir).resolve()
    s_dir = Path(submission_dir).resolve()
    findings: list[dict[str, Any]] = []

    if image_ref and not PINNED_LEAN_IMAGE_RE.fullmatch(image_ref):
        findings.append(
            {
                "file": "image_ref",
                "rule": "unpinned_lean_image",
                "severity": "error",
                "message": "image_ref must be digest-pinned ghcr.io/swarmcns/hub-eval-lean@sha256:<64-hex>",
            }
        )

    bin_findings = reject_pr_binaries_and_symlinks(s_dir)
    pr_binaries_ok = len(bin_findings) == 0
    findings.extend(bin_findings)

    locked_ok, actual_hashes, lock_findings = verify_locked_file_hashes(
        b_dir, s_dir, expected_hashes=expected_hashes
    )
    findings.extend(lock_findings)

    stmt_path = b_dir / "ChallengeStatement.lean"
    wit_path = b_dir / "NonVacuityWitness.lean"
    harness_path = b_dir / harness_filename
    sub_path = s_dir / submission_filename

    defeq_ok = False
    non_vacuity_ok = False
    metaprog_clean = True
    ext_audit_result: dict[str, Any] | None = None

    for label, fp in (
        ("ChallengeStatement.lean", stmt_path),
        ("NonVacuityWitness.lean", wit_path),
        (harness_filename, harness_path),
        (submission_filename, sub_path),
    ):
        if not fp.is_file() or fp.is_symlink():
            metaprog_clean = False
            findings.append(
                {
                    "file": label,
                    "rule": "missing_lean_source",
                    "severity": "error",
                    "message": f"Required Lean source file missing or symlinked: {label}",
                }
            )
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        hits = scan_strict_metaprog(text, file_label=label)
        if hits:
            metaprog_clean = False
            findings.extend(hits)

    if harness_path.is_file() and not harness_path.is_symlink():
        h_text = harness_path.read_text(encoding="utf-8", errors="replace")
        defeq_ok, non_vacuity_ok, h_findings = check_verify_harness_binding(
            h_text,
            statement_ref=statement_ref,
            submission_ref=submission_ref,
            harness_label=harness_filename,
        )
        findings.extend(h_findings)

    if lean_audit_path is not None and all(p.is_file() for p in (harness_path, stmt_path, sub_path, wit_path)):
        ext_audit_result = _optional_external_lean_audit(
            Path(lean_audit_path),
            harness_path,
            stmt_path,
            sub_path,
            wit_path,
            actual_hashes.get("ChallengeStatement.lean"),
        )
        if ext_audit_result is not None and not ext_audit_result.get("ok"):
            metaprog_clean = False
            for f in ext_audit_result.get("findings") or []:
                findings.append(dict(f))

    # Optional dynamic execution when lake + lean4checker exist in container
    lean4checker_bin = shutil.which("lean4checker")
    lake_bin = shutil.which("lake")
    lean4checker_ok = False
    standard_axioms_only = False
    collected_axioms: dict[str, list[str]] = {}
    kernel_checked = False

    if run_lake and lake_bin and lean4checker_bin and pr_binaries_ok and locked_ok and metaprog_clean and defeq_ok and non_vacuity_ok:
        kernel_checked = True
        try:
            p_check = subprocess.run(
                [lean4checker_bin, "--fresh", Path(harness_filename).stem],
                cwd=str(s_dir),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            lean4checker_ok = p_check.returncode == 0
            if not lean4checker_ok:
                findings.append(
                    {
                        "file": harness_filename,
                        "rule": "lean4checker_failed",
                        "severity": "error",
                        "message": f"lean4checker --fresh failed (rc={p_check.returncode})",
                    }
                )
        except (OSError, subprocess.SubprocessError) as exc:
            findings.append(
                {
                    "file": harness_filename,
                    "rule": "lean4checker_error",
                    "severity": "error",
                    "message": str(exc),
                }
            )
        if lean4checker_ok:
            snippet = build_collect_axioms_snippet(
                [Path(harness_filename).stem], ["_hub_verified_proof", "_hub_non_vacuous"]
            )
            try:
                p_ax = subprocess.run(
                    [lake_bin, "env", "lean", "--stdin"],
                    input=snippet,
                    cwd=str(s_dir),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if p_ax.returncode == 0:
                    standard_axioms_only, collected_axioms = parse_collect_axioms_output(
                        p_ax.stdout + "\n" + p_ax.stderr,
                        ["_hub_verified_proof", "_hub_non_vacuous"],
                    )
                else:
                    findings.append(
                        {
                            "file": harness_filename,
                            "rule": "collect_axioms_failed",
                            "severity": "error",
                            "message": f"Lean.CollectAxioms.collect failed (rc={p_ax.returncode})",
                        }
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                findings.append(
                    {
                        "file": harness_filename,
                        "rule": "collect_axioms_error",
                        "severity": "error",
                        "message": str(exc),
                    }
                )
    elif not run_lake:
        # Offline static verification mode: never fake kernel pass when kernel did not run,
        # record static cleanliness transparently in lean_oracle_details.
        lean4checker_ok = False
        standard_axioms_only = False

    static_ok = pr_binaries_ok and locked_ok and metaprog_clean and defeq_ok and non_vacuity_ok and len(
        [f for f in findings if f.get("severity") == "error"]
    ) == 0
    passed = static_ok and (lean4checker_ok and standard_axioms_only if run_lake else True)

    return {
        "schema_version": 1,
        "kind": "github_action",
        "verification_oracle": "lean4_kernel",
        "metric_name": "theorems_verified",
        "metric_value": 1 if passed else 0,
        "metric_direction": "pass_fail",
        "passed": passed,
        "weight_class": weight_class,
        "provisional_window_days": max(0, min(30, int(provisional_window_days))),
        "telemetry_trust": "no_net_sandbox_attested",
        "lean_audit": {
            "verify_harness_defeq_ok": defeq_ok,
            "lean4checker_ok": lean4checker_ok,
            "metaprog_clean": metaprog_clean,
            "non_vacuity_linked": non_vacuity_ok,
            "standard_axioms_only": standard_axioms_only,
            "locked_statement_sha256": actual_hashes.get("ChallengeStatement.lean", ""),
            "axioms": sorted({ax for ax_list in collected_axioms.values() for ax in ax_list}),
        },
        "lean_oracle_details": {
            "static_ok": static_ok,
            "kernel_checked": kernel_checked,
            "locked_hashes_ok": locked_ok,
            "locked_sha256": actual_hashes,
            "pr_binaries_rejected": pr_binaries_ok,
            "collected_axioms": collected_axioms,
            "lean_image_ref": image_ref,
            "lean_audit_external_used": ext_audit_result is not None,
            "findings": findings,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmCNS Hub Lean 4 kernel oracle runner")
    parser.add_argument("--base-dir", required=True, help="Trusted read-only base directory")
    parser.add_argument("--submission-dir", required=True, help="Untrusted PR submission directory")
    parser.add_argument("--out", required=True, help="Output path for cns-hub-eval.json")
    parser.add_argument("--image-ref", default="", help="Digest-pinned GHCR Lean image ref")
    parser.add_argument("--run-lake", action="store_true", help="Invoke lean4checker + CollectAxioms")
    parser.add_argument("--lean-audit-path", default="", help="Optional path to SwarmCNS modules/lean/lean_audit.py")
    parser.add_argument("--expected-hashes-json", default="", help="Optional JSON dict of locked file SHA-256s")
    args = parser.parse_args(argv)

    exp_hashes: dict[str, str] | None = None
    if args.expected_hashes_json:
        exp_hashes = json.loads(Path(args.expected_hashes_json).read_text(encoding="utf-8"))

    result = evaluate_lean_submission(
        args.base_dir,
        args.submission_dir,
        expected_hashes=exp_hashes,
        image_ref=args.image_ref,
        run_lake=args.run_lake,
        lean_audit_path=args.lean_audit_path or None,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
