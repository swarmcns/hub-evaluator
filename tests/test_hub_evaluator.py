# SPDX-License-Identifier: Apache-2.0
"""Comprehensive offline tests for hub-evaluator (S3-03).

Covers:
  - 26 pre-committed deterministic epoch seed packs (E01..E26) + manifest.json
  - Lean 4 kernel oracle runner (locks, binaries, metaprogramming, harness, Docker, CollectAxioms)
  - Blind holdout runner (tarball safety, HMAC-SHA256 re-seeding, LCB, canary, stdout scrub, Docker)
  - Workflow & Dockerfile static security lint (40-char SHA pins, zero pull_request_target, Wave 3.5 inputs)
  - All 8 Season 0 flagship challenge manifests (#0-#7) + disjoint Ready card counts (25/20/20/15)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runners.blind_holdout.run_blind_holdout import (  # noqa: E402
    HoldoutValidationError,
    MAX_TARBALL_BYTES,
    build_eval_payload as build_holdout_eval_payload,
    build_holdout_docker_argv,
    check_label_shuffle_canary,
    compute_lcb_score,
    derive_blind_seeds,
    execute_holdout_suite,
    extract_pure_source_tarball,
    main as holdout_main,
    suppress_raw_stdout,
)
from runners.lean_oracle.run_lean_oracle import (  # noqa: E402
    build_collect_axioms_snippet,
    build_lean_docker_argv,
    check_verify_harness_binding,
    evaluate_lean_submission,
    parse_collect_axioms_output,
    reject_pr_binaries_and_symlinks,
    scan_strict_metaprog,
    sha256_file_hex,
)

SWARMCNS_ROOT = Path(os.environ.get("SWARMCNS_DIR") or (REPO_ROOT.parent / "swarmcns"))
HAS_SWARMCNS = SWARMCNS_ROOT.is_dir()
SAMPLE_IMAGE_DIGEST = (
    "ghcr.io/swarmcns/hub-eval-lean@sha256:" + "a" * 64
)


def _make_tar_bytes(entries: list[tuple[str, bytes, int, str]]) -> bytes:
    """Create an in-memory tar.gz archive. Each tuple: (name, data, mode, kind)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, mode, kind in entries:
            info = tarfile.TarInfo(name=name)
            info.mode = mode
            if kind == "reg":
                info.type = tarfile.REGTYPE
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            elif kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = data.decode("utf-8")
                tf.addfile(info)
            elif kind == "lnk":
                info.type = tarfile.LNKTYPE
                info.linkname = data.decode("utf-8")
                tf.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                tf.addfile(info)
    return buf.getvalue()


def _copy_lean_challenge(dest: Path) -> None:
    src = REPO_ROOT / "challenges" / "lean4-swarm-primitives"
    for name in (
        "ChallengeStatement.lean",
        "NonVacuityWitness.lean",
        "Submission.lean",
        "VerifyHarness.lean",
        "lakefile.toml",
        "lake-manifest.json",
        "lean-toolchain",
    ):
        shutil.copy2(src / name, dest / name)


# ---------------------------------------------------------------------------
# 1. Epoch seed packs E01..E26
# ---------------------------------------------------------------------------


def test_epoch_seed_packs_26_deterministic_and_unique() -> None:
    seed_dir = REPO_ROOT / "epoch_seeds"
    manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["pack_count"] == 26
    assert len(manifest["packs"]) == 26

    seen_digests: set[str] = set()
    seen_seed_tuples: set[tuple[int, ...]] = set()
    for idx in range(1, 27):
        eid = f"E{idx:02d}"
        pack_path = seed_dir / f"{eid}.json"
        assert pack_path.is_file(), f"Missing {pack_path}"
        raw = pack_path.read_bytes()
        pack = json.loads(raw.decode("utf-8"))
        entry = manifest["packs"][idx - 1]
        assert entry["epoch_pack_id"] == eid
        assert entry["file_sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["pack_digest_sha256"] == pack["pack_digest_sha256"]
        assert pack["epoch_pack_id"] == eid
        assert pack["immutable"] is True
        assert pack["fallback_tier"] == 2
        assert len(pack["seeds"]) >= 3
        assert pack["pack_digest_sha256"] not in seen_digests
        seen_digests.add(pack["pack_digest_sha256"])
        t = tuple(pack["seeds"])
        assert t not in seen_seed_tuples
        seen_seed_tuples.add(t)

        # Verify determinism from documented domain formula
        domain = f"cns-hub:season-0:epoch:{eid}:{pack['swarm_slug']}"
        assert pack["pack_digest_sha256"] == hashlib.sha256(domain.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Lean 4 kernel oracle runner
# ---------------------------------------------------------------------------


def test_lean_oracle_accepts_clean_season_zero_challenge(tmp_path: Path) -> None:
    base = tmp_path / "base"
    sub = tmp_path / "sub"
    base.mkdir()
    sub.mkdir()
    _copy_lean_challenge(base)
    _copy_lean_challenge(sub)

    lean_audit_path = SWARMCNS_ROOT / "modules" / "lean" / "lean_audit.py"
    result = evaluate_lean_submission(
        base,
        sub,
        image_ref=SAMPLE_IMAGE_DIGEST,
        run_lake=False,
        lean_audit_path=lean_audit_path if lean_audit_path.is_file() else None,
    )
    assert result["passed"] is True
    assert result["verification_oracle"] == "lean4_kernel"
    assert result["lean_audit"]["verify_harness_defeq_ok"] is True
    assert result["lean_audit"]["non_vacuity_linked"] is True
    assert result["lean_audit"]["metaprog_clean"] is True
    assert result["lean_oracle_details"]["locked_hashes_ok"] is True
    assert result["lean_oracle_details"]["pr_binaries_rejected"] is True
    assert result["lean_oracle_details"]["findings"] == []
    # Offline static run must NOT fake kernel verification
    assert result["lean_audit"]["lean4checker_ok"] is False
    assert result["lean_audit"]["standard_axioms_only"] is False

    if HAS_SWARMCNS:
        sys.path.insert(0, str(SWARMCNS_ROOT / "actions" / "cns-hub-report"))
        import report as hub_report  # type: ignore[import-not-found]

        projected = hub_report.project_eval_payload_v1(result)
        assert projected["verification_oracle"] == "lean4_kernel"
        assert projected["lean_audit"]["verify_harness_defeq_ok"] is True


@pytest.mark.parametrize(
    "bad_snippet,expected_rule",
    [
        ("theorem t : True := by sorry\n", "sorry"),
        ("theorem t : True := by admit\n", "admit"),
        ("theorem t : True := Lean.sorryAx\n", "sorryAx"),
        ("axiom bad : False\n", "custom_axiom"),
        ("theorem t : 1 + 1 = 2 := by native_decide\n", "native_decide"),
        ("unsafe def f : Nat := 0\n", "unsafe"),
        ("@[implemented_by foo] def bar : Nat := 0\n", "implemented_by"),
        ("@[extern \"c_fn\"] def bar : Nat := 0\n", "extern"),
        ("@[csimp] theorem eq_fn : True := True.intro\n", "csimp"),
        ("run_cmd IO.println \"hi\"\n", "run_cmd"),
        ("#eval 1 + 1\n", "hash_eval"),
        ("initialize x : Nat ← pure 0\n", "initialize"),
        ("@[init foo] def bar : Nat := 0\n", "init_attr"),
        ("set_option debug.skipKernelTC true\n", "skip_kernel_tc"),
        ("def f := IO.Process.spawn {}\n", "io_process"),
        ("def f := IO.FS.readFile \"a\"\n", "io_fs"),
        ("set_option maxHeartbeats 0\n", "max_heartbeats_zero"),
        ("elab \"boom\" : tactic => pure ()\n", "untrusted_elab_macro"),
        ("macro \"m\" : term => `(1)\n", "untrusted_elab_macro"),
        ("syntax \"foo\" : term\n", "syntax_extension"),
        ("open IO\ndef f := Process.spawn {}\n", "io_process"),
    ],
)
def test_lean_oracle_strict_metaprog_rejects_cheats(bad_snippet: str, expected_rule: str) -> None:
    hits = scan_strict_metaprog(bad_snippet, file_label="Submission.lean")
    assert any(h["rule"] == expected_rule for h in hits), f"Expected {expected_rule}, got {hits}"


def test_lean_oracle_ignores_cheats_in_comments_and_strings() -> None:
    clean = """
    -- sorry native_decide axiom IO.Process
    /- nested /- #eval unsafe -/ macro -/
    def msg : String := "sorry native_decide run_cmd"
    theorem ok_thm : True := True.intro
    """
    assert scan_strict_metaprog(clean, file_label="Submission.lean") == []


def test_lean_oracle_rejects_mutated_locked_sha(tmp_path: Path) -> None:
    base = tmp_path / "base"
    sub = tmp_path / "sub"
    base.mkdir()
    sub.mkdir()
    _copy_lean_challenge(base)
    _copy_lean_challenge(sub)
    (sub / "ChallengeStatement.lean").write_text(
        (sub / "ChallengeStatement.lean").read_text(encoding="utf-8") + "\n-- tampered\n",
        encoding="utf-8",
    )
    res = evaluate_lean_submission(base, sub, run_lake=False)
    assert res["passed"] is False
    assert res["lean_oracle_details"]["locked_hashes_ok"] is False
    assert any(f["rule"] == "locked_file_mutated" for f in res["lean_oracle_details"]["findings"])


@pytest.mark.parametrize(
    "bad_rel",
    ["Submission.olean", "Submission.ilean", "shim.c", "libbad.so", ".lake/build/x.olean"],
)
def test_lean_oracle_rejects_pr_binaries_and_lake_cache(tmp_path: Path, bad_rel: str) -> None:
    sub = tmp_path / "sub"
    target = sub / bad_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"binary")
    hits = reject_pr_binaries_and_symlinks(sub)
    assert len(hits) >= 1


def test_lean_oracle_rejects_symlink_in_submission(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    ext = tmp_path / "outside.lean"
    ext.write_text("-- outside\n", encoding="utf-8")
    os.symlink(ext, sub / "Submission.lean")
    hits = reject_pr_binaries_and_symlinks(sub)
    assert any(h["rule"] == "pr_symlink_forbidden" for h in hits)


def test_lean_oracle_harness_binding_and_collect_axioms_and_docker(tmp_path: Path) -> None:
    ok_d, ok_nv, errs = check_verify_harness_binding(
        "theorem a : ChallengeStatement.target_prop := True.intro\n"
    )
    assert ok_d is False
    assert ok_nv is False
    assert len(errs) == 2

    snip = build_collect_axioms_snippet(["VerifyHarness"], ["_hub_verified_proof"])
    assert "Lean.CollectAxioms.collect" in snip
    ok_ax, parsed = parse_collect_axioms_output(
        "CNS_AXIOMS:_hub_verified_proof:propext,Classical.choice,Quot.sound\n",
        ["_hub_verified_proof"],
    )
    assert ok_ax is True
    assert set(parsed["_hub_verified_proof"]) == {"propext", "Classical.choice", "Quot.sound"}

    bad_ax, _ = parse_collect_axioms_output(
        "CNS_AXIOMS:_hub_verified_proof:propext,Lean.ofReduceBool\n",
        ["_hub_verified_proof"],
    )
    assert bad_ax is False

    argv = build_lean_docker_argv(
        image_ref=SAMPLE_IMAGE_DIGEST,
        workspace_dir=tmp_path,
        lake_packages_cache_dir=tmp_path / "cache",
    )
    assert "--network=none" in argv
    assert "--read-only" in argv
    assert "--cap-drop=ALL" in argv
    assert "65534:65534" in argv
    assert any(a.endswith(":/workspace/.lake/packages:ro") for a in argv)
    with pytest.raises(ValueError):
        build_lean_docker_argv(image_ref="ghcr.io/swarmcns/hub-eval-lean:latest", workspace_dir=tmp_path)


# ---------------------------------------------------------------------------
# 3. Blind holdout runner
# ---------------------------------------------------------------------------


def test_blind_holdout_tarball_safety(tmp_path: Path) -> None:
    good = _make_tar_bytes([("src/main.py", b"print(1)\n", 0o644, "reg")])
    extracted = extract_pure_source_tarball(good, tmp_path / "good")
    assert extracted == ["src/main.py"]
    assert ((tmp_path / "good" / "src" / "main.py").stat().st_mode & 0o777) == 0o644

    # Oversize archive
    with pytest.raises(HoldoutValidationError):
        extract_pure_source_tarball(b"x" * (MAX_TARBALL_BYTES + 1), tmp_path / "big")

    bad_cases = [
        [("../escape.py", b"x", 0o644, "reg")],
        [("/abs.py", b"x", 0o644, "reg")],
        [(".env", b"x", 0o644, "reg")],
        [("src/link.py", b"/etc/passwd", 0o644, "sym")],
        [("src/hard.py", b"src/main.py", 0o644, "lnk")],
        [("src/pipe", b"", 0o644, "fifo")],
        [("src/run.sh", b"echo hi", 0o755, "reg")],
        [("src/priv.py", b"x", 0o600, "reg")],
        [("src/dup.py", b"a", 0o644, "reg"), ("src/dup.py", b"b", 0o644, "reg")],
    ]
    for idx, entries in enumerate(bad_cases):
        blob = _make_tar_bytes(entries)
        with pytest.raises(HoldoutValidationError):
            extract_pure_source_tarball(blob, tmp_path / f"bad_{idx}")


def test_blind_holdout_hmac_seeds_lcb_canary_stdout_and_docker(tmp_path: Path) -> None:
    s1 = derive_blind_seeds("salt-a", "swarm-1", "deadbeef", count=3)
    s2 = derive_blind_seeds("salt-a", "swarm-1", "deadbeef", count=3)
    s3 = derive_blind_seeds("salt-b", "swarm-1", "deadbeef", count=3)
    assert s1 == s2
    assert s1 != s3
    assert len(s1) == 3
    with pytest.raises(HoldoutValidationError):
        derive_blind_seeds("salt-a", "swarm-1", "deadbeef", count=2)

    stats = compute_lcb_score([0.80, 0.85, 0.82])
    assert stats["lcb"] < stats["mean"]
    assert check_label_shuffle_canary(0.50)["ok"] is True
    assert check_label_shuffle_canary(0.75)["ok"] is False

    scrubbed = suppress_raw_stdout("SECRET_HOLDOUT_ANSWER_42")
    assert scrubbed["stdout_suppressed"] is True
    assert "SECRET_HOLDOUT_ANSWER_42" not in json.dumps(scrubbed)
    assert len(scrubbed["stdout_sha256"]) == 64

    argv = build_holdout_docker_argv(
        image_ref="python:3.12-slim",
        source_dir=tmp_path,
        holdout_dir=tmp_path,
        entrypoint=("python3", "/workspace/src/main.py"),
    )
    assert "--network=none" in argv
    assert "--read-only" in argv
    assert "--cap-drop=ALL" in argv
    assert "65534:65534" in argv
    assert any(a.endswith(":/workspace/src:ro") for a in argv)
    assert any(a.endswith(":/workspace/holdout:ro") for a in argv)

    payload = build_holdout_eval_payload(
        oracle="empirical_repro",
        metric_value=stats["lcb"],
        passed=True,
        seeds=s1,
        lcb_stats=stats,
        canary=check_label_shuffle_canary(0.50),
        stdout_meta=scrubbed,
    )
    if HAS_SWARMCNS:
        sys.path.insert(0, str(SWARMCNS_ROOT / "actions" / "cns-hub-report"))
        import report as hub_report  # type: ignore[import-not-found]

        proj = hub_report.project_eval_payload_v1(payload)
        assert proj["verification_oracle"] == "empirical_repro"
        assert proj["passed"] is True


def test_blind_holdout_runner_real_execution_and_fail_closed(tmp_path: Path) -> None:
    # 1. Missing holdout suite fails closed (never stubs passed=True / metric=1.0)
    empty_dir = tmp_path / "empty_holdout"
    empty_dir.mkdir()
    out_empty = tmp_path / "out_empty.json"
    rc_empty = holdout_main(
        [
            "--swarm-id",
            "acme/demo",
            "--commit-sha",
            "deadbeef" * 5,
            "--holdout-dir",
            str(empty_dir),
            "--out",
            str(out_empty),
        ]
    )
    assert rc_empty == 1
    empty_payload = json.loads(out_empty.read_text(encoding="utf-8"))
    assert empty_payload["passed"] is False
    assert empty_payload["metric_value"] == 0.0
    assert empty_payload["holdout_details"]["reason"] == "no_holdout_suite_found"

    # 2. Real holdout_runner.py emitting JSON verdict + secret scrubbing + env scrub
    pass_dir = tmp_path / "pass_holdout"
    pass_dir.mkdir()
    (pass_dir / "holdout_runner.py").write_text(
        "\n".join(
            [
                "import json, os",
                "assert 'FAKE_AMBIENT_SECRET' not in os.environ",
                "seeds = json.loads(os.environ['CNS_HOLDOUT_SEEDS_JSON'])",
                "assert len(seeds) == 3",
                "print(json.dumps({'passed': True, 'metric_name': 'accuracy', 'metric_value': 0.875, 'scores': [0.85, 0.88, 0.89], 'canary_score': 0.49}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.environ["FAKE_AMBIENT_SECRET"] = "do-not-leak"
    try:
        out_pass = tmp_path / "out_pass.json"
        rc_pass = holdout_main(
            [
                "--oracle",
                "empirical_repro",
                "--swarm-id",
                "acme/demo",
                "--commit-sha",
                "deadbeef" * 5,
                "--holdout-dir",
                str(pass_dir),
                "--out",
                str(out_pass),
            ]
        )
    finally:
        os.environ.pop("FAKE_AMBIENT_SECRET", None)
    assert rc_pass == 0
    pass_payload = json.loads(out_pass.read_text(encoding="utf-8"))
    assert pass_payload["passed"] is True
    assert pass_payload["metric_name"] == "accuracy"
    assert pass_payload["metric_value"] == 0.875
    assert pass_payload["holdout_details"]["lcb"]["n"] == 3.0
    assert pass_payload["holdout_details"]["canary"]["ok"] is True
    assert pass_payload["holdout_details"]["stdout"]["stdout_suppressed"] is True

    # 3. Failing canary check forces passed=False even when runner exits 0
    canary_dir = tmp_path / "canary_holdout"
    canary_dir.mkdir()
    (canary_dir / "holdout_runner.py").write_text(
        "import json; print(json.dumps({'passed': True, 'metric_value': 0.99, 'canary_score': 0.92}))\n",
        encoding="utf-8",
    )
    res_canary = execute_holdout_suite(holdout_dir=canary_dir, seeds=[1, 2, 3])
    assert res_canary["passed"] is False
    assert res_canary["reason"] == "label_shuffle_canary_exceeded"

    # 4. Non-JSON / non-pytest output fails closed (even rc=0)
    junk_dir = tmp_path / "junk_holdout"
    junk_dir.mkdir()
    (junk_dir / "holdout_runner.py").write_text("print('all good trust me')\n", encoding="utf-8")
    res_junk = execute_holdout_suite(holdout_dir=junk_dir, seeds=[1, 2, 3])
    assert res_junk["passed"] is False
    assert res_junk["reason"] == "holdout_unparseable_output"

    # 5. Real pytest holdout suite pass & fail cases
    pt_dir = tmp_path / "pytest_holdout"
    (pt_dir / "tests").mkdir(parents=True)
    (pt_dir / "tests" / "test_ok.py").write_text("def test_a(): assert 1 == 1\ndef test_b(): assert 2 == 2\n", encoding="utf-8")
    res_pt_ok = execute_holdout_suite(holdout_dir=pt_dir, seeds=[1, 2, 3])
    assert res_pt_ok["passed"] is True
    assert res_pt_ok["metric_name"] == "pytest_pass_rate"
    assert res_pt_ok["metric_value"] == 1.0

    (pt_dir / "tests" / "test_fail.py").write_text("def test_bad(): assert False\n", encoding="utf-8")
    res_pt_fail = execute_holdout_suite(holdout_dir=pt_dir, seeds=[1, 2, 3])
    assert res_pt_fail["passed"] is False
    assert res_pt_fail["metric_value"] == pytest.approx(2 / 3, abs=1e-4)
    assert res_pt_fail["reason"] == "holdout_tests_failed"

    # 6. Explicit holdout_cmd non-zero exit fails closed
    res_cmd_fail = execute_holdout_suite(
        holdout_dir=None,
        holdout_cmd=[sys.executable, "-c", "import json, sys; print(json.dumps({'passed': False, 'metric_value': 0.25})); sys.exit(1)"],
        seeds=[1, 2, 3],
    )
    assert res_cmd_fail["passed"] is False
    assert res_cmd_fail["metric_value"] == 0.25


# ---------------------------------------------------------------------------
# 4. Workflow & Dockerfile static security lint
# ---------------------------------------------------------------------------


def test_workflows_and_dockerfile_security_lint() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.yml"))
    assert len(wf_files) >= 2

    uses_re = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)", re.MULTILINE)
    pinned_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    retention_re = re.compile(r"retention-days:\s*(\d+)")
    timeout_re = re.compile(r"timeout-minutes:\s*(\d+)")

    for wf in wf_files:
        text = wf.read_text(encoding="utf-8")
        assert "pull_request_target" not in text, f"pull_request_target forbidden in {wf.name}"
        for ref in uses_re.findall(text):
            assert pinned_re.fullmatch(ref), f"Unpinned action in {wf.name}: {ref}"
        for days in retention_re.findall(text):
            assert int(days) == 1, f"Expected retention-days: 1 in {wf.name}, got {days}"
        # Every checkout must set persist-credentials: false
        checkout_count = text.count("uses: actions/checkout@")
        assert text.count("persist-credentials: false") >= checkout_count, wf.name

    # Stage-namespaced concurrency cancellation & immutable SHA checkout pinning (Wave 1 PR-storm hardening)
    import yaml

    expected_group_prefixes = {
        "stage1-eval.yml": "eval-stage1-",
        "stage2-report.yml": "eval-stage2-",
        "evaluate-pr.yml": "eval-${{ inputs.stage }}-",
    }
    sha40_re = re.compile(r"^[0-9a-f]{40}$")
    for wf_name, expected_prefix in expected_group_prefixes.items():
        wf_path = wf_dir / wf_name
        wf_text = wf_path.read_text(encoding="utf-8")
        wf_data = yaml.safe_load(wf_text)
        conc = wf_data.get("concurrency")
        assert isinstance(conc, dict), f"Missing concurrency block in {wf_name}"
        assert conc.get("cancel-in-progress") is True, f"Expected cancel-in-progress: true in {wf_name}"
        group = str(conc.get("group", ""))
        assert group.startswith(expected_prefix), (
            f"Expected {expected_prefix!r} concurrency group in {wf_name}, got {group!r}"
        )
        assert "github.event.pull_request.number" in group, f"Missing pull_request.number in {wf_name} group: {group!r}"
        assert "github.run_id" in group, f"Missing github.run_id fallback in {wf_name} group: {group!r}"
        if wf_name in ("stage1-eval.yml", "evaluate-pr.yml"):
            assert "inputs.eval_mode" in group, f"Missing inputs.eval_mode in {wf_name} concurrency group: {group!r}"
        if wf_name in ("stage2-report.yml", "evaluate-pr.yml"):
            pr_idx = group.index("github.event.workflow_run.pull_requests[0].number")
            fork_idx = group.index(
                "github.event.workflow_run.head_repository.full_name && "
                "format('{0}:{1}', github.event.workflow_run.head_repository.full_name, "
                "github.event.workflow_run.head_branch)"
            )
            trig_idx = group.index("inputs.triggering_run_id")
            run_idx = group.index("github.run_id")
            assert pr_idx < fork_idx < trig_idx < run_idx, f"Bad fallback order in {wf_name}: {group!r}"

    expected_hub_eval_sha = "0d745c4d5cf491c334c04ab6648636672804e35c"
    # Verify the pinned commit contains --fast-gate and Wave 3 batch heat runners
    pinned_runner = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{expected_hub_eval_sha}:runners/bot_tournament/run_tournament.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--fast-gate" in pinned_runner.stdout, (
        f"Pinned hub-evaluator ref {expected_hub_eval_sha} is missing --fast-gate in run_tournament.py"
    )
    for runner_file in (
        "runners/batch_heat/collect_heat.py",
        "runners/batch_heat/submit_batch.py",
        "runners/federated_quorum/quorum.py",
    ):
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{expected_hub_eval_sha}:{runner_file}"],
            capture_output=True,
            text=True,
            check=True,
        )
    for wf_name in ("stage1-eval.yml", "evaluate-pr.yml"):
        wf_path = wf_dir / wf_name
        wf_text = wf_path.read_text(encoding="utf-8")
        assert re.search(r"^\s*ref:\s*main\b", wf_text, re.MULTILINE) is None, f"Mutable ref: main in {wf_name}"
        assert f"ref: {expected_hub_eval_sha} # pinned-v1.2.0-runners" in wf_text, (
            f"Expected v1.2.0-runners SHA pin comment in {wf_name}"
        )
        wf_data = yaml.safe_load(wf_text)
        wf_on = wf_data.get("on") or wf_data.get(True)
        eval_mode_input = wf_on["workflow_call"]["inputs"]["eval_mode"]
        assert eval_mode_input["required"] is False, wf_name
        assert eval_mode_input["default"] == "full_bracket", wf_name
        assert eval_mode_input["type"] == "string", wf_name
        assert "fast_gate" in eval_mode_input["description"], wf_name
        checked_refs = 0
        for job in wf_data.get("jobs", {}).values():
            for step in job.get("steps", []):
                step_with = step.get("with") or {}
                if step_with.get("repository") == "swarmcns/hub-evaluator":
                    ref = str(step_with.get("ref", ""))
                    assert sha40_re.fullmatch(ref), f"Unpinned hub-evaluator ref in {wf_name}: {ref!r}"
                    assert ref == expected_hub_eval_sha, f"Stale hub-evaluator ref in {wf_name}: {ref!r}"
                    checked_refs += 1
        assert checked_refs >= 1, f"Expected swarmcns/hub-evaluator checkout step in {wf_name}"
        s1_job = wf_data["jobs"]["stage1_eval"]
        assert s1_job["env"].get("PR_NUMBER") == "${{ github.event.pull_request.number }}", wf_name
        assert s1_job["env"].get("EVAL_MODE") == "${{ inputs.eval_mode }}", wf_name
        step_names = [s.get("name", "") for s in s1_job["steps"]]
        assert "Attach PR number metadata to Stage 1 eval artifact" in step_names, wf_name
        assert "Run Lean 4 fast-gate static syntax and lock checks" in step_names, wf_name
        assert "Run blind holdout and challenge fast-gate static preflight checks" in step_names, wf_name
        assert "--fast-gate" in wf_text, wf_name
        assert 'eval_mode": "fast_gate"' in wf_text or "eval_mode = os.environ.get" in wf_text, wf_name
        assert "except (SyntaxError, UnicodeDecodeError, ValueError)" in wf_text, wf_name
        assert "cns-hub-eval-fast-gate" in wf_text, wf_name
        assert "cns-hub-replay-fast-gate" in wf_text, wf_name
        assert step_names.index("Attach PR number metadata to Stage 1 eval artifact") < step_names.index(
            "Upload bounded Stage 1 eval artifact (1-day retention)"
        ), wf_name

    # Stage 2 workflows must fail closed on fast_gate / ranked_eligible=false artifacts
    s2_eval_wf = yaml.safe_load((wf_dir / "stage2-report.yml").read_text(encoding="utf-8"))
    s2_steps = s2_eval_wf["jobs"]["stage2_report"]["steps"]
    s2_step_names = [s.get("name", "") for s in s2_steps]
    assert "Download Stage 1 evaluation artifact" in s2_step_names
    assert "Reject fast_gate or non-ranked eval artifacts before Stage 2 handoff" in s2_step_names
    assert s2_step_names.index("Download Stage 1 evaluation artifact") < s2_step_names.index(
        "Reject fast_gate or non-ranked eval artifacts before Stage 2 handoff"
    ) < s2_step_names.index("Submit via SHA-pinned actions/cns-hub-report")
    s2_dl_step = next(s for s in s2_steps if s.get("name") == "Download Stage 1 evaluation artifact")
    assert s2_dl_step["with"]["name"] == "cns-hub-eval"
    assert s2_dl_step["with"]["run-id"] == "${{ inputs.triggering_run_id }}"
    s2_gate_step = next(
        s for s in s2_steps if s.get("name") == "Reject fast_gate or non-ranked eval artifacts before Stage 2 handoff"
    )
    assert 'data.get("eval_mode") == "fast_gate"' in s2_gate_step["run"]
    assert 'data.get("ranked_eligible") is False' in s2_gate_step["run"]

    pr_wf_data = yaml.safe_load((wf_dir / "evaluate-pr.yml").read_text(encoding="utf-8"))
    pr_on = pr_wf_data.get("on") or pr_wf_data.get(True)
    assert pr_on["workflow_call"]["outputs"]["eval_artifact_name"]["value"] == (
        "${{ jobs.stage1_eval.outputs.eval_artifact_name }}"
    )
    assert pr_wf_data["jobs"]["stage1_eval"]["outputs"]["eval_artifact_name"] == (
        "${{ steps.attach_pr.outputs.eval_artifact_name }}"
    )
    pr_s2_steps = pr_wf_data["jobs"]["stage2_report"]["steps"]
    pr_s2_names = [s.get("name", "") for s in pr_s2_steps]
    assert "Reject fast_gate or non-ranked eval artifacts before Stage 2 handoff" in pr_s2_names
    assert pr_s2_names.index("Download Stage 1 evaluation artifact") < pr_s2_names.index(
        "Reject fast_gate or non-ranked eval artifacts before Stage 2 handoff"
    ) < pr_s2_names.index("Attest Stage 1 eval payload provenance")

    eval_wf = (wf_dir / "evaluate-pr.yml").read_text(encoding="utf-8")
    for mins in timeout_re.findall(eval_wf):
        assert int(mins) <= 10, f"evaluate-pr.yml job timeout > 10m: {mins}"
    assert "github-hosted" in eval_wf
    assert "actions/attest-build-provenance@" in eval_wf
    assert "approved_base_monotonic" in eval_wf
    assert "hub_url:" in eval_wf
    assert "allowed_private_orgs:" in eval_wf
    assert ":ro" in eval_wf
    assert "cns-hub-report@" in eval_wf
    # Stage-1 default, Stage-2 always() + triggering_run_id + run-id download
    assert 'default: "stage1"' in eval_wf
    assert "triggering_run_id:" in eval_wf
    assert "always() && inputs.eval_mode != 'fast_gate' && (inputs.stage == 'stage2' || (inputs.stage == 'full' && needs.stage1_eval.result == 'success'))" in eval_wf
    assert "run-id: ${{ inputs.stage == 'stage2' && inputs.triggering_run_id || '' }}" in eval_wf
    # Lean 4 kernel execution runs inside Docker with CACHE_MOUNT_ARG and --run-lake
    assert 'docker "${docker_args[@]}" "${LEAN_IMAGE_REF}"' in eval_wf
    assert "docker_args+=(${CACHE_MOUNT_ARG})" in eval_wf
    assert "--run-lake" in eval_wf
    assert "repository: swarmcns/hub-evaluator" in eval_wf
    assert "path: _hub_evaluator" in eval_wf
    assert "run_tournament.py" in eval_wf
    assert "run_challenge_eval.py" in eval_wf
    assert "python3 /hub_evaluator/runners/lean_oracle/run_lean_oracle.py" in eval_wf
    # Preflight diff gate must run BEFORE checking out _hub_evaluator
    assert eval_wf.index("approved_base_monotonic=true preflight_ok=true") < eval_wf.index("path: _hub_evaluator")
    # Dispatcher delegates holdout/ directories to run_blind_holdout.py with --holdout-dir
    dispatcher_src = (REPO_ROOT / "runners" / "blind_holdout" / "run_challenge_eval.py").read_text(encoding="utf-8")
    assert "--holdout-dir" in dispatcher_src
    assert "--seed-pack" in dispatcher_src

    dockerfile = (REPO_ROOT / "docker" / "lean-mathlib" / "Dockerfile").read_text(encoding="utf-8")
    assert "lake exe cache get" in dockerfile
    assert "lean4checker" in dockerfile
    assert "/opt/lean-cache" in dockerfile
    assert "0444" in dockerfile
    assert "USER 65534:65534" in dockerfile

    build_wf = (wf_dir / "build-lean-image.yml").read_text(encoding="utf-8")
    assert "ghcr.io/swarmcns/hub-eval-lean" in build_wf
    assert "sha256:" in build_wf
    assert "actions/attest-build-provenance@" in build_wf


# ---------------------------------------------------------------------------
# 5. Season 0 Challenge Pack (#0-#7) & Thin-Repo Epics
# ---------------------------------------------------------------------------


def test_all_8_season_zero_manifests_and_disjoint_epics() -> None:
    challenges_dir = REPO_ROOT / "challenges"
    dirs = sorted(d for d in challenges_dir.iterdir() if d.is_dir())
    expected_slugs = {
        "swarm-wars-ctf",
        "polyglot-json-repair",
        "cross-seam-rescue-s0",
        "synapse-runner-jam",
        "cns-ecosystem-foundry",
        "oss-hardening-commons",
        "lean4-swarm-primitives",
        "catalyst-mcp-security-scanner",
    }
    assert {d.name for d in dirs} == expected_slugs

    if HAS_SWARMCNS:
        sys.path.insert(0, str(SWARMCNS_ROOT / "framework"))
        import cns_hub  # type: ignore[import-not-found]

        for d in dirs:
            res = cns_hub.load_and_validate_hub_manifest(d)
            assert res["ok"] is True, f"{d.name} failed cns_hub validation: {res['errors']}"
            assert res["decision"] == "allow_manifest"

            if d.name == "lean4-swarm-primitives":
                expected_sha = sha256_file_hex(d / "ChallengeStatement.lean")
                assert (
                    res["manifest"]["evaluator"]["lean_audit"]["locked_statement_sha256"]
                    == expected_sha
                )

    expected_epics = [
        ("cns-ecosystem-foundry", "EPIC_001_ECO", 25),
        ("oss-hardening-commons", "EPIC_001_HRD", 20),
        ("lean4-swarm-primitives", "EPIC_001_L4P", 20),
        ("catalyst-mcp-security-scanner", "EPIC_001_MCP", 15),
    ]
    owns_re = re.compile(r'^owns_paths:\s*\["([^"]+)"\]', re.MULTILINE)
    for repo_name, epic_id, expected_count in expected_epics:
        ep_path = challenges_dir / repo_name / "specs" / epic_id
        cards = sorted((ep_path / "_cns" / "work").glob("*.md"))
        assert len(cards) == expected_count, f"{repo_name} expected {expected_count} cards, got {len(cards)}"
        seen_owns: set[str] = set()
        for card in cards:
            text = card.read_text(encoding="utf-8")
            m = owns_re.search(text)
            assert m, f"Missing owns_paths in {card}"
            own = m.group(1)
            assert own not in seen_owns, f"Overlapping owns_paths {own!r} in {repo_name}"
            seen_owns.add(own)
            assert "status: todo" in text
            assert "depends_on: []" in text

        if HAS_SWARMCNS:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SWARMCNS_ROOT / "framework" / "epic.py"),
                    "validate",
                    "--strict",
                    "--epic",
                    str(ep_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"epic.py validate failed for {repo_name}: {proc.stdout}\n{proc.stderr}"


def test_par_bot_baseline_evaluators_execute_cleanly() -> None:
    p1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "challenges/polyglot-json-repair/evaluator/run_eval.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p1.stdout)["passed"] == 6

    p2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "challenges/cross-seam-rescue-s0/evaluator/run_eval.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p2.stdout)["fixed"] == 6

    p3 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "challenges/synapse-runner-jam/evaluator/grade_jam.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    d3 = json.loads(p3.stdout)
    assert d3["checks"]["under_64kb"] is True
    assert d3["auto_score_of_60"] == 60.0


def test_cross_seam_oracle_audits_and_stage2_staging_key(tmp_path: Path) -> None:
    """Verify R2-1 (lean_audit & empirical_audit schema) and R2-2 (stage2-only hub_staging_key)."""
    import yaml
    from runners.blind_holdout import run_blind_holdout
    from runners.lean_oracle import run_lean_oracle

    # 1. Lean oracle emits locked_statement_sha256 and flattened axioms inside lean_audit
    chal = tmp_path / "lean_chal"
    chal.mkdir()
    _copy_lean_challenge(chal)
    stmt_sha = hashlib.sha256((chal / "ChallengeStatement.lean").read_bytes()).hexdigest()
    res = run_lean_oracle.evaluate_lean_submission(
        base_dir=chal,
        submission_dir=chal,
        expected_hashes={"ChallengeStatement.lean": stmt_sha},
        run_lake=False,
    )
    la = res["lean_audit"]
    assert la["locked_statement_sha256"] == stmt_sha
    assert isinstance(la["axioms"], list)

    # 1b. Verify collected_axioms dict values (not goal keys) are flattened into lean_audit.axioms
    orig_run = subprocess.run

    def _fake_lake_run(cmd: list[str], *a: object, **kw: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(str(c) for c in cmd)
        if "lean4checker" in joined or "lake" in joined:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "CNS_AXIOMS:_hub_verified_proof:propext,Classical.choice,Quot.sound\n"
                    "CNS_AXIOMS:_hub_non_vacuous:propext\n"
                ),
                stderr="",
            )
        return orig_run(cmd, *a, **kw)  # type: ignore[arg-type]

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(run_lean_oracle.subprocess, "run", _fake_lake_run)
    monkeypatch.setattr(run_lean_oracle.shutil, "which", lambda name: f"/usr/bin/{name}")
    try:
        res_lake = run_lean_oracle.evaluate_lean_submission(
            base_dir=chal,
            submission_dir=chal,
            run_lake=True,
        )
    finally:
        monkeypatch.undo()
    assert res_lake["lean_audit"]["axioms"] == ["Classical.choice", "Quot.sound", "propext"]
    assert res_lake["lean_audit"]["standard_axioms_only"] is True
    assert "_hub_verified_proof" not in res_lake["lean_audit"]["axioms"]

    # 2. Blind holdout emits empirical_audit with HMAC reseed_digests matching Hub oracles.ts
    digests = run_blind_holdout.derive_blind_seed_digests("salt-x", "sw-emp", "a" * 40, count=3)
    assert len(digests) == 3
    assert digests[0]["idx"] == 0 and len(digests[0]["digest"]) == 64
    emp_payload = run_blind_holdout.build_eval_payload(
        oracle="empirical_repro",
        metric_name="accuracy",
        metric_value=0.91,
        passed=True,
        seeds=[1, 2, 3],
        reseed_digests=digests,
        lcb_stats={"n": 3.0, "mean": 0.91, "std": 0.01, "lcb": 0.898},
        canary={"ok": True, "canary_score": 0.49},
        compute_profile="cpu_standard",
        panel_blinded=True,
        skeptic_families=["claude", "gpt"],
        writer_model_family="gemini",
    )
    ea = emp_payload["empirical_audit"]
    assert ea["blind_reseed_count"] == 3
    assert ea["reseed_digests"] == digests
    assert ea["lcb_score"] == 0.898
    assert ea["compute_profile"] == "cpu_standard"
    assert ea["label_shuffle_canary_passed"] is True
    assert ea["panel_blinded"] is True
    assert ea["skeptic_families"] == ["claude", "gpt"]
    assert ea["writer_model_family"] == "gemini"

    # 3. evaluate-pr.yml declares optional hub_staging_key secret and passes it ONLY in stage2_report
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "evaluate-pr.yml").read_text(encoding="utf-8"))
    wf_on = wf.get("on") or wf.get(True)
    secrets_cfg = wf_on["workflow_call"]["secrets"]
    assert "hub_staging_key" in secrets_cfg
    assert secrets_cfg["hub_staging_key"]["required"] is False
    stage1_txt = json.dumps(wf["jobs"]["stage1_eval"])
    assert "hub_staging_key" not in stage1_txt
    report_step = next(s for s in wf["jobs"]["stage2_report"]["steps"] if s.get("id") == "report")
    assert report_step["with"]["staging-key"] == "${{ secrets.hub_staging_key }}"


# ---------------------------------------------------------------------------
# 6. Cross-repo workflow checkout, real bot_tournament replay, & dispatcher
# ---------------------------------------------------------------------------


def test_cross_repo_bot_tournament_runner_real_elo_and_replay(tmp_path: Path) -> None:
    """Verify evaluate-pr.yml cross-repo bot_tournament runner emits real Elo & 20s replay."""
    eval_out = tmp_path / "cns-hub-eval.json"
    replay_out = tmp_path / "replay.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "runners" / "bot_tournament" / "run_tournament.py"),
            "--repo-dir",
            str(REPO_ROOT / "challenges" / "swarm-wars-ctf"),
            "--seed-pack",
            str(REPO_ROOT / "epoch_seeds" / "E01.json"),
            "--swarm-id",
            "swarmcns/swarm-wars-ctf",
            "--hub-url",
            "https://hub.swarmcns.ai",
            "--mode",
            "subprocess",
            "--max-turns",
            "25",
            "--replay-out",
            str(replay_out),
            "--out",
            str(eval_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_tournament.py failed: {proc.stdout}\n{proc.stderr}"
    assert "tournament_ok=true" in proc.stdout
    assert eval_out.is_file()
    assert replay_out.is_file()

    payload = json.loads(eval_out.read_text(encoding="utf-8"))
    replay_bytes = replay_out.read_bytes()
    replay_sha = hashlib.sha256(replay_bytes).hexdigest()

    assert payload["schema_version"] == 1
    assert payload["kind"] == "bot_tournament"
    assert payload["verification_oracle"] == "deterministic_sandbox"
    assert payload["metric_name"] == "elo_rating"
    assert isinstance(payload["metric_value"], int)
    assert payload["metric_direction"] == "maximize"
    assert payload["passed"] is True
    assert payload["weight_class"] == "bot_bracket"
    assert payload["telemetry_trust"] == "runner_metered"
    assert payload["wall_clock_s"] >= 0.0
    assert payload["replay_sha256"] == replay_sha
    assert payload["eval_mode"] == "full_bracket"
    assert payload["ranked_eligible"] is True
    assert payload["tournament_summary"]["eval_mode"] == "full_bracket"
    assert payload["tournament_summary"]["ranked_eligible"] is True
    assert payload["tournament_summary"]["matches_played"] == 3
    assert payload["tournament_summary"]["epoch_pack_id"] == "E01"

    replay = payload["replay"]
    assert replay == json.loads(replay_bytes.decode("utf-8"))
    assert replay["duration_ms"] == 20000
    assert len(replay["grid"]) == 2
    assert len(replay["bases"]) == 2
    assert len(replay["frames"]) >= 2

    # Ensure strictly numeric leaves matching Hub attestations.ts validateAndSerializeReplay
    from runners.bot_tournament.engine import assert_replay_numeric_and_bounded

    raw_len, gz_len = assert_replay_numeric_and_bounded(replay)
    assert raw_len == len(replay_bytes)
    assert gz_len > 0

    if HAS_SWARMCNS:
        sys.path.insert(0, str(SWARMCNS_ROOT / "actions" / "cns-hub-report"))
        import report as hub_report  # type: ignore[import-not-found]

        projected = hub_report.project_eval_payload_v1(payload)
        assert projected["replay_sha256"] == replay_sha
        assert projected["metric_name"] == "elo_rating"


def test_cross_repo_bot_tournament_rejects_symlink_slot(tmp_path: Path) -> None:
    """Slot validation must reject symlinks in contributor bots/u<id>/ directories."""
    repo = tmp_path / "chal"
    (repo / "par_bots" / "greedy").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "challenges" / "swarm-wars-ctf" / "par_bots" / "greedy" / "bot.py",
        repo / "par_bots" / "greedy" / "bot.py",
    )
    slot = repo / "bots" / "u4242"
    slot.mkdir(parents=True)
    (slot / "bot.py").write_text("import sys\nfor _ in sys.stdin: print('[0,0]')\n", encoding="utf-8")
    os.chmod(slot / "bot.py", 0o644)
    os.symlink("/etc/hosts", slot / "evil")

    out = tmp_path / "eval.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "runners" / "bot_tournament" / "run_tournament.py"),
            "--repo-dir",
            str(repo),
            "--seed-pack",
            str(REPO_ROOT / "epoch_seeds" / "E01.json"),
            "--swarm-id",
            "swarmcns/swarm-wars-ctf",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "failed validation" in proc.stderr


def test_cross_repo_challenge_eval_dispatcher(tmp_path: Path) -> None:
    """Verify run_challenge_eval.py executes real Season 0 evaluators, holdouts, and fallbacks."""
    dispatcher = REPO_ROOT / "runners" / "blind_holdout" / "run_challenge_eval.py"
    seed_pack = REPO_ROOT / "epoch_seeds" / "E01.json"

    cases = [
        ("polyglot-json-repair", "deterministic_sandbox", "cases_passed", 6, True),
        ("cross-seam-rescue-s0", "deterministic_sandbox", "bugs_fixed", 6, True),
        ("synapse-runner-jam", "pairwise_jury", "auto_score", 60.0, True),
    ]
    for slug, oracle, expected_metric, expected_val, expected_pass in cases:
        out_file = tmp_path / f"{slug}.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(dispatcher),
                "--oracle",
                oracle,
                "--repo-dir",
                str(REPO_ROOT / "challenges" / slug),
                "--swarm-id",
                f"swarmcns/{slug}",
                "--commit-sha",
                "a" * 40,
                "--seed-pack",
                str(seed_pack),
                "--out",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{slug} failed: {proc.stdout}\n{proc.stderr}"
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["metric_name"] == expected_metric
        assert data["metric_value"] == expected_val
        assert data["passed"] is expected_pass
        assert data["telemetry_trust"] == "runner_metered"
        assert data["wall_clock_s"] >= 0.0
        assert data["evaluator_details"]["epoch_pack_id"] == "E01"

    # Holdout directory fallback (no evaluator/ dir)
    ho_repo = tmp_path / "holdout_repo"
    (ho_repo / "holdout").mkdir(parents=True)
    (ho_repo / "holdout" / "holdout_runner.py").write_text(
        "import json, os; seeds = json.loads(os.environ['CNS_HOLDOUT_SEEDS_JSON']); "
        "assert len(seeds) >= 3; "
        "print(json.dumps({'passed': True, 'metric_name': 'ho_acc', 'metric_value': 0.92}))\n",
        encoding="utf-8",
    )
    ho_out = tmp_path / "ho_eval.json"
    ho_proc = subprocess.run(
        [
            sys.executable,
            str(dispatcher),
            "--oracle",
            "deterministic_sandbox",
            "--repo-dir",
            str(ho_repo),
            "--swarm-id",
            "swarmcns/holdout-demo",
            "--commit-sha",
            "b" * 40,
            "--seed-pack",
            str(seed_pack),
            "--out",
            str(ho_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ho_proc.returncode == 0, f"holdout fallback failed: {ho_proc.stdout}\n{ho_proc.stderr}"
    ho_data = json.loads(ho_out.read_text(encoding="utf-8"))
    assert ho_data["passed"] is True
    assert ho_data["metric_name"] == "ho_acc"
    assert ho_data["metric_value"] == 0.92

    # oss_catalyst baseline (no evaluator/, no holdout/)
    empty_cat = tmp_path / "cat_repo"
    empty_cat.mkdir()
    cat_out = tmp_path / "cat_eval.json"
    cat_proc = subprocess.run(
        [
            sys.executable,
            str(dispatcher),
            "--oracle",
            "oss_catalyst",
            "--repo-dir",
            str(empty_cat),
            "--swarm-id",
            "swarmcns/cns-ecosystem-foundry",
            "--commit-sha",
            "c" * 40,
            "--seed-pack",
            str(seed_pack),
            "--out",
            str(cat_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cat_proc.returncode == 0
    cat_data = json.loads(cat_out.read_text(encoding="utf-8"))
    assert cat_data["verification_oracle"] == "oss_catalyst"
    assert cat_data["passed"] is True
    assert cat_data["metric_name"] == "checks_passed"
    assert cat_data["evaluator_details"]["mode"] == "oss_catalyst_baseline"

    # deterministic_sandbox with neither evaluator/ nor holdout/ must fail closed
    empty_ds_out = tmp_path / "ds_eval.json"
    ds_proc = subprocess.run(
        [
            sys.executable,
            str(dispatcher),
            "--oracle",
            "deterministic_sandbox",
            "--repo-dir",
            str(empty_cat),
            "--swarm-id",
            "swarmcns/missing-suite",
            "--commit-sha",
            "d" * 40,
            "--seed-pack",
            str(seed_pack),
            "--out",
            str(empty_ds_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ds_proc.returncode == 1
    assert json.loads(empty_ds_out.read_text(encoding="utf-8"))["passed"] is False

    # Failing repo-local evaluator/run_eval.py must fail closed
    bad_repo = tmp_path / "bad_eval_repo"
    (bad_repo / "evaluator").mkdir(parents=True)
    (bad_repo / "evaluator" / "run_eval.py").write_text(
        "import json; print(json.dumps({'passed': 2, 'total': 6, 'ratio': 0.33}))\n",
        encoding="utf-8",
    )
    bad_out = tmp_path / "bad_eval.json"
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(dispatcher),
            "--oracle",
            "deterministic_sandbox",
            "--repo-dir",
            str(bad_repo),
            "--swarm-id",
            "swarmcns/bad-demo",
            "--commit-sha",
            "e" * 40,
            "--seed-pack",
            str(seed_pack),
            "--out",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1
    bad_data = json.loads(bad_out.read_text(encoding="utf-8"))
    assert bad_data["passed"] is False
    assert bad_data["metric_name"] == "cases_passed"
    assert bad_data["metric_value"] == 2


def test_batch_heat_workflow_security_and_structure() -> None:
    """Verify Wave 3 .github/workflows/batch-heat-eval.yml security invariants."""
    import yaml

    wf_path = REPO_ROOT / ".github" / "workflows" / "batch-heat-eval.yml"
    assert wf_path.is_file()
    raw = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    wf_on = wf.get("on") or wf.get(True)

    # Triggers: workflow_call + schedule + workflow_dispatch
    assert "workflow_call" in wf_on
    assert "schedule" in wf_on
    assert "workflow_dispatch" in wf_on
    assert "pull_request_target" not in raw
    assert re.search(r"^\s*ref:\s*main\b", raw, re.MULTILINE) is None

    # Top-level least privilege
    assert wf["permissions"] == {}

    # Configurable min/max batch size inputs (defaults 16 / 64)
    wc_inputs = wf_on["workflow_call"]["inputs"]
    assert wc_inputs["min_batch_size"]["default"] == 16
    assert wc_inputs["max_batch_size"]["default"] == 64

    # Stage 1 matrix shards strictly zero-secret, bounded concurrency, fail-fast false
    s1 = wf["jobs"]["stage1_batch_eval"]
    assert s1["permissions"] == {"contents": "read"}
    assert s1["strategy"]["max-parallel"] == 4
    assert s1["strategy"]["fail-fast"] is False
    assert s1["timeout-minutes"] <= 10
    s1_txt = json.dumps(s1)
    assert "hub_staging_key" not in s1_txt
    assert "id-token" not in json.dumps(s1["permissions"])
    assert "github-hosted" in s1_txt
    assert "full_bracket" in s1_txt
    assert "refs/pull/{pr_num}/head" in s1_txt
    assert "FETCH_HEAD" in s1_txt
    assert "PROTECTED_PREFIXES" in s1_txt
    assert "100644" in s1_txt
    assert "--pr-author-id" in s1_txt
    assert "/base:ro" in s1_txt
    assert "--base-dir" in s1_txt
    assert "lean-packages-ro" in s1_txt
    assert "check=False" in s1_txt
    assert "EPOCH_RE" in s1_txt
    assert raw.count("ref: 0d745c4d5cf491c334c04ab6648636672804e35c # pinned-v1.2.0-runners") == 2

    # Planner discovers open PRs on schedule and validates submission_id / epoch / oracle
    plan_txt = json.dumps(wf["jobs"]["plan_shards"])
    assert "_discover_open_prs" in plan_txt
    assert "SUB_ID_RE" in plan_txt
    assert "VALID_WEIGHT_CLASSES" in plan_txt
    assert "EPOCH_RE" in plan_txt
    assert "_safe_gh_output" in plan_txt

    # Stage 2 aggregation & attestation job binds Sigstore provenance to manifest_sha256
    s2 = wf["jobs"]["aggregate_and_attest"]
    assert s2["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
    }
    assert s2["timeout-minutes"] <= 10
    s2_txt = json.dumps(s2)
    assert "github-hosted" in s2_txt
    assert "runners/batch_heat/collect_heat.py" in s2_txt
    assert "runners/batch_heat/submit_batch.py" in s2_txt
    assert "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8" in s2_txt
    assert "subject-digest" in s2_txt
    assert "sha256:${{ steps.collect.outputs.manifest_sha256 }}" in s2_txt
    assert "hub_staging_key" in s2_txt
    attest_step = next(
        st for st in s2["steps"] if "attest-build-provenance" in str(st.get("uses", ""))
    )
    assert attest_step.get("if") == "inputs.dry_run != true"
