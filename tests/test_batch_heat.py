# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for Tier-1 batched PR heat manifests & Merkle envelopes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runners.batch_heat import (  # noqa: E402
    BATCH_HEAT_KIND,
    LEAF_DOMAIN_PREFIX,
    MAX_HEAT_BATCH_SIZE,
    NODE_DOMAIN_PREFIX,
    SCHEMA_VERSION,
    BatchHeatEntry,
    BatchHeatError,
    build_batch_heat_envelope,
    canonical_json_bytes,
    compute_merkle_tree,
    hash_leaf,
    hash_node,
    verify_batch_heat_envelope,
    verify_merkle_proof,
)


def _sha1(seed: int) -> str:
    return hashlib.sha1(f"commit:{seed}".encode("ascii")).hexdigest()


def _sha256(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_entry(
    pr_number: int,
    *,
    commit_seed: int | None = None,
    submission_id: str | None = None,
    eval_mode: str = "full_bracket",
    passed: bool = True,
    metric_value: int | float = 1200,
    replay_sha256: str | None = None,
) -> dict[str, object]:
    cseed = pr_number if commit_seed is None else commit_seed
    return {
        "pr_number": pr_number,
        "commit_sha": _sha1(cseed),
        "author_github_id": 10000 + pr_number,
        "submission_id": submission_id or f"sub_pr{pr_number}",
        "eval_sha256": _sha256(f"eval:{pr_number}:{cseed}"),
        "metric_value": metric_value,
        "passed": passed,
        "weight_class": "bot_bracket",
        "eval_mode": eval_mode,
        "replay_sha256": replay_sha256,
    }


def test_deterministic_sorting_regardless_of_input_order() -> None:
    e1 = _make_entry(10, commit_seed=1, submission_id="sub_a")
    e2 = _make_entry(2, commit_seed=2, submission_id="sub_b")
    e3 = _make_entry(2, commit_seed=3, submission_id="sub_c")
    e4 = _make_entry(5, commit_seed=4, replay_sha256=_sha256("replay:5"))

    env_a = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-2026-01",
        epoch_pack_id="E01",
        entries=[e1, e2, e3, e4],
    )
    env_b = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-2026-01",
        epoch_pack_id="E01",
        entries=[e4, e3, e1, e2],
    )

    assert env_a == env_b
    assert env_a["schema_version"] == SCHEMA_VERSION
    assert env_a["kind"] == BATCH_HEAT_KIND
    assert env_a["entry_count"] == 4
    expected_order = sorted(
        [(e["pr_number"], e["commit_sha"], e["submission_id"]) for e in (e1, e2, e3, e4)]
    )
    actual_order = [
        (e["pr_number"], e["commit_sha"], e["submission_id"]) for e in env_a["entries"]
    ]
    assert actual_order == expected_order

    ok, errs = verify_batch_heat_envelope(env_a)
    assert ok is True
    assert errs == []


@pytest.mark.parametrize("leaf_count", [1, 2, 3, 7, 64])
def test_merkle_envelope_and_proofs_for_multiple_batch_sizes(leaf_count: int) -> None:
    entries = [
        _make_entry(
            i + 1,
            metric_value=1000 + i * 1.5,
            eval_mode="full_bracket",
            replay_sha256=_sha256(f"rep:{i}") if i % 3 == 0 else None,
        )
        for i in range(leaf_count)
    ]
    env = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id=f"heat-n{leaf_count}",
        epoch_pack_id="E02",
        entries=entries,
    )
    assert env["entry_count"] == leaf_count
    assert len(env["proofs"]) == leaf_count
    ok, errs = verify_batch_heat_envelope(env)
    assert ok is True, errs

    for idx, proof_rec in enumerate(env["proofs"]):
        assert proof_rec["index"] == idx
        assert verify_merkle_proof(
            proof_rec["leaf_hash"],
            proof_rec["proof"],
            env["merkle_root"],
        )
        # Wrong root or wrong leaf must fail
        assert not verify_merkle_proof(proof_rec["leaf_hash"], proof_rec["proof"], _sha256("wrong"))
        assert not verify_merkle_proof(_sha256("forged"), proof_rec["proof"], env["merkle_root"])


def test_odd_node_promotion_prevents_duplicate_tail_collision() -> None:
    ha = hash_leaf(_make_entry(1))
    hb = hash_leaf(_make_entry(2))
    hc = hash_leaf(_make_entry(3))

    root_3, proofs_3 = compute_merkle_tree([ha, hb, hc])
    root_4, _ = compute_merkle_tree([ha, hb, hc, hc])
    assert root_3 != root_4
    assert root_3 == hash_node(hash_node(ha, hb), hc)
    assert root_4 == hash_node(hash_node(ha, hb), hash_node(hc, hc))
    assert len(proofs_3[2]) == 1
    assert verify_merkle_proof(hc, proofs_3[2], root_3)


def test_second_preimage_domain_separation() -> None:
    # A leaf whose canonical JSON happens to equal raw concatenated bytes still gets 0x00 vs 0x01 prefix
    left = _sha256("left")
    right = _sha256("right")
    node_digest = hash_node(left, right)
    assert node_digest == hashlib.sha256(
        NODE_DOMAIN_PREFIX + bytes.fromhex(left) + bytes.fromhex(right)
    ).hexdigest()

    entry = _make_entry(42)
    leaf_digest = hash_leaf(entry)
    assert leaf_digest == hashlib.sha256(
        LEAF_DOMAIN_PREFIX + canonical_json_bytes(entry)
    ).hexdigest()

    # Treating a raw node preimage directly as leaf payload cannot collide across domain prefixes
    raw_node_as_leaf = hashlib.sha256(
        LEAF_DOMAIN_PREFIX + bytes.fromhex(left) + bytes.fromhex(right)
    ).hexdigest()
    assert raw_node_as_leaf != node_digest

    # Proof verification rejects invalid step shapes and non-hex strings
    assert not verify_merkle_proof("not-hex", [], node_digest)
    assert not verify_merkle_proof(left, [{"position": "up", "hash": right}], node_digest)
    assert not verify_merkle_proof(left, [{"position": "right", "hash": "bad"}], node_digest)
    assert not verify_merkle_proof(left, [{"position": "right", "hash": right, "extra": 1}], node_digest)


def test_duplicate_and_batch_size_rejections() -> None:
    dup_a = _make_entry(7, commit_seed=99, submission_id="sub_1")
    dup_b = _make_entry(7, commit_seed=99, submission_id="sub_2")
    with pytest.raises(BatchHeatError, match="duplicate"):
        build_batch_heat_envelope(
            swarm_slug="swarmcns/demo",
            heat_id="h1",
            epoch_pack_id="E01",
            entries=[dup_a, dup_b],
        )

    # Duplicate submission_id rejected even across distinct PRs/commits
    dup_sub_a = _make_entry(11, commit_seed=11, submission_id="same_sub")
    dup_sub_b = _make_entry(12, commit_seed=12, submission_id="same_sub")
    with pytest.raises(BatchHeatError, match="duplicate submission_id"):
        build_batch_heat_envelope(
            swarm_slug="swarmcns/demo",
            heat_id="h1",
            epoch_pack_id="E01",
            entries=[dup_sub_a, dup_sub_b],
        )

    # fast_gate rejected in ranked batch_heat_attestation envelopes
    with pytest.raises(BatchHeatError, match="full_bracket"):
        build_batch_heat_envelope(
            swarm_slug="swarmcns/demo",
            heat_id="h1",
            epoch_pack_id="E01",
            entries=[_make_entry(13, eval_mode="fast_gate")],
        )

    # Invalid swarm_slug values (traversal '..', ':', extra slashes) rejected
    for bad_slug in ("../evil", "swarmcns/../evil", "swarmcns:demo", "a/b/c", "/leading"):
        with pytest.raises(BatchHeatError, match="swarm_slug"):
            build_batch_heat_envelope(
                swarm_slug=bad_slug,
                heat_id="h1",
                epoch_pack_id="E01",
                entries=[_make_entry(14)],
            )

    with pytest.raises(BatchHeatError, match="outside allowed bounds"):
        build_batch_heat_envelope(
            swarm_slug="swarmcns/demo",
            heat_id="h1",
            epoch_pack_id="E01",
            entries=[],
        )

    too_many = [_make_entry(i + 1) for i in range(MAX_HEAT_BATCH_SIZE + 1)]
    with pytest.raises(BatchHeatError, match="outside allowed bounds"):
        build_batch_heat_envelope(
            swarm_slug="swarmcns/demo",
            heat_id="h1",
            epoch_pack_id="E01",
            entries=too_many,
        )


def test_invalid_entry_schema_rejections() -> None:
    bad_mutations = [
        ("pr_number", 0),
        ("pr_number", True),
        ("commit_sha", "abc123"),
        ("author_github_id", -1),
        ("author_github_id", False),
        ("submission_id", "bad id with spaces"),
        ("eval_sha256", "not-a-sha256"),
        ("metric_value", True),
        ("metric_value", float("nan")),
        ("metric_value", float("inf")),
        ("passed", "yes"),
        ("weight_class", ""),
        ("eval_mode", "unranked_bogus"),
        ("replay_sha256", "deadbeef"),
    ]
    for field, bad_val in bad_mutations:
        entry = _make_entry(1)
        entry[field] = bad_val
        with pytest.raises(BatchHeatError):
            BatchHeatEntry.from_mapping(entry)

    # Unexpected and missing keys rejected
    extra = _make_entry(1)
    extra["unexpected"] = 123
    with pytest.raises(BatchHeatError, match="unexpected keys"):
        BatchHeatEntry.from_mapping(extra)

    missing = _make_entry(1)
    del missing["eval_sha256"]
    with pytest.raises(BatchHeatError, match="missing required keys"):
        BatchHeatEntry.from_mapping(missing)


def test_tamper_detection_in_verify_batch_heat_envelope() -> None:
    env = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-tamper",
        epoch_pack_id="E03",
        entries=[_make_entry(1), _make_entry(2), _make_entry(3)],
    )

    # 1. Tamper metric_value
    t1 = json.loads(json.dumps(env))
    t1["entries"][0]["metric_value"] = 9999
    ok, errs = verify_batch_heat_envelope(t1)
    assert not ok and any("merkle_root mismatch" in e for e in errs)

    # 2. Tamper heat_id (caught by manifest_sha256)
    t2 = json.loads(json.dumps(env))
    t2["heat_id"] = "heat-forged"
    ok, errs = verify_batch_heat_envelope(t2)
    assert not ok and any("manifest_sha256 mismatch" in e for e in errs)

    # 3. Swap entry order (caught by strict sorting + root/proof mismatch)
    t3 = json.loads(json.dumps(env))
    t3["entries"][0], t3["entries"][1] = t3["entries"][1], t3["entries"][0]
    ok, errs = verify_batch_heat_envelope(t3)
    assert not ok and any("strictly sorted" in e for e in errs)

    # 4. Tamper proof sibling hash
    t4 = json.loads(json.dumps(env))
    t4["proofs"][0]["proof"][0]["hash"] = _sha256("tampered-sibling")
    ok, errs = verify_batch_heat_envelope(t4)
    assert not ok and any("proof path" in e for e in errs)

    # 5. Tamper commit_sha casing (non-canonical form rejected)
    t5 = json.loads(json.dumps(env))
    t5["entries"][0]["commit_sha"] = t5["entries"][0]["commit_sha"].upper()
    ok, errs = verify_batch_heat_envelope(t5)
    assert not ok and any("canonical form" in e for e in errs)

    # 6. Tamper eval_mode to fast_gate rejected in ranked batch envelope
    t6 = json.loads(json.dumps(env))
    t6["entries"][0]["eval_mode"] = "fast_gate"
    ok, errs = verify_batch_heat_envelope(t6)
    assert not ok and any("full_bracket" in e for e in errs)

    # 7. Duplicate submission_id inside tampered envelope rejected
    t7 = json.loads(json.dumps(env))
    t7["entries"][1]["submission_id"] = t7["entries"][0]["submission_id"]
    ok, errs = verify_batch_heat_envelope(t7)
    assert not ok and any("duplicate submission_id" in e for e in errs)

    # 8. Unnormalized integral float / -0.0 inside serialized envelope rejected
    t8 = json.loads(json.dumps(env))
    t8["entries"][0]["metric_value"] = float(t8["entries"][0]["metric_value"])
    ok, errs = verify_batch_heat_envelope(t8)
    assert not ok and any("canonical form" in e for e in errs)

    # 9. Invalid swarm_slug rejected in verify_batch_heat_envelope
    t9 = json.loads(json.dumps(env))
    t9["swarm_slug"] = "swarmcns/../evil"
    ok, errs = verify_batch_heat_envelope(t9)
    assert not ok and any("swarm_slug" in e for e in errs)


def test_jcs_metric_normalization_integral_float_and_negative_zero() -> None:
    e_int = _make_entry(1, metric_value=1000)
    e_flt = _make_entry(1, metric_value=1000.0)
    entry_int = BatchHeatEntry.from_mapping(e_int)
    entry_flt = BatchHeatEntry.from_mapping(e_flt)
    assert type(entry_int.metric_value) is int
    assert type(entry_flt.metric_value) is int
    assert entry_int.metric_value == 1000
    assert entry_flt.metric_value == 1000
    assert hash_leaf(entry_int) == hash_leaf(entry_flt)

    e_zero = _make_entry(2, metric_value=0)
    e_neg_zero = _make_entry(2, metric_value=-0.0)
    entry_zero = BatchHeatEntry.from_mapping(e_zero)
    entry_neg_zero = BatchHeatEntry.from_mapping(e_neg_zero)
    assert type(entry_neg_zero.metric_value) is int
    assert entry_neg_zero.metric_value == 0
    assert hash_leaf(entry_zero) == hash_leaf(entry_neg_zero)

    env = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-jcs",
        epoch_pack_id="E01",
        entries=[e_flt, e_neg_zero],
    )
    assert type(env["entries"][0]["metric_value"]) is int
    assert type(env["entries"][1]["metric_value"]) is int
    ok, errs = verify_batch_heat_envelope(env)
    assert ok is True, errs


def test_cli_round_trip_and_error_exit(tmp_path: Path) -> None:
    manifest_script = REPO_ROOT / "runners" / "batch_heat" / "manifest.py"
    inputs_file = tmp_path / "inputs.json"
    out_file = tmp_path / "envelope.json"
    entries = [_make_entry(15), _make_entry(3), _make_entry(9)]
    inputs_file.write_text(json.dumps(entries), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(manifest_script),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "heat-cli-01",
            "--epoch-pack",
            "E01",
            "--inputs",
            str(inputs_file),
            "--out",
            str(out_file),
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stdout}\n{proc.stderr}"
    assert "batch_heat_ok=true" in proc.stdout
    assert "verified=true" in proc.stdout

    env = json.loads(out_file.read_text(encoding="utf-8"))
    assert env["entry_count"] == 3
    assert [e["pr_number"] for e in env["entries"]] == [3, 9, 15]
    ok, errs = verify_batch_heat_envelope(env)
    assert ok is True, errs

    # Duplicate input rejected with exit code 1
    bad_inputs = tmp_path / "dup.json"
    bad_inputs.write_text(
        json.dumps([_make_entry(4, commit_seed=1, submission_id="a"), _make_entry(4, commit_seed=1, submission_id="b")]),
        encoding="utf-8",
    )
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(manifest_script),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "heat-cli-bad",
            "--epoch-pack",
            "E01",
            "--inputs",
            str(bad_inputs),
            "--out",
            str(tmp_path / "bad_env.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1
    assert "BATCH_HEAT_ERROR" in bad_proc.stderr


def test_collect_heat_cli_and_rejections(tmp_path: Path) -> None:
    import os

    collect_script = REPO_ROOT / "runners" / "batch_heat" / "collect_heat.py"
    in_dir = tmp_path / "shards"
    (in_dir / "shard_0").mkdir(parents=True)
    (in_dir / "shard_1").mkdir(parents=True)

    # Enriched Stage 1 eval JSONs with ranked_eligible=True and extra metadata
    for idx in range(1, 5):
        entry = _make_entry(idx, metric_value=1100 + idx)
        entry["ranked_eligible"] = True
        entry["metric_name"] = "elo_rating"
        sub_dir = in_dir / ("shard_0" if idx % 2 == 0 else "shard_1")
        (sub_dir / f"pr_{idx}.json").write_text(json.dumps(entry), encoding="utf-8")

    out_manifest = tmp_path / "batch-heat-manifest.json"
    gh_output = tmp_path / "gh_output.txt"
    proc = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(in_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "heat-collect-01",
            "--epoch-pack",
            "E01",
            "--min-batch-size",
            "4",
            "--max-batch-size",
            "64",
            "--out",
            str(out_manifest),
            "--github-output",
            str(gh_output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"collect_heat failed: {proc.stdout}\n{proc.stderr}"
    assert "batch_heat_collected=true" in proc.stdout

    env = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert env["entry_count"] == 4
    ok, errs = verify_batch_heat_envelope(env)
    assert ok is True, errs

    gh_kv = dict(
        line.split("=", 1) for line in gh_output.read_text(encoding="utf-8").splitlines() if "=" in line
    )
    assert gh_kv["merkle_root"] == env["merkle_root"]
    assert gh_kv["manifest_sha256"] == env["manifest_sha256"]
    assert gh_kv["entry_count"] == "4"

    # Reject fast_gate
    fg_dir = tmp_path / "fg"
    fg_dir.mkdir()
    (fg_dir / "pr_1.json").write_text(json.dumps(_make_entry(1, eval_mode="fast_gate")), encoding="utf-8")
    p_fg = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(fg_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "h-fg",
            "--epoch-pack",
            "E01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fg.returncode == 1
    assert "full_bracket" in p_fg.stderr

    # Reject ranked_eligible=False
    nr_dir = tmp_path / "nr"
    nr_dir.mkdir()
    nr_entry = _make_entry(2)
    nr_entry["ranked_eligible"] = False
    (nr_dir / "pr_2.json").write_text(json.dumps(nr_entry), encoding="utf-8")
    p_nr = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(nr_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "h-nr",
            "--epoch-pack",
            "E01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_nr.returncode == 1
    assert "ranked_eligible" in p_nr.stderr

    # Reject tournament_summary.eval_mode=fast_gate
    ts_dir = tmp_path / "ts"
    ts_dir.mkdir()
    ts_entry = _make_entry(3)
    ts_entry["tournament_summary"] = {"eval_mode": "fast_gate", "ranked_eligible": False}
    (ts_dir / "pr_3.json").write_text(json.dumps(ts_entry), encoding="utf-8")
    p_ts = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(ts_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "h-ts",
            "--epoch-pack",
            "E01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ts.returncode == 1

    # Reject symlinked file inside input dir
    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_make_entry(4)), encoding="utf-8")
    os.symlink(outside, sym_dir / "pr_4.json")
    p_sym = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(sym_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "h-sym",
            "--epoch-pack",
            "E01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sym.returncode == 1
    assert "Symlink" in p_sym.stderr

    # Reject missing required field (eval_sha256)
    miss_dir = tmp_path / "miss"
    miss_dir.mkdir()
    miss_entry = _make_entry(5)
    del miss_entry["eval_sha256"]
    (miss_dir / "pr_5.json").write_text(json.dumps(miss_entry), encoding="utf-8")
    p_miss = subprocess.run(
        [
            sys.executable,
            str(collect_script),
            "--input-dir",
            str(miss_dir),
            "--swarm-slug",
            "swarmcns/swarm-wars-ctf",
            "--heat-id",
            "h-miss",
            "--epoch-pack",
            "E01",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_miss.returncode == 1
    assert "eval_sha256" in p_miss.stderr


def test_submit_batch_dry_run_url_policy_oidc_and_redirect_block(tmp_path: Path) -> None:
    import gzip

    from runners.batch_heat.submit_batch import BatchSubmitError, normalize_hub_url

    submit_script = REPO_ROOT / "runners" / "batch_heat" / "submit_batch.py"
    env = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-sub-01",
        epoch_pack_id="E01",
        entries=[_make_entry(1), _make_entry(2)],
    )
    manifest_path = tmp_path / "batch-heat-manifest.json"
    manifest_path.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # URL policy checks
    with pytest.raises(BatchSubmitError, match="https"):
        normalize_hub_url("http://hub.swarmcns.ai")
    with pytest.raises(BatchSubmitError, match="allow-local-hub"):
        normalize_hub_url("http://127.0.0.1:8787", allow_local=False)
    with pytest.raises(BatchSubmitError, match="credentials"):
        normalize_hub_url("https://user:pass@hub.swarmcns.ai")
    with pytest.raises(BatchSubmitError, match="query"):
        normalize_hub_url("https://hub.swarmcns.ai?foo=bar")

    # Dry-run succeeds with no OIDC env and writes outputs
    gh_out = tmp_path / "sub_out.txt"
    dry_proc = subprocess.run(
        [
            sys.executable,
            str(submit_script),
            "--manifest",
            str(manifest_path),
            "--hub-url",
            "https://hub.swarmcns.ai",
            "--dry-run",
            "--github-output",
            str(gh_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert "DRY RUN:" in dry_proc.stdout
    assert "submitted=false" in gh_out.read_text(encoding="utf-8")

    # Tampered manifest rejected
    bad_manifest = tmp_path / "bad.json"
    tampered = json.loads(json.dumps(env))
    tampered["entries"][0]["metric_value"] = 99999
    bad_manifest.write_text(json.dumps(tampered), encoding="utf-8")
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(submit_script),
            "--manifest",
            str(bad_manifest),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1
    assert "verification failed" in bad_proc.stderr

    # In-process HTTP opener mock for OIDC mint + gzip POST + staging key + redirect refusal
    import io
    import urllib.request
    from runners.batch_heat import submit_batch

    received: list[dict[str, object]] = []

    class _FakeResp:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._buf = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class _FakeOpener:
        def __init__(self, handlers: tuple[object, ...]) -> None:
            self._handlers = handlers

        def open(self, req: urllib.request.Request, timeout: int = 20) -> _FakeResp:
            if req.get_method() == "GET":
                received.append(
                    {
                        "method": "GET",
                        "url": req.full_url,
                        "auth": req.get_header("Authorization"),
                    }
                )
                return _FakeResp(200, json.dumps({"value": "mock-oidc-jwt-token"}).encode("utf-8"))
            if "/redirect/" in req.full_url:
                for h in self._handlers:
                    if isinstance(h, type) and issubclass(h, urllib.request.HTTPRedirectHandler):
                        h().redirect_request(req, None, 302, "Found", {}, "https://evil.example/steal")
                    elif isinstance(h, urllib.request.HTTPRedirectHandler):
                        h.redirect_request(req, None, 302, "Found", {}, "https://evil.example/steal")
            raw = req.data or b""
            received.append(
                {
                    "method": req.get_method(),
                    "url": req.full_url,
                    "auth": req.get_header("Authorization"),
                    "content_encoding": req.get_header("Content-encoding"),
                    "staging_key": req.get_header("X-hub-staging-key"),
                    "envelope": json.loads(gzip.decompress(raw).decode("utf-8")),
                }
            )
            return _FakeResp(202, json.dumps({"ok": True, "heat_id": env["heat_id"]}).encode("utf-8"))

    orig_build_opener = urllib.request.build_opener
    urllib.request.build_opener = lambda *handlers: _FakeOpener(handlers)  # type: ignore[assignment]
    try:
        sub_env = {
            "ACTIONS_ID_TOKEN_REQUEST_URL": "https://token.actions.githubusercontent.com/oidc",
            "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "req-secret",
            "CNS_HUB_STAGING_KEY": "stg-batch-key",
        }
        oidc_jwt = submit_batch.mint_oidc_jwt("https://hub.swarmcns.ai", env=sub_env)
        assert oidc_jwt == "mock-oidc-jwt-token"
        _, gz_bytes = submit_batch.load_and_compress_manifest(manifest_path)
        status, body = submit_batch.post_batch_attestation(
            "https://hub.swarmcns.ai",
            gz_bytes,
            oidc_jwt,
            env=sub_env,
        )
        assert status == 202
        assert body["ok"] is True
        assert len(received) == 2
        assert received[0]["method"] == "GET"
        assert "audience=https%3A%2F%2Fhub.swarmcns.ai" in str(received[0]["url"])
        assert received[0]["auth"] == "Bearer req-secret"
        post = received[1]
        assert post["method"] == "POST"
        assert post["url"] == "https://hub.swarmcns.ai/api/v1/attestations/batch"
        assert post["auth"] == "Bearer mock-oidc-jwt-token"
        assert post["content_encoding"] == "gzip"
        assert post["staging_key"] == "stg-batch-key"
        assert post["envelope"] == env

        # Redirect must be blocked (never follow 302 with OIDC JWT)
        with pytest.raises(BatchSubmitError, match="redirect"):
            submit_batch.post_batch_attestation(
                "https://hub.swarmcns.ai/redirect",
                gz_bytes,
                oidc_jwt,
                env=sub_env,
            )

        # Loopback works when allow_local=True
        loop_status, _ = submit_batch.post_batch_attestation(
            "http://127.0.0.1:8787",
            gz_bytes,
            oidc_jwt,
            allow_local=True,
            env=sub_env,
        )
        assert loop_status == 202
        assert received[-1]["url"] == "http://127.0.0.1:8787/api/v1/attestations/batch"
    finally:
        urllib.request.build_opener = orig_build_opener


def test_rfc8785_float_canonical_json_matches_nodejs_and_caps() -> None:
    import shutil

    from runners.batch_heat.submit_batch import MAX_GZIP_MANIFEST_BYTES, MAX_RAW_MANIFEST_BYTES

    assert MAX_RAW_MANIFEST_BYTES == 768 * 1024
    assert MAX_GZIP_MANIFEST_BYTES == 256 * 1024

    # Invalid weight_class rejected
    bad_wc = _make_entry(1)
    bad_wc["weight_class"] = "invalid_weight_class"
    with pytest.raises(BatchHeatError, match="weight_class"):
        BatchHeatEntry.from_mapping(bad_wc)

    values = [
        0.00005,
        1e-5,
        1e-6,
        1e-7,
        -0.0,
        1000.0,
        -42.75,
        1e20,
        1.2345678901234567e20,
        1e21,
        1.5e21,
        1.23e-7,
        1.23e-6,
        -1e-7,
        -1e21,
        0.1 + 0.2,
    ]
    py_encoded = [canonical_json_bytes({"v": v}).decode("utf-8") for v in values]

    assert canonical_json_bytes({"v": 0.00005}) == b'{"v":0.00005}'
    assert canonical_json_bytes({"v": 1e-6}) == b'{"v":0.000001}'
    assert canonical_json_bytes({"v": 1e-7}) == b'{"v":1e-7}'
    assert canonical_json_bytes({"v": -0.0}) == b'{"v":0}'
    assert canonical_json_bytes({"v": 1000.0}) == b'{"v":1000}'
    assert canonical_json_bytes({"v": 1.2345678901234567e20}) == b'{"v":123456789012345670000}'
    assert canonical_json_bytes({"v": 1e21}) == b'{"v":1e+21}'

    if shutil.which("node") is not None:
        js = (
            "const fs=require('node:fs');"
            "const arr=JSON.parse(fs.readFileSync(0,'utf8'));"
            "console.log(JSON.stringify(arr.map((x)=>JSON.stringify({v:x}))));"
        )
        proc = subprocess.run(
            ["node", "-e", js],
            input=json.dumps(values),
            capture_output=True,
            text=True,
            check=True,
        )
        node_encoded = json.loads(proc.stdout)
        # Note: JSON.parse cannot distinguish -0.0 from 0 in transit; handle -0.0 explicitly above.
        assert py_encoded == node_encoded

    # Envelope accepts 1.2345678901234567e20 & 1e21 floats cleanly with exact ES2015 parity
    big_env = build_batch_heat_envelope(
        swarm_slug="swarmcns/swarm-wars-ctf",
        heat_id="heat-big-float",
        epoch_pack_id="E01",
        entries=[
            _make_entry(1, metric_value=1.2345678901234567e20),
            _make_entry(2, metric_value=1e21),
            _make_entry(3, metric_value=1e-7),
        ],
    )
    ok, errs = verify_batch_heat_envelope(big_env)
    assert ok is True, errs
    assert type(big_env["entries"][0]["metric_value"]) is float
    assert type(big_env["entries"][1]["metric_value"]) is float
    assert b'"metric_value":123456789012345670000' in canonical_json_bytes(big_env["entries"][0])
    assert b'"metric_value":1e+21' in canonical_json_bytes(big_env["entries"][1])
    assert b'"metric_value":1e-7' in canonical_json_bytes(big_env["entries"][2])
