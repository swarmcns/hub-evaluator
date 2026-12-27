# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for Tier-2 federated 2-of-3 quorum & pure-Python Ed25519."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runners.batch_heat.manifest import canonical_json_bytes  # noqa: E402
from runners.federated_quorum import (  # noqa: E402
    Ed25519Error,
    FederatedQuorumError,
    VOTE_PAYLOAD_KEYS,
    VOTE_SIGNING_DOMAIN,
    b64url_decode,
    b64url_encode,
    build_federated_vote_receipt,
    compute_submission_digest,
    evaluate_quorum_votes,
    generate_keypair,
    jwk_fingerprint_sha256,
    jwk_to_public_key,
    metrics_within_tolerance,
    public_key_from_seed,
    public_key_to_jwk,
    sign,
    submit_federated_vote,
    verify,
    verify_b64url,
    verify_federated_vote_receipt,
)

HAS_NODE = shutil.which("node") is not None


def _sha1(label: str) -> str:
    return hashlib.sha1(label.encode("ascii")).hexdigest()


def _sha256(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. RFC 8032 Section 7.1 Ed25519 test vectors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed_hex,pub_hex,msg_hex,sig_hex",
    [
        # TEST 1 (empty message)
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        # TEST 2 (1-byte message 0x72)
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        # TEST 3 (2-byte message 0xaf82)
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
    ],
)
def test_ed25519_rfc8032_vectors(seed_hex: str, pub_hex: str, msg_hex: str, sig_hex: str) -> None:
    seed = bytes.fromhex(seed_hex)
    expected_pub = bytes.fromhex(pub_hex)
    msg = bytes.fromhex(msg_hex)
    expected_sig = bytes.fromhex(sig_hex)

    assert public_key_from_seed(seed) == expected_pub
    sig = sign(seed, msg)
    assert sig == expected_sig
    assert verify(expected_pub, msg, sig) is True

    # Flipping any bit invalidates verification
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    assert verify(expected_pub, msg, bytes(bad_sig)) is False
    assert verify(expected_pub, msg + b"\x00", sig) is False


def test_ed25519_strict_validation_rejects_malleability_and_bad_jwk() -> None:
    priv, pub = generate_keypair()
    msg = b"cns-hub-test"
    sig = sign(priv, msg)
    assert verify(pub, msg, sig) is True

    # S >= L (add L to scalar S -> still < 2^256 if S is small enough, or force S = L)
    L = 2**252 + 27742317777372353535851937790883648493
    s_int = int.from_bytes(sig[32:], "little")
    malleable_s = s_int + L
    if malleable_s < (1 << 256):
        assert verify(pub, msg, sig[:32] + malleable_s.to_bytes(32, "little")) is False
    assert verify(pub, msg, sig[:32] + L.to_bytes(32, "little")) is False

    # Non-canonical y >= p public key rejected
    assert verify((2**255 - 19).to_bytes(32, "little"), msg, sig) is False
    # Wrong lengths
    assert verify(pub[:31], msg, sig) is False
    assert verify(pub, msg, sig[:63]) is False

    jwk = public_key_to_jwk(pub)
    assert set(jwk.keys()) == {"kty", "crv", "x"}
    assert jwk["kty"] == "OKP"
    assert jwk["crv"] == "Ed25519"
    assert "=" not in jwk["x"]
    assert jwk_to_public_key(jwk) == pub
    assert len(jwk_fingerprint_sha256(jwk)) == 64

    with pytest.raises(Ed25519Error):
        jwk_to_public_key({**jwk, "d": b64url_encode(priv)})
    with pytest.raises(Ed25519Error):
        jwk_to_public_key({**jwk, "crv": "X25519"})
    with pytest.raises(Ed25519Error):
        b64url_decode(jwk["x"] + "=")
    # Non-canonical trailing bit in base64url (43 chars for 32 bytes -> 2 unused bits)
    last_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    orig_last_idx = last_chars.index(jwk["x"][-1])
    bad_last = last_chars[orig_last_idx ^ 0x01]
    with pytest.raises(Ed25519Error):
        b64url_decode(jwk["x"][:-1] + bad_last)


@pytest.mark.skipif(not HAS_NODE, reason="node not available on PATH")
def test_ed25519_nodejs_webcrypto_interop() -> None:
    priv, pub = generate_keypair()
    jwk = public_key_to_jwk(pub)
    receipt = build_federated_vote_receipt(
        operator_id="op-microvm-1",
        private_seed=priv,
        swarm_slug="swarmcns/swarm-wars-ctf",
        pr_number=42,
        commit_sha=_sha1("c42"),
        author_github_id=777,
        eval_sha256=_sha256("eval-42"),
        weight_class="bot_bracket",
        metric_value=1425.5,
        verdict="pass",
        attestation_sha256=_sha256("att-42"),
    )
    vote_payload = {k: receipt[k] for k in VOTE_PAYLOAD_KEYS}
    signing_bytes = VOTE_SIGNING_DOMAIN + canonical_json_bytes(vote_payload)

    # 1. Python signs -> Node.js crypto.subtle verifies
    # 2. Node.js crypto.subtle generates Ed25519 key & signs -> Python verifies
    js_script = r"""
const { subtle } = globalThis.crypto;
const fs = require("node:fs");
const input = JSON.parse(fs.readFileSync(0, "utf8"));

function b64urlToBytes(s) {
  const pad = "=".repeat((4 - (s.length % 4)) % 4);
  return Buffer.from(s.replace(/-/g, "+").replace(/_/g, "/") + pad, "base64");
}
function bytesToB64url(u8) {
  return Buffer.from(u8).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

(async () => {
  const pubKey = await subtle.importKey("jwk", input.jwk, { name: "Ed25519" }, true, ["verify"]);
  const msg = b64urlToBytes(input.msg_b64url);
  const sig = b64urlToBytes(input.sig_b64url);
  const ok = await subtle.verify({ name: "Ed25519" }, pubKey, sig, msg);

  const kp = await subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const nodePubJwk = await subtle.exportKey("jwk", kp.publicKey);
  const nodeMsg = Buffer.from("cns-hub-federated-vote:v1:node-origin", "utf8");
  const nodeSig = await subtle.sign({ name: "Ed25519" }, kp.privateKey, nodeMsg);
  const nodeSigB64 = bytesToB64url(new Uint8Array(nodeSig));

  console.log(JSON.stringify({
    py_sig_verified_by_node: ok,
    node_pub_jwk: { kty: nodePubJwk.kty, crv: nodePubJwk.crv, x: nodePubJwk.x },
    node_msg_b64url: bytesToB64url(nodeMsg),
    node_sig_b64url: nodeSigB64,
  }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(
            {
                "jwk": jwk,
                "msg_b64url": b64url_encode(signing_bytes),
                "sig_b64url": receipt["signature"],
            }
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node interop failed: {proc.stdout}\n{proc.stderr}"
    out = json.loads(proc.stdout)
    assert out["py_sig_verified_by_node"] is True
    assert verify_b64url(
        out["node_pub_jwk"],
        b64url_decode(out["node_msg_b64url"]),
        out["node_sig_b64url"],
    ) is True


# ---------------------------------------------------------------------------
# 2. Federated Vote Receipts & CnsFederatedQuorum State Machine
# ---------------------------------------------------------------------------


def _make_operator(op_id: str) -> tuple[str, bytes, dict[str, str]]:
    priv, pub = generate_keypair()
    return op_id, priv, public_key_to_jwk(pub)


def _sign_vote(
    op_id: str,
    priv: bytes,
    *,
    pr_number: int = 10,
    commit_seed: str = "abc",
    author_github_id: int = 1001,
    eval_label: str = "eval-10",
    metric_value: int | float = 1200.0,
    verdict: str = "pass",
    weight_class: str = "bot_bracket",
    eval_trust: str = "federated_attested",
    att_label: str | None = None,
) -> dict[str, Any]:
    return build_federated_vote_receipt(
        operator_id=op_id,
        private_seed=priv,
        swarm_slug="swarmcns/swarm-wars-ctf",
        pr_number=pr_number,
        commit_sha=_sha1(commit_seed),
        author_github_id=author_github_id,
        eval_sha256=_sha256(eval_label),
        weight_class=weight_class,
        metric_value=metric_value,
        verdict=verdict,
        attestation_sha256=_sha256(att_label or f"att:{op_id}:{metric_value}:{verdict}"),
        eval_trust=eval_trust,
    )


def test_submission_digest_and_receipt_verification_and_tamper() -> None:
    commit = _sha1("c1")
    eval_sha = _sha256("e1")
    digest = compute_submission_digest(
        swarm_slug="swarmcns/swarm-wars-ctf",
        pr_number=7,
        commit_sha=commit,
        author_github_id=55,
        eval_sha256=eval_sha,
        weight_class="bot_bracket",
    )
    manual = hashlib.sha256(
        canonical_json_bytes(
            {
                "author_github_id": 55,
                "commit_sha": commit,
                "eval_sha256": eval_sha,
                "pr_number": 7,
                "swarm_slug": "swarmcns/swarm-wars-ctf",
                "weight_class": "bot_bracket",
            }
        )
    ).hexdigest()
    assert digest == manual

    op_id, priv, jwk = _make_operator("op-1")
    receipt = _sign_vote(op_id, priv, pr_number=7, commit_seed="c1", author_github_id=55, eval_label="e1", metric_value=1000.0)
    assert set(receipt.keys()) == set(VOTE_PAYLOAD_KEYS) | {"signature"}
    assert receipt["submission_digest"] == digest
    assert type(receipt["metric_value"]) is int  # 1000.0 normalized to 1000
    assert "=" not in receipt["signature"]
    ok, errs = verify_federated_vote_receipt(receipt, jwk)
    assert ok is True, errs

    # unranked_local receipt still verifies cryptographically
    local_r = _sign_vote(op_id, priv, eval_trust="unranked_local")
    ok_l, errs_l = verify_federated_vote_receipt(local_r, jwk)
    assert ok_l is True, errs_l

    # fast_gate / ranked_eligible=False refused for federated_attested
    with pytest.raises(FederatedQuorumError, match="fast_gate"):
        build_federated_vote_receipt(
            operator_id=op_id,
            private_seed=priv,
            swarm_slug="swarmcns/swarm-wars-ctf",
            pr_number=7,
            commit_sha=commit,
            author_github_id=55,
            eval_sha256=eval_sha,
            weight_class="bot_bracket",
            metric_value=1000,
            verdict="pass",
            attestation_sha256=_sha256("a"),
            eval_trust="federated_attested",
            eval_mode="fast_gate",
        )
    with pytest.raises(FederatedQuorumError, match="ranked_eligible"):
        build_federated_vote_receipt(
            operator_id=op_id,
            private_seed=priv,
            swarm_slug="swarmcns/swarm-wars-ctf",
            pr_number=7,
            commit_sha=commit,
            author_github_id=55,
            eval_sha256=eval_sha,
            weight_class="bot_bracket",
            metric_value=1000,
            verdict="pass",
            attestation_sha256=_sha256("a"),
            eval_trust="federated_attested",
            ranked_eligible=False,
        )

    # Tamper tests
    for field, val in (
        ("metric_value", 1001),
        ("verdict", "fail"),
        ("operator_id", "op-evil"),
        ("submission_digest", _sha256("fake")),
        ("eval_trust", "unranked_local"),
        ("schema_version", 2),
        ("unexpected_field", 1),
    ):
        tampered = dict(receipt)
        tampered[field] = val
        ok_t, _ = verify_federated_vote_receipt(tampered, jwk)
        assert ok_t is False, f"Tampered {field} should fail verification"


def test_metrics_within_tolerance() -> None:
    assert metrics_within_tolerance(0.0, 5e-10) is True
    assert metrics_within_tolerance(0.0, 2e-9) is False
    assert metrics_within_tolerance(1000.0, 1000.0005) is True
    assert metrics_within_tolerance(1000.0, 1000.01) is False
    assert metrics_within_tolerance(float("nan"), 1.0) is False
    assert metrics_within_tolerance(float("inf"), float("inf")) is False


def test_quorum_promotion_rejection_conflict_sybil_and_tamper() -> None:
    op1, p1, j1 = _make_operator("op-1")
    op2, p2, j2 = _make_operator("op-2")
    op3, p3, j3 = _make_operator("op-3")
    op4, p4, j4 = _make_operator("op-4")
    jwks = {op1: j1, op2: j2, op3: j3}

    # 1. Single vote -> pending
    v1 = _sign_vote(op1, p1, metric_value=1000.0, verdict="pass")
    r1 = evaluate_quorum_votes([v1], operator_jwks=jwks)
    assert r1["quorum_state"] == "pending"
    assert r1["promoted"] is False
    assert r1["distinct_operators"] == 1

    # 2. 2-of-3 pass within tolerance -> quorum_promoted
    v2 = _sign_vote(op2, p2, metric_value=1000.0005, verdict="pass")
    r2 = evaluate_quorum_votes([v1, v2], operator_jwks=jwks)
    assert r2["quorum_state"] == "quorum_promoted"
    assert r2["promoted"] is True
    assert r2["agreed_verdict"] == "pass"
    assert r2["supporting_operators"] == ["op-1", "op-2"]
    assert metrics_within_tolerance(r2["agreed_metric_value"], 1000.00025)

    # 3. 2-of-3 fail -> rejected
    f1 = _sign_vote(op1, p1, metric_value=0, verdict="fail")
    f2 = _sign_vote(op2, p2, metric_value=50, verdict="fail")
    rf = evaluate_quorum_votes([f1, f2], operator_jwks=jwks)
    assert rf["quorum_state"] == "rejected"
    assert rf["promoted"] is False
    assert rf["agreed_verdict"] == "fail"
    assert rf["supporting_operators"] == ["op-1", "op-2"]

    # 4. 2 pass disagreeing on metric -> pending (3rd could break tie)
    d2 = _sign_vote(op2, p2, metric_value=1500.0, verdict="pass")
    rp = evaluate_quorum_votes([v1, d2], operator_jwks=jwks)
    assert rp["quorum_state"] == "pending"
    assert rp["promoted"] is False

    # 5. 3-way pass disagreement -> quorum_conflict
    d3 = _sign_vote(op3, p3, metric_value=2000.0, verdict="pass")
    rc = evaluate_quorum_votes([v1, d2, d3], operator_jwks=jwks)
    assert rc["quorum_state"] == "quorum_conflict"
    assert rc["promoted"] is False

    # 6. 3rd vote matches 1st -> quorum_promoted even when 2nd disagreed
    m3 = _sign_vote(op3, p3, metric_value=1000.0002, verdict="pass")
    rm = evaluate_quorum_votes([v1, d2, m3], operator_jwks=jwks)
    assert rm["quorum_state"] == "quorum_promoted"
    assert rm["supporting_operators"] == ["op-1", "op-3"]

    # 7. Sybil double-vote from op-1 cannot self-promote
    v1_dup = _sign_vote(op1, p1, metric_value=1000.0, verdict="pass", att_label="att-dup")
    v1_dup2 = _sign_vote(op1, p1, metric_value=1000.0, verdict="pass", att_label="att-dup2")
    rs = evaluate_quorum_votes([v1, v1_dup, v1_dup2], operator_jwks=jwks)
    assert rs["quorum_state"] == "pending"
    assert rs["promoted"] is False
    assert rs["distinct_operators"] == 1
    assert rs["duplicate_operators_ignored"] == ["op-1", "op-1"]

    # 8. Unknown operator + tampered signature rejected when operator_jwks provided
    v_unknown = _sign_vote(op4, p4, metric_value=1000.0, verdict="pass")
    v2_bad = dict(v2)
    v2_bad["metric_value"] = 9999
    ru = evaluate_quorum_votes([v1, v_unknown, v2_bad], operator_jwks=jwks)
    assert ru["quorum_state"] == "pending"
    assert ru["distinct_operators"] == 1
    assert len(ru["rejected_votes"]) == 2

    # 9. Overflow 4th operator ignored when max_operators=3
    jwks_4 = {op1: j1, op2: j2, op3: j3, op4: j4}
    ro = evaluate_quorum_votes([v1, d2, d3, v_unknown], operator_jwks=jwks_4, max_operators=3)
    assert ro["quorum_state"] == "quorum_conflict"
    assert ro["overflow_operators_ignored"] == ["op-4"]

    # 10. unranked_local and mismatched submission_digest rejected
    ul = _sign_vote(op1, p1, eval_trust="unranked_local")
    with pytest.raises(FederatedQuorumError, match="unranked_local"):
        evaluate_quorum_votes([ul], operator_jwks=jwks)

    other_pr = _sign_vote(op2, p2, pr_number=99)
    with pytest.raises(FederatedQuorumError, match="mismatched submission_digest"):
        evaluate_quorum_votes([v1, other_pr], operator_jwks=jwks)


def test_quorum_cli_end_to_end_and_submit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    cli = REPO_ROOT / "runners" / "federated_quorum" / "quorum.py"
    priv1 = tmp_path / "op1.priv.json"
    pub1 = tmp_path / "op1.pub.json"
    priv2 = tmp_path / "op2.priv.json"
    pub2 = tmp_path / "op2.pub.json"
    rec1 = tmp_path / "v1.json"
    rec2 = tmp_path / "v2.json"

    for op_id, p_priv, p_pub in (("op-a", priv1, pub1), ("op-b", priv2, pub2)):
        res = subprocess.run(
            [
                sys.executable,
                str(cli),
                "keygen",
                "--operator-id",
                op_id,
                "--out-private",
                str(p_priv),
                "--out-public-jwk",
                str(p_pub),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert (stat.S_IMODE(p_priv.stat().st_mode) & 0o077) == 0

    commit = _sha1("cli-commit")
    eval_sha = _sha256("cli-eval")
    for op_id, p_priv, p_rec, mv in (("op-a", priv1, rec1, "1300"), ("op-b", priv2, rec2, "1300.0001")):
        res = subprocess.run(
            [
                sys.executable,
                str(cli),
                "sign",
                "--private-key",
                str(p_priv),
                "--operator-id",
                op_id,
                "--swarm-slug",
                "swarmcns/swarm-wars-ctf",
                "--pr-number",
                "12",
                "--commit-sha",
                commit,
                "--author-github-id",
                "4242",
                "--eval-sha256",
                eval_sha,
                "--weight-class",
                "bot_bracket",
                "--metric-value",
                mv,
                "--verdict",
                "pass",
                "--attestation-sha256",
                _sha256(f"att-{op_id}"),
                "--out",
                str(p_rec),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    ver = subprocess.run(
        [sys.executable, str(cli), "verify", "--receipt", str(rec1), "--public-jwk", str(pub1)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0, ver.stderr
    assert json.loads(ver.stdout)["ok"] is True

    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(
        json.dumps(
            {
                "op-a": json.loads(pub1.read_text(encoding="utf-8")),
                "op-b": json.loads(pub2.read_text(encoding="utf-8")),
            }
        ),
        encoding="utf-8",
    )
    tally = subprocess.run(
        [
            sys.executable,
            str(cli),
            "tally",
            "--votes",
            str(rec1),
            str(rec2),
            "--jwks",
            str(jwks_path),
            "--require-promoted",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tally.returncode == 0, tally.stderr
    td = json.loads(tally.stdout)
    assert td["quorum_state"] == "quorum_promoted"
    assert td["supporting_operators"] == ["op-a", "op-b"]

    dry = subprocess.run(
        [
            sys.executable,
            str(cli),
            "submit",
            "--receipt",
            str(rec1),
            "--hub-url",
            "https://hub.swarmcns.ai",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY RUN:" in dry.stdout

    # Deterministic in-process HTTP opener mock for submit_federated_vote
    import io
    import urllib.request

    captured: list[dict[str, Any]] = []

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
            if "/redirect/" in req.full_url:
                for h in self._handlers:
                    if isinstance(h, type) and issubclass(h, urllib.request.HTTPRedirectHandler):
                        h().redirect_request(req, None, 302, "Found", {}, "https://evil.example")
                    elif isinstance(h, urllib.request.HTTPRedirectHandler):
                        h.redirect_request(req, None, 302, "Found", {}, "https://evil.example")
            captured.append(
                {
                    "url": req.full_url,
                    "staging_key": req.get_header("X-hub-staging-key"),
                    "body": json.loads((req.data or b"").decode("utf-8")),
                }
            )
            return _FakeResp(202, json.dumps({"ok": True, "quorum_state": "pending"}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _FakeOpener(handlers))
    receipt_obj = json.loads(rec1.read_text(encoding="utf-8"))
    status, resp = submit_federated_vote(
        "http://127.0.0.1:8787",
        receipt_obj,
        allow_local=True,
        staging_key="stg-secret-123",
    )
    assert status == 202
    assert resp["ok"] is True
    assert captured[0]["url"] == "http://127.0.0.1:8787/api/v1/attestations/federated"
    assert captured[0]["staging_key"] == "stg-secret-123"
    assert captured[0]["body"]["signature"] == receipt_obj["signature"]

    with pytest.raises(FederatedQuorumError, match="allow-local-hub"):
        submit_federated_vote("http://127.0.0.1:8787", receipt_obj, allow_local=False)

    with pytest.raises(FederatedQuorumError, match="redirect"):
        submit_federated_vote("https://hub.swarmcns.ai/redirect", receipt_obj)


def test_ed25519_rejects_low_order_torsion_points_and_identity() -> None:
    p = 2**255 - 19
    low_order_points = [
        (1).to_bytes(32, "little"),  # identity (0, 1), order 1
        (p - 1).to_bytes(32, "little"),  # (0, -1), order 2
        (0).to_bytes(32, "little"),  # (sqrt(-1), 0), order 4
        b"\x00" * 31 + b"\x80",  # (-sqrt(-1), 0), order 4
    ]
    priv, pub = generate_keypair()
    msg = b"torsion-forgery-check"
    valid_sig = sign(priv, msg)
    zero_s = b"\x00" * 32

    for bad_pt in low_order_points:
        # Forgery using low-order public key A and/or R must fail
        assert verify(bad_pt, msg, bad_pt + zero_s) is False
        assert verify(bad_pt, msg, valid_sig) is False
        assert verify(pub, msg, bad_pt + valid_sig[32:]) is False
        with pytest.raises(Ed25519Error, match="low-order"):
            public_key_to_jwk(bad_pt)
        with pytest.raises(Ed25519Error, match="low-order"):
            jwk_to_public_key({"kty": "OKP", "crv": "Ed25519", "x": b64url_encode(bad_pt)})


def test_quorum_validation_parity_nullable_metric_and_deterministic_eval_sha() -> None:
    from runners.federated_quorum import compute_deterministic_eval_sha256

    op1, p1, j1 = _make_operator("op-1")
    op2, p2, j2 = _make_operator("op-2")
    op3, p3, j3 = _make_operator("op-3")
    jwks = {op1: j1, op2: j2, op3: j3}

    # Tightened operator_id regex (2..64 chars, no ':' or '/')
    for bad_op in ("a", "op:bad", "op/bad", "x" * 65, "-bad"):
        with pytest.raises(FederatedQuorumError, match="operator_id"):
            _sign_vote(bad_op, p1)

    # Restricted weight_class enum
    with pytest.raises(FederatedQuorumError, match="weight_class"):
        _sign_vote(op1, p1, weight_class="custom_unverified")

    # Nullable metric_value (pass_fail oracles)
    assert metrics_within_tolerance(None, None) is True
    assert metrics_within_tolerance(None, 0) is False
    n1 = _sign_vote(op1, p1, metric_value=None, verdict="pass")
    n2 = _sign_vote(op2, p2, metric_value=None, verdict="pass")
    ok_n, errs_n = verify_federated_vote_receipt(n1, j1)
    assert ok_n is True, errs_n
    rn = evaluate_quorum_votes([n1, n2], operator_jwks=jwks)
    assert rn["quorum_state"] == "quorum_promoted"
    assert rn["agreed_metric_value"] is None
    assert rn["supporting_operators"] == ["op-1", "op-2"]

    # Mixed None vs numeric does NOT cluster together
    m3 = _sign_vote(op3, p3, metric_value=1.0, verdict="pass")
    rm = evaluate_quorum_votes([n1, m3], operator_jwks=jwks)
    assert rm["quorum_state"] == "pending"

    # compute_deterministic_eval_sha256 strips wall_clock_s / created_at / attested_run_id
    e_a = {
        "metric_value": 0.00005,
        "passed": True,
        "wall_clock_s": 1.234,
        "attested_run_id": "1001",
        "replay": {"frames": [1, 2], "created_at": 111},
    }
    e_b = {
        "metric_value": 0.00005,
        "passed": True,
        "wall_clock_s": 9.876,
        "attested_run_id": "2002",
        "replay": {"frames": [1, 2], "created_at": 222},
    }
    e_c = {**e_a, "metric_value": 0.00006}
    assert compute_deterministic_eval_sha256(e_a) == compute_deterministic_eval_sha256(e_b)
    assert compute_deterministic_eval_sha256(e_a) != compute_deterministic_eval_sha256(e_c)

    # MAX_SAFE_INTEGER float parity: floats in (2^53 - 1, 1e21) and >= 1e21 stay float & match Node.js
    for fval, expected_token in (
        (1.2345678901234567e20, b"123456789012345670000"),
        (1e21, b"1e+21"),
    ):
        fr = _sign_vote(op1, p1, metric_value=fval, verdict="pass")
        assert type(fr["metric_value"]) is float
        assert expected_token in canonical_json_bytes({"m": fr["metric_value"]})
        ok_f, errs_f = verify_federated_vote_receipt(fr, j1)
        assert ok_f is True, errs_f
        if HAS_NODE:
            node_out = subprocess.run(
                ["node", "-e", "console.log(JSON.stringify({m: JSON.parse(process.argv[1])}))", json.dumps(fval)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip().encode("utf-8")
            assert canonical_json_bytes({"m": fr["metric_value"]}) == node_out
