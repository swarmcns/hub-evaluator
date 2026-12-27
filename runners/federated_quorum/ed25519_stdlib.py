# SPDX-License-Identifier: Apache-2.0
"""Pure Python 3.9+ RFC 8032 Ed25519 implementation (zero external dependencies).

Provides key generation, RFC 8037 OKP JWK export/import, SHA-256 JWK
fingerprinting, unpadded base64url helpers, and strict Ed25519 signing and
verification compatible with Web Crypto (``crypto.subtle`` Ed25519).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections.abc import Mapping
from typing import Any

# RFC 8032 Section 5.1 domain parameters for Ed25519
_P: int = 2**255 - 19
_L: int = 2**252 + 27742317777372353535851937790883648493
_D: int = (-121665 * pow(121666, -1, _P)) % _P
_D2: int = (2 * _D) % _P
_SQRT_M1: int = pow(2, (_P - 1) // 4, _P)  # sqrt(-1) mod p

_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]*$")

# Extended twisted Edwards point: (X, Y, Z, T) where x = X/Z, y = Y/Z, x*y = T/Z
_Point = tuple[int, int, int, int]
_IDENTITY: _Point = (0, 1, 1, 0)


class Ed25519Error(ValueError):
    """Raised on malformed Ed25519 keys, JWKs, base64url strings, or signatures."""


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    y2 = (y * y) % _P
    # x^2 = (y^2 - 1) / (d*y^2 + 1) mod p
    u = (y2 - 1) % _P
    v = (_D * y2 + 1) % _P
    x2 = (u * pow(v, -1, _P)) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


def _point_add(p1: _Point, p2: _Point) -> _Point:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_double(p1: _Point) -> _Point:
    x1, y1, z1, _ = p1
    a = (x1 * x1) % _P
    b = (y1 * y1) % _P
    c = (2 * z1 * z1) % _P
    h = (a + b) % _P
    e = (h - ((x1 + y1) * (x1 + y1) % _P)) % _P
    g = (a - b) % _P
    f = (c + g) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _scalar_mult(s: int, pt: _Point) -> _Point:
    acc = _IDENTITY
    addend = pt
    k = s
    while k > 0:
        if k & 1:
            acc = _point_add(acc, addend)
        addend = _point_double(addend)
        k >>= 1
    return acc


def _point_equal(p1: _Point, p2: _Point) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    if (x1 * z2 - x2 * z1) % _P != 0:
        return False
    if (y1 * z2 - y2 * z1) % _P != 0:
        return False
    return True


def _is_low_order_point(pt: _Point) -> bool:
    """Return True if ``pt`` lies in the 8-element small-order torsion subgroup."""
    return _point_equal(_scalar_mult(8, pt), _IDENTITY)


def _encode_point(pt: _Point) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, -1, _P)
    ax = (x * zi) % _P
    ay = (y * zi) % _P
    encoded = bytearray(ay.to_bytes(32, "little"))
    encoded[31] |= (ax & 1) << 7
    return bytes(encoded)


def _decode_point(raw: bytes) -> _Point | None:
    if len(raw) != 32:
        return None
    y_int = int.from_bytes(raw, "little")
    sign = (y_int >> 255) & 1
    y = y_int & ((1 << 255) - 1)
    if y >= _P:
        return None
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


_BY: int = (4 * pow(5, -1, _P)) % _P
_BX_RAW: int | None = _recover_x(_BY, 0)
assert _BX_RAW is not None
_BASE_POINT: _Point = (_BX_RAW, _BY, 1, (_BX_RAW * _BY) % _P)


def _clamp_scalar(digest_prefix: bytes) -> int:
    arr = bytearray(digest_prefix[:32])
    arr[0] &= 248
    arr[31] &= 127
    arr[31] |= 64
    return int.from_bytes(arr, "little")


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def b64url_encode(raw: bytes) -> str:
    """Encode raw bytes as unpadded RFC 4648 base64url ASCII text."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64url_decode(encoded: str) -> bytes:
    """Decode strict unpadded RFC 4648 base64url ASCII text."""
    if not isinstance(encoded, str):
        raise Ed25519Error("base64url input must be a string")
    if not _B64URL_RE.fullmatch(encoded):
        raise Ed25519Error("base64url string contains invalid characters or padding")
    if len(encoded) % 4 == 1:
        raise Ed25519Error("base64url string has invalid length")
    pad = "=" * (-len(encoded) % 4)
    try:
        decoded = base64.urlsafe_b64decode((encoded + pad).encode("ascii"))
    except ValueError as exc:
        raise Ed25519Error(f"invalid base64url encoding: {exc}") from exc
    if b64url_encode(decoded) != encoded:
        raise Ed25519Error("base64url string is non-canonical")
    return decoded


def public_key_from_seed(seed: bytes) -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte private seed."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise Ed25519Error("Ed25519 private seed must be exactly 32 bytes")
    digest = _sha512(bytes(seed))
    a = _clamp_scalar(digest)
    return _encode_point(_scalar_mult(a, _BASE_POINT))


def generate_keypair(seed: bytes | None = None) -> tuple[bytes, bytes]:
    """Generate an Ed25519 ``(private_seed_32b, public_key_32b)`` pair."""
    priv = os.urandom(32) if seed is None else bytes(seed)
    if len(priv) != 32:
        raise Ed25519Error("Ed25519 private seed must be exactly 32 bytes")
    pub = public_key_from_seed(priv)
    return (priv, pub)


def sign(private_seed: bytes, message: bytes) -> bytes:
    """Sign ``message`` using RFC 8032 Ed25519, returning a 64-byte signature."""
    if not isinstance(private_seed, (bytes, bytearray)) or len(private_seed) != 32:
        raise Ed25519Error("Ed25519 private seed must be exactly 32 bytes")
    if not isinstance(message, (bytes, bytearray)):
        raise Ed25519Error("message must be bytes")
    msg = bytes(message)
    h = _sha512(bytes(private_seed))
    a = _clamp_scalar(h)
    prefix = h[32:]
    pub_bytes = _encode_point(_scalar_mult(a, _BASE_POINT))

    r_digest = _sha512(prefix + msg)
    r = int.from_bytes(r_digest, "little") % _L
    r_encoded = _encode_point(_scalar_mult(r, _BASE_POINT))

    k_digest = _sha512(r_encoded + pub_bytes + msg)
    k = int.from_bytes(k_digest, "little") % _L
    s = (r + k * a) % _L
    return r_encoded + s.to_bytes(32, "little")


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature strictly (rejects non-canonical R, A, or S >= L)."""
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
        return False
    if not isinstance(message, (bytes, bytearray)):
        return False
    if not isinstance(signature, (bytes, bytearray)) or len(signature) != 64:
        return False

    pub_bytes = bytes(public_key)
    sig_bytes = bytes(signature)
    msg = bytes(message)

    a_pt = _decode_point(pub_bytes)
    if a_pt is None or _is_low_order_point(a_pt):
        return False
    r_encoded = sig_bytes[:32]
    r_pt = _decode_point(r_encoded)
    if r_pt is None or _is_low_order_point(r_pt):
        return False
    s = int.from_bytes(sig_bytes[32:], "little")
    if s >= _L:
        return False

    k = int.from_bytes(_sha512(r_encoded + pub_bytes + msg), "little") % _L
    lhs = _scalar_mult(s, _BASE_POINT)
    rhs = _point_add(r_pt, _scalar_mult(k, a_pt))
    # Cofactor-8 verification equation per RFC 8032 Section 5.1.7.
    return _point_equal(_scalar_mult(8, lhs), _scalar_mult(8, rhs))


def public_key_to_jwk(public_key: bytes) -> dict[str, str]:
    """Export a 32-byte Ed25519 public key as an RFC 8037 OKP JWK."""
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
        raise Ed25519Error("Ed25519 public key must be exactly 32 bytes")
    pt = _decode_point(bytes(public_key))
    if pt is None or _is_low_order_point(pt):
        raise Ed25519Error("Invalid or low-order torsion Ed25519 public key point encoding")
    return {
        "kty": "OKP",
        "crv": "Ed25519",
        "x": b64url_encode(bytes(public_key)),
    }


def jwk_to_public_key(jwk: Mapping[str, Any]) -> bytes:
    """Validate and decode an RFC 8037 Ed25519 public JWK to 32 raw bytes."""
    if not isinstance(jwk, Mapping):
        raise Ed25519Error("JWK must be a JSON object")
    if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
        raise Ed25519Error("JWK must have kty='OKP' and crv='Ed25519'")
    if "d" in jwk:
        raise Ed25519Error("Public JWK must not contain private field 'd'")
    x = jwk.get("x")
    if not isinstance(x, str):
        raise Ed25519Error("JWK 'x' must be a base64url string")
    raw = b64url_decode(x)
    if len(raw) != 32:
        raise Ed25519Error("JWK 'x' is not a valid 32-byte Ed25519 public key")
    pt = _decode_point(raw)
    if pt is None or _is_low_order_point(pt):
        raise Ed25519Error("JWK 'x' is an invalid or low-order torsion Ed25519 public key")
    return raw


def jwk_fingerprint_sha256(jwk: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex fingerprint over the canonical public JWK."""
    pub = jwk_to_public_key(jwk)
    canonical = public_key_to_jwk(pub)
    payload = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sign_b64url(private_seed: bytes, message: bytes) -> str:
    """Sign ``message`` and return an unpadded base64url Ed25519 signature."""
    return b64url_encode(sign(private_seed, message))


def verify_b64url(public_jwk: Mapping[str, Any], message: bytes, signature_b64url: str) -> bool:
    """Verify an unpadded base64url Ed25519 signature against an OKP JWK."""
    try:
        pub = jwk_to_public_key(public_jwk)
        sig = b64url_decode(signature_b64url)
    except Ed25519Error:
        return False
    return verify(pub, message, sig)
