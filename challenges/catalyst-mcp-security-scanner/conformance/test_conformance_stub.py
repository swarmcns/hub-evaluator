# SPDX-License-Identifier: Apache-2.0
"""Conformance test stub for catalyst-mcp-security-scanner."""

from __future__ import annotations

import json
from pathlib import Path

SPEC_PATH = Path(__file__).resolve().parents[1] / "spec" / "SCANNER_SPEC.md"


def test_spec_exists_and_names_conformance_requirements() -> None:
    text = SPEC_PATH.read_text(encoding="utf-8")
    assert "BiDi" in text
    assert "U+E0000..U+E007F" in text
    assert "deterministic JSON report" in text


def test_sample_manifest_fixture_valid_json() -> None:
    sample = json.dumps({"mcpServers": {"example": {"command": "node", "args": ["server.js"]}}})
    parsed = json.loads(sample)
    assert "mcpServers" in parsed
