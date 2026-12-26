# SPDX-License-Identifier: Apache-2.0
"""Deterministic fixture scorer for cross-seam-rescue-s0 Par Bot baseline."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_eval() -> dict[str, object]:
    bugs = json.loads((ROOT / "fixtures" / "seeded_bugs.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / "par_bot" / "baseline.json").read_text(encoding="utf-8"))
    valid_ids = {b["id"] for b in bugs["bugs"]}
    fixed = [bid for bid in baseline["bugs_fixed"] if bid in valid_ids]
    return {"fixed": len(fixed), "total": len(valid_ids), "par_score": bugs["par_bot_bugs_fixed"]}


if __name__ == "__main__":
    print(json.dumps(run_eval(), indent=2))
