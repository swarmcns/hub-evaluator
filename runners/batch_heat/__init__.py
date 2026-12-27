# SPDX-License-Identifier: Apache-2.0
"""Tier-1 batched PR heat manifest and domain-separated Merkle envelope helpers."""

from .manifest import (
    BATCH_HEAT_KIND,
    LEAF_DOMAIN_PREFIX,
    MAX_HEAT_BATCH_SIZE,
    MIN_HEAT_BATCH_SIZE,
    NODE_DOMAIN_PREFIX,
    SCHEMA_VERSION,
    VALID_EVAL_MODES,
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

__all__ = [
    "BATCH_HEAT_KIND",
    "BatchHeatEntry",
    "BatchHeatError",
    "LEAF_DOMAIN_PREFIX",
    "MAX_HEAT_BATCH_SIZE",
    "MIN_HEAT_BATCH_SIZE",
    "NODE_DOMAIN_PREFIX",
    "SCHEMA_VERSION",
    "VALID_EVAL_MODES",
    "build_batch_heat_envelope",
    "canonical_json_bytes",
    "compute_merkle_tree",
    "hash_leaf",
    "hash_node",
    "verify_batch_heat_envelope",
    "verify_merkle_proof",
]
