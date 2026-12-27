# SPDX-License-Identifier: Apache-2.0
"""Tier-1 batched PR heat manifest and domain-separated Merkle envelope helpers."""

from .collect_heat import collect_batch_heat
from .manifest import (
    BATCH_HEAT_KIND,
    LEAF_DOMAIN_PREFIX,
    MAX_HEAT_BATCH_SIZE,
    MIN_HEAT_BATCH_SIZE,
    NODE_DOMAIN_PREFIX,
    SCHEMA_VERSION,
    VALID_EVAL_MODES,
    VALID_WEIGHT_CLASSES,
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
from .submit_batch import (
    BatchSubmitError,
    load_and_compress_manifest,
    mint_oidc_jwt,
    normalize_hub_url,
    post_batch_attestation,
)

__all__ = [
    "BATCH_HEAT_KIND",
    "BatchHeatEntry",
    "BatchHeatError",
    "BatchSubmitError",
    "LEAF_DOMAIN_PREFIX",
    "MAX_HEAT_BATCH_SIZE",
    "MIN_HEAT_BATCH_SIZE",
    "NODE_DOMAIN_PREFIX",
    "SCHEMA_VERSION",
    "VALID_EVAL_MODES",
    "VALID_WEIGHT_CLASSES",
    "build_batch_heat_envelope",
    "canonical_json_bytes",
    "collect_batch_heat",
    "compute_merkle_tree",
    "hash_leaf",
    "hash_node",
    "load_and_compress_manifest",
    "mint_oidc_jwt",
    "normalize_hub_url",
    "post_batch_attestation",
    "verify_batch_heat_envelope",
    "verify_merkle_proof",
]
