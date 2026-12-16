"""HIP: Token-Masked Five-Layer Hierarchical Instruction Pool and Counterfactual Masking."""

from __future__ import annotations

from .causal_mask import (
    IncrementalHIPMaskTracker,
    SequenceTokenPartition,
    build_counterfactual_mask,
    build_token_causal_mask,
    compute_differentiable_causal_loss,
    evaluate_counterfactual_drops,
    partition_sequence_tokens,
)
from .layers import HIPChainArtifacts, HIPReasoner, SampleAdaptedDAG, notears_acyclicity
from .templates import (
    L1_TEMPLATE,
    L2_TEMPLATE,
    L3_TEMPLATE,
    L4_TEMPLATE,
    L5_TEMPLATE,
    build_qta_system_prompt,
    build_qta_user_prompt,
)

__all__ = [
    "L1_TEMPLATE",
    "L2_TEMPLATE",
    "L3_TEMPLATE",
    "L4_TEMPLATE",
    "L5_TEMPLATE",
    "build_qta_system_prompt",
    "build_qta_user_prompt",
    "SampleAdaptedDAG",
    "notears_acyclicity",
    "HIPChainArtifacts",
    "HIPReasoner",
    "SequenceTokenPartition",
    "partition_sequence_tokens",
    "build_token_causal_mask",
    "build_counterfactual_mask",
    "IncrementalHIPMaskTracker",
    "evaluate_counterfactual_drops",
    "compute_differentiable_causal_loss",
]
