"""Training pipeline for MER-RL: Token-Masked SFT, 4D Verifiable Rewards, RPGPO, and CGPR."""

from __future__ import annotations

from .cgpr import CGPRPair, CGPRTrainer, compute_cgpr_loss, mine_cross_group_pairs
from .protocols import FoldRunSummary, ProtocolRunner
from .rewards import (
    GroupRewardEvaluation,
    SampleRewardBreakdown,
    VerifiableRewardEngine,
    scheduled_reward_weights,
)
from .rpgpo import (
    GroupRolloutBatch,
    MERRLPolicyRolloutEngine,
    RLPromptSample,
    RolloutTrajectory,
    RPGPOTrainer,
    compute_rpgpo_loss,
    compute_stage_preference_advantages,
)
from .sft import MERRLSFTSystem, SFTBatchInputs, TokenMaskedSFTTrainer

__all__ = [
    "SampleRewardBreakdown",
    "GroupRewardEvaluation",
    "VerifiableRewardEngine",
    "scheduled_reward_weights",
    "SFTBatchInputs",
    "MERRLSFTSystem",
    "TokenMaskedSFTTrainer",
    "RLPromptSample",
    "RolloutTrajectory",
    "GroupRolloutBatch",
    "MERRLPolicyRolloutEngine",
    "compute_stage_preference_advantages",
    "compute_rpgpo_loss",
    "RPGPOTrainer",
    "CGPRPair",
    "mine_cross_group_pairs",
    "compute_cgpr_loss",
    "CGPRTrainer",
    "FoldRunSummary",
    "ProtocolRunner",
]
