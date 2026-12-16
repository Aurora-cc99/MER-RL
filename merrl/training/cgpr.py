"""Cross-Group Preference Refinement (CGPR).

Implements Section IV-C (Eq. 21) and Supplementary Table B.3:
  - Addresses homogeneous rollout groups on shared-anchor emotions ({disgust, anger, fear}
    on {AU4, AU7} and {happiness, contempt} on {AU12}) where within-group preference
    residuals become small.
  - Pairs a verified response y^+ (passing acceptance gate z_{acc} = 1 of Eq. 7 and matching
    e_{gt}) with a rejected response y^- mined across sampling groups, optimizing:
      L_{pref}(theta) = -E[ (1 + gamma_m Delta_q) log sigma(beta_{pref} (rho_theta(y^+) - rho_theta(y^-))) ]
    over 400 steps (16 pairs/batch, lr = 2e-6, beta_{pref} = 0.1, gamma_m = 0.15) against
    the frozen RPGPO policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CGPRConfig
from .rpgpo import GroupRolloutBatch, RolloutTrajectory

SHARED_ANCHOR_CLUSTERS = (
    frozenset({"disgust", "anger", "fear"}),
    frozenset({"happiness", "contempt"}),
    frozenset({"sadness", "repression"}),
)


def _in_shared_anchor_cluster(emotion: str) -> bool:
    emo = (emotion or "").strip().lower()
    return any(emo in cluster for cluster in SHARED_ANCHOR_CLUSTERS)


@dataclass
class CGPRPair:
    """Verified-rejected response pair (y^+, y^-) mined across rollout groups."""

    pair_id: str
    verified: RolloutTrajectory
    rejected: RolloutTrajectory
    delta_q: float
    shared_anchor_priority: bool = False


def mine_cross_group_pairs(
    groups: Sequence[GroupRolloutBatch],
    prioritize_shared_anchors: bool = True,
    max_pairs: int = 4096,
) -> List[CGPRPair]:
    """Mine cross-group verified (y^+) and rejected (y^-) trajectory pairs (Section IV-C)."""
    verified_pool: List[Tuple[str, RolloutTrajectory]] = []
    rejected_pool: List[Tuple[str, RolloutTrajectory]] = []

    for grp in groups:
        for traj in grp.trajectories:
            bd = traj.reward
            is_verified = (
                bd.is_correct_fine
                and (bd.z_acc_gate == 1 or (bd.z_p_to_m == 1 and bd.z_m_to_c == 1 and bd.z_cf == 1))
                and bd.r_format >= 0.8
            )
            if is_verified:
                verified_pool.append((grp.prompt_id, traj))
            elif (not bd.is_correct_fine) or (bd.z_acc_gate == 0 and bd.q_base < 1.0):
                rejected_pool.append((grp.prompt_id, traj))

    pairs: List[CGPRPair] = []
    if not verified_pool or not rejected_pool:
        return pairs

    for v_idx, (v_group_id, y_pos) in enumerate(verified_pool):
        # Prefer rejected trajectories from OTHER groups (cross-group pairing) targeting same/cluster emotion
        candidates = [
            (r_group_id, y_neg)
            for r_group_id, y_neg in rejected_pool
            if r_group_id != v_group_id
        ]
        if not candidates:
            candidates = list(rejected_pool)

        # Rank rejected candidates: same gt_emotion or shared-anchor cluster first, larger coherence gap
        def _rank_key(entry: Tuple[str, RolloutTrajectory]) -> Tuple[int, int, float]:
            _, neg = entry
            same_emo = int(neg.gt_emotion == y_pos.gt_emotion and bool(y_pos.gt_emotion))
            same_cluster = int(
                any(
                    y_pos.gt_emotion in c and neg.gt_emotion in c
                    for c in SHARED_ANCHOR_CLUSTERS
                )
            )
            dq = y_pos.reward.q_base - neg.reward.q_base
            return (-same_emo, -same_cluster, -dq)

        candidates.sort(key=_rank_key)
        _, best_neg = candidates[v_idx % min(len(candidates), 4)]
        delta_q = max(0.0, float(y_pos.reward.q_base - best_neg.reward.q_base))
        is_shared = _in_shared_anchor_cluster(y_pos.gt_emotion)
        pairs.append(
            CGPRPair(
                pair_id=f"cgpr_{v_idx:05d}",
                verified=y_pos,
                rejected=best_neg,
                delta_q=round(delta_q, 5),
                shared_anchor_priority=is_shared,
            )
        )
        if len(pairs) >= max_pairs:
            break

    if prioritize_shared_anchors:
        pairs.sort(key=lambda p: (not p.shared_anchor_priority, -p.delta_q))
    return pairs


def compute_cgpr_loss(
    pos_cur_logprobs: Sequence[torch.Tensor],
    pos_frozen_rpgpo_logprobs: Sequence[torch.Tensor],
    neg_cur_logprobs: Sequence[torch.Tensor],
    neg_frozen_rpgpo_logprobs: Sequence[torch.Tensor],
    delta_qs: Sequence[float],
    cfg: Optional[CGPRConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact CGPR preference loss Eq. (21):

    L_{pref}(theta) = -E[ (1 + gamma_m * Delta_q) * log sigma(beta_{pref} * (rho_theta(y^+) - rho_theta(y^-))) ]
    where rho_theta(y) = (1 / |y|) sum_t log(pi_theta(y_t) / pi_{RPGPO}(y_t)).
    """
    ccfg = cfg or CGPRConfig()
    if not pos_cur_logprobs:
        raise ValueError("Empty pair batch passed to compute_cgpr_loss.")

    device = pos_cur_logprobs[0].device
    pair_losses: List[torch.Tensor] = []
    margins: List[float] = []

    for pos_cur, pos_ref, neg_cur, neg_ref, dq in zip(
        pos_cur_logprobs,
        pos_frozen_rpgpo_logprobs,
        neg_cur_logprobs,
        neg_frozen_rpgpo_logprobs,
        delta_qs,
    ):
        rho_pos = (pos_cur.float() - pos_ref.to(device=device, dtype=torch.float32)).mean()
        rho_neg = (neg_cur.float() - neg_ref.to(device=device, dtype=torch.float32)).mean()
        logit = float(ccfg.beta_pref) * (rho_pos - rho_neg)
        weight = 1.0 + float(ccfg.gamma_m) * max(0.0, float(dq))
        loss_i = -weight * F.logsigmoid(logit)
        pair_losses.append(loss_i)
        margins.append(float((rho_pos - rho_neg).detach().item()))

    loss = torch.stack(pair_losses).mean()
    acc = sum(1 for m in margins if m > 0.0) / float(len(margins))
    stats = {
        "loss_pref": float(loss.detach().item()),
        "mean_log_ratio_margin": round(sum(margins) / len(margins), 5),
        "preference_accuracy": round(acc, 4),
    }
    return loss, stats


class CGPRTrainer:
    """Optimizes Eq. (21) over mined cross-group pairs for 400 steps (Table B.3)."""

    def __init__(
        self,
        trainable_params: Sequence[nn.Parameter],
        logprob_evaluator: Callable[[RolloutTrajectory], torch.Tensor],
        cfg: Optional[CGPRConfig] = None,
    ) -> None:
        self.cfg = cfg or CGPRConfig()
        self.params = [p for p in trainable_params if p.requires_grad]
        self.logprob_evaluator = logprob_evaluator
        self.optimizer = torch.optim.AdamW(
            self.params, lr=self.cfg.learning_rate, weight_decay=0.0
        )

    def step(
        self,
        batch_pairs: Sequence[CGPRPair],
        frozen_pos_lps: Sequence[torch.Tensor],
        frozen_neg_lps: Sequence[torch.Tensor],
    ) -> Dict[str, float]:
        self.optimizer.zero_grad()
        pos_cur = [self.logprob_evaluator(p.verified) for p in batch_pairs]
        neg_cur = [self.logprob_evaluator(p.rejected) for p in batch_pairs]
        dqs = [p.delta_q for p in batch_pairs]

        loss, stats = compute_cgpr_loss(
            pos_cur_logprobs=pos_cur,
            pos_frozen_rpgpo_logprobs=frozen_pos_lps,
            neg_cur_logprobs=neg_cur,
            neg_frozen_rpgpo_logprobs=frozen_neg_lps,
            delta_qs=dqs,
            cfg=self.cfg,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.cfg.grad_clip)
        self.optimizer.step()
        return stats


__all__ = [
    "SHARED_ANCHOR_CLUSTERS",
    "CGPRPair",
    "mine_cross_group_pairs",
    "compute_cgpr_loss",
    "CGPRTrainer",
]
