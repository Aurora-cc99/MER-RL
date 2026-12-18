from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CGPRConfig
from ..knowledge.maumg import MAUMGGuide
from .rpgpo import GroupRolloutBatch, RolloutTrajectory


@dataclass
class CGPRPair:

    pair_id: str
    verified: RolloutTrajectory
    rejected: RolloutTrajectory
    delta_q: float
    shared_anchor_priority: bool = False


def mine_cross_group_pairs(
    groups: Sequence[GroupRolloutBatch],
    prioritize_shared_anchors: bool = True,
    max_pairs: int = 4096,
    maumg: Optional[MAUMGGuide] = None,
) -> List[CGPRPair]:
    if max_pairs <= 0:
        return []
    guide = maumg or MAUMGGuide()
    verified = []
    rejected = defaultdict(deque)
    anchors = {}
    for group_id, group in enumerate(groups):
        for traj in group.trajectories:
            emotion = traj.gt_emotion
            if emotion not in anchors:
                anchors[emotion] = guide.anchor_aus(emotion)
            bd = traj.reward
            passes = bd.z_acc_gate == 1 or bd.q_base == 1.0
            if bd.is_correct_fine and passes and bd.r_format >= 0.8:
                verified.append((group_id, traj))
            elif not bd.is_correct_fine or not passes:
                rejected[(emotion, bd.q_base)].append((group_id, traj))

    pairs = []
    for group_id, pos in verified:
        target = pos.gt_emotion

        def rank(key):
            emotion, coherence = key
            shared = bool(anchors[target] & anchors[emotion])
            return (bool(target) and target == emotion, prioritize_shared_anchors and shared, -coherence)

        for key in sorted(rejected, key=rank, reverse=True):
            pool = rejected[key]
            for _ in range(len(pool)):
                other_id, neg = pool[0]
                pool.rotate(-1)
                if other_id != group_id:
                    break
            else:
                continue
            pairs.append(CGPRPair(
                pair_id=f"cgpr_{len(pairs):05d}",
                verified=pos,
                rejected=neg,
                delta_q=max(0.0, pos.reward.q_base - neg.reward.q_base),
                shared_anchor_priority=bool(anchors[target] & anchors[neg.gt_emotion]),
            ))
            break

    if prioritize_shared_anchors:
        pairs.sort(key=lambda p: (
            p.verified.gt_emotion != p.rejected.gt_emotion,
            not p.shared_anchor_priority,
            -p.delta_q,
        ))
    return pairs[:max_pairs]


def compute_cgpr_loss(
    pos_cur_logprobs: Sequence[torch.Tensor],
    pos_frozen_rpgpo_logprobs: Sequence[torch.Tensor],
    neg_cur_logprobs: Sequence[torch.Tensor],
    neg_frozen_rpgpo_logprobs: Sequence[torch.Tensor],
    delta_qs: Sequence[float],
    cfg: Optional[CGPRConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ccfg = cfg or CGPRConfig()
    if not pos_cur_logprobs:
        raise ValueError("Empty pair batch passed to compute_cgpr_loss.")

    if any(len(xs) != len(pos_cur_logprobs) for xs in (
        pos_frozen_rpgpo_logprobs, neg_cur_logprobs, neg_frozen_rpgpo_logprobs, delta_qs
    )):
        raise ValueError("CGPR requires one frozen response per live response and one gap per pair.")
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
        for cur, ref in ((pos_cur, pos_ref), (neg_cur, neg_ref)):
            if cur.ndim != 1 or not cur.numel() or cur.shape != ref.shape:
                raise ValueError("CGPR log probabilities must match each response token by token.")
        rho_pos = (pos_cur.float() - pos_ref.detach().to(device=device, dtype=torch.float32)).mean()
        rho_neg = (neg_cur.float() - neg_ref.detach().to(device=device, dtype=torch.float32)).mean()
        logit = float(ccfg.beta_cgpr) * (rho_pos - rho_neg)
        weight = 1.0 + float(ccfg.gamma_m) * max(0.0, float(dq))
        loss_i = -weight * F.logsigmoid(logit)
        pair_losses.append(loss_i)
        margins.append(float((rho_pos - rho_neg).detach().item()))

    loss = torch.stack(pair_losses).mean()
    acc = sum(1 for m in margins if m > 0.0) / float(len(margins))
    stats = {
        "loss_cgpr": float(loss.detach().item()),
        "mean_log_ratio_margin": round(sum(margins) / len(margins), 5),
        "preference_accuracy": round(acc, 4),
    }
    return loss, stats


class CGPRTrainer:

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
        n = len(batch_pairs)
        if not n or len(frozen_pos_lps) != n or len(frozen_neg_lps) != n:
            raise ValueError("Each pair requires two frozen responses.")
        self.optimizer.zero_grad()
        totals = defaultdict(float)
        for pair, frozen_pos, frozen_neg in zip(batch_pairs, frozen_pos_lps, frozen_neg_lps):
            loss, stats = compute_cgpr_loss(
                [self.logprob_evaluator(pair.verified)], [frozen_pos],
                [self.logprob_evaluator(pair.rejected)], [frozen_neg],
                [pair.delta_q], self.cfg,
            )
            (loss / n).backward()
            for key, value in stats.items():
                totals[key] += value / n
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.cfg.grad_clip)
        self.optimizer.step()
        return dict(totals)


__all__ = [
    "CGPRPair",
    "mine_cross_group_pairs",
    "compute_cgpr_loss",
    "CGPRTrainer",
]
