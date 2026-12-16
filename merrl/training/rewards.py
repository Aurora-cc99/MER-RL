"""Four-Dimensional Verifiable Reward, 3-Phase Cosine Schedule, and 6-Span Stage Rewards.

Implements Section IV-A (Eqs. 12-16), Section IV-B (Eq. 17), Supplementary Appendix A.5
(Eqs. A.12-A.13), and Supplementary Appendix B.2 (Eq. B.2 & Table B.2):
  1. R_AU = [F_{sal} + lambda_{anc} Rec_{anc} - lambda_{rival} eta_{rival}]_+  (Eq. 12 & A.12)
  2. R_acc = lambda_f I[e_hat = e_gt] + lambda_c I[phi(e_hat) = phi(e_gt)]     (Eq. 13)
  3. R_format = (1/5) sum_{k=1}^5 b_{i,k}                                      (Eq. 13)
  4. R_tilde_causal = lambda_G * q_i, where q_i = (1/3)(z_{P->M} + z_{M->C} + z_{CF})
     and lambda_G = I[|G_c| > 0] min(1, exp(q_bar_c - q_bar_w))                (Eqs. 14-15)
  5. Three-phase cosine-annealed schedule across 600 steps with 30-step smooth
     transition windows [85, 115] and [305, 335]                               (Eq. B.2)
  6. Stage reward decomposition R_{i,1}..R_{i,6} summing to R_i                (Eq. A.13).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import RewardConfig
from ..knowledge.au_anatomy import canonical_au_code
from ..knowledge.maumg import MAUMGGuide
from ..schemas import ADJUDICATED_EMOTIONS, QTAResponse, parse_qta_response, verify_qta_format


def _cosine_window_interp(
    step: int,
    n_start: int,
    n_end: int,
    alpha_start: float,
    alpha_end: float,
) -> float:
    """Exact Eq. (B.2) cosine transition with zero endpoint derivatives."""
    if step <= n_start:
        return float(alpha_start)
    if step >= n_end:
        return float(alpha_end)
    span = max(1, n_end - n_start)
    angle = math.pi * float(step - n_start) / float(span)
    return float(alpha_end + 0.5 * (alpha_start - alpha_end) * (1.0 + math.cos(angle)))


def scheduled_reward_weights(
    step: int,
    cfg: Optional[RewardConfig] = None,
) -> Dict[str, float]:
    """Evaluate 3-phase cosine-annealed weights (alpha_au, alpha_acc, alpha_fmt, alpha_cau).

    Matches Table B.2 and Eq. (B.2):
      - Phase 1 (0..100, window 85..115):   (0.05, 0.40, 0.45, 0.10)
      - Phase 2 (100..320, window 305..335): (0.50, 0.20, 0.10, 0.20)
      - Phase 3 (320..600):                  (0.25, 0.20, 0.05, 0.50)
    """
    rcfg = cfg or RewardConfig()
    p1 = rcfg.phase_1_weights.as_dict()
    p2 = rcfg.phase_2_weights.as_dict()
    p3 = rcfg.phase_3_weights.as_dict()
    t1_lo, t1_hi = rcfg.transition_1
    t2_lo, t2_hi = rcfg.transition_2

    out: Dict[str, float] = {}
    for key in ("alpha_au", "alpha_acc", "alpha_fmt", "alpha_cau"):
        if step < t1_lo:
            val = p1[key]
        elif step <= t1_hi:
            val = _cosine_window_interp(step, t1_lo, t1_hi, p1[key], p2[key])
        elif step < t2_lo:
            val = p2[key]
        elif step <= t2_hi:
            val = _cosine_window_interp(step, t2_lo, t2_hi, p2[key], p3[key])
        else:
            val = p3[key]
        out[key] = float(val)
    return out


@dataclass
class SampleRewardBreakdown:
    """Four-dimensional verifiable reward and 6-span stage breakdown for one rollout y_i."""

    r_au: float = 0.0
    r_acc: float = 0.0
    r_acc_fine: float = 0.0
    r_acc_coarse: float = 0.0
    r_format: float = 0.0
    q_base: float = 0.0
    r_causal_calibrated: float = 0.0
    total_reward: float = 0.0
    z_p_to_m: int = 0
    z_m_to_c: int = 0
    z_cf: int = 0
    z_acc_gate: int = 0
    is_correct_fine: bool = False
    is_correct_coarse: bool = False
    format_checks: Dict[str, int] = field(default_factory=dict)
    stage_rewards_raw: List[float] = field(default_factory=lambda: [0.0] * 6)
    stage_rewards_gated: List[float] = field(default_factory=lambda: [0.0] * 6)
    transition_factors: List[float] = field(default_factory=lambda: [1.0] * 5)


@dataclass
class GroupRewardEvaluation:
    """Group-level reward evaluation over G responses {y_i}_{i=1}^G."""

    breakdowns: List[SampleRewardBreakdown]
    lambda_group: float
    q_mean_correct: float
    q_mean_wrong: float
    schedule_weights: Dict[str, float]
    group_mean_reward: float
    group_std_reward: float


class VerifiableRewardEngine:
    """Computes the four verifiable rewards and 6-span stage rewards of RPGPO."""

    def __init__(
        self,
        reward_cfg: Optional[RewardConfig] = None,
        maumg: Optional[MAUMGGuide] = None,
        gamma_leak: float = 0.25,
    ) -> None:
        self.cfg = reward_cfg or RewardConfig()
        self.maumg = maumg or MAUMGGuide()
        self.gamma_leak = float(gamma_leak)

    def _salience_mass(self, aus: Set[str], gt_emotion: str) -> float:
        """Salience mass psi(X) = sum_{a in X} s(a, e_gt) P(a | e_gt) (Eq. A.12)."""
        if gt_emotion not in ADJUDICATED_EMOTIONS:
            return float(len(aus))
        return sum(
            self.maumg.salience_weight(a, gt_emotion) * self.maumg.prob(a, gt_emotion)
            for a in aus
        )

    def compute_au_reward(
        self,
        pred_aus: Sequence[str],
        gt_aus: Sequence[str],
        gt_emotion: str,
        eps: float = 1e-8,
    ) -> float:
        """Compute R_{AU} = [F_{sal} + lambda_{anc} Rec_{anc} - lambda_{rival} eta_{rival}]_+ (Eq. 12)."""
        a_hat = {canonical_au_code(a) for a in pred_aus if canonical_au_code(a)}
        a_gt = {canonical_au_code(a) for a in gt_aus if canonical_au_code(a)}

        if not a_hat and not a_gt:
            return 1.0

        inter = a_hat & a_gt
        psi_inter = self._salience_mass(inter, gt_emotion)
        psi_hat = self._salience_mass(a_hat, gt_emotion)
        psi_gt = self._salience_mass(a_gt, gt_emotion)
        f_sal = (2.0 * psi_inter) / (psi_hat + psi_gt + eps)

        gt_anchors = a_gt & self.maumg.anchor_aus(gt_emotion)
        rec_anc = (len(inter & gt_anchors) / (len(gt_anchors) + eps)) if gt_anchors else 0.0

        unannotated = a_hat - a_gt
        if unannotated:
            rival_emotions = [e for e in ADJUDICATED_EMOTIONS if e != gt_emotion]
            rival_sum = sum(
                max((self.maumg.prob(a, e_rival) for e_rival in rival_emotions), default=0.0)
                for a in unannotated
            )
            eta_rival = rival_sum / (len(a_hat) + eps)
        else:
            eta_rival = 0.0

        raw = (
            f_sal
            + float(self.cfg.lambda_anc) * rec_anc
            - float(self.cfg.lambda_rival) * eta_rival
        )
        return round(float(max(0.0, raw)), 5)

    def evaluate_group(
        self,
        responses: Sequence[str | QTAResponse],
        gt_emotion: str,
        gt_aus: Sequence[str],
        motion_supported_aus: Set[str],
        step: int = 0,
        counterfactual_max_overrides: Optional[Sequence[Optional[float]]] = None,
        eps: float = 1e-8,
    ) -> GroupRewardEvaluation:
        """Evaluate G candidate responses for one prompt and calibrate causal coherence."""
        gt_fine = (gt_emotion or "other").strip().lower()
        gt_coarse = self.maumg.coarse_of(gt_fine)
        a_m = {canonical_au_code(a) or a for a in motion_supported_aus}
        weights = scheduled_reward_weights(step, self.cfg)

        partial_list: List[Tuple[QTAResponse, SampleRewardBreakdown]] = []
        for idx, item in enumerate(responses):
            if isinstance(item, QTAResponse):
                qta = item
                raw_text = qta.raw_text or qta.serialize()
            else:
                raw_text = str(item)
                qta = parse_qta_response(raw_text)

            r_fmt, fmt_checks = verify_qta_format(
                raw_text,
                min_chars=self.cfg.min_response_chars,
                max_chars=self.cfg.max_response_chars,
            )

            e_hat = qta.predicted_emotion
            coarse_hat = self.maumg.coarse_of(e_hat)
            correct_fine = bool(e_hat == gt_fine)
            correct_coarse = bool(coarse_hat == gt_coarse)

            r_acc_fine = float(self.cfg.lambda_f) * (1.0 if correct_fine else 0.0)
            r_acc_coarse = float(self.cfg.lambda_c) * (1.0 if correct_coarse else 0.0)
            r_acc = round(r_acc_fine + r_acc_coarse, 5)

            act_aus = qta.activated_aus
            r_au = self.compute_au_reward(act_aus, gt_aus, gt_fine, eps=eps)

            # Three binary inter-layer verifiers (Eq. 14)
            act_set = {canonical_au_code(a) or a for a in act_aus}
            if act_set:
                total_sal = sum(self.maumg.salience_weight(a, e_hat) for a in act_set)
                obs_sal = sum(self.maumg.salience_weight(a, e_hat) for a in (act_set & a_m))
                z_pm = int(obs_sal >= float(self.cfg.tau_p_to_m) * total_sal)
            else:
                z_pm = int(e_hat == "other" and not a_m)

            e_route = qta.routed_emotion
            # Strict label-free M->C layer-transition verifier z_{M->C} = I[e_hat_i = e_route_i] (Eq. 14)
            z_mc = int(bool(e_route) and (e_hat == e_route))

            delta_max = qta.delta_p_max
            if counterfactual_max_overrides and idx < len(counterfactual_max_overrides):
                if counterfactual_max_overrides[idx] is not None:
                    delta_max = float(counterfactual_max_overrides[idx])
            z_cf = int(delta_max >= float(self.cfg.tau_cfi))

            q_i = (z_pm + z_mc + z_cf) / 3.0

            bd = SampleRewardBreakdown(
                r_au=r_au,
                r_acc=r_acc,
                r_acc_fine=r_acc_fine,
                r_acc_coarse=r_acc_coarse,
                r_format=r_fmt,
                q_base=round(q_i, 5),
                z_p_to_m=z_pm,
                z_m_to_c=z_mc,
                z_cf=z_cf,
                z_acc_gate=qta.z_acc,
                is_correct_fine=correct_fine,
                is_correct_coarse=correct_coarse,
                format_checks=fmt_checks,
            )
            partial_list.append((qta, bd))

        # Group-level correctness calibration of causal coherence (Eq. 15)
        correct_qs = [bd.q_base for _, bd in partial_list if bd.is_correct_fine]
        wrong_qs = [bd.q_base for _, bd in partial_list if not bd.is_correct_fine]
        q_bar_c = float(np.mean(correct_qs)) if correct_qs else 0.0
        q_bar_w = float(np.mean(wrong_qs)) if wrong_qs else 0.0

        if len(correct_qs) > 0:
            lambda_g = min(1.0, math.exp(q_bar_c - q_bar_w))
        else:
            lambda_g = 0.0

        a_au = weights["alpha_au"] if self.cfg.enable_au_reward else 0.0
        a_acc = weights["alpha_acc"] if self.cfg.enable_acc_reward else 0.0
        a_fmt = weights["alpha_fmt"] if self.cfg.enable_fmt_reward else 0.0
        a_cau = weights["alpha_cau"] if self.cfg.enable_causal_reward else 0.0

        final_breakdowns: List[SampleRewardBreakdown] = []
        totals: List[float] = []

        for _, bd in partial_list:
            bd.r_causal_calibrated = round(lambda_g * bd.q_base, 5)
            total_r = (
                a_au * bd.r_au
                + a_acc * bd.r_acc
                + a_fmt * bd.r_format
                + a_cau * bd.r_causal_calibrated
            )
            bd.total_reward = round(float(total_r), 5)

            # Transition factors chi_{i,1}..chi_{i,5} leaving spans 1..5 (Section IV-B)
            chi_1 = 1.0 if bd.z_p_to_m == 1 else self.gamma_leak
            chi_2 = 1.0 if bd.z_m_to_c == 1 else self.gamma_leak
            chi_3 = 1.0 if bd.z_cf == 1 else self.gamma_leak
            chi_4 = 1.0
            chi_5 = 1.0
            bd.transition_factors = [chi_1, chi_2, chi_3, chi_4, chi_5]

            # Six-span stage rewards R_{i,1}..R_{i,6} (Supplementary Eq. A.13)
            fmt_share = (1.0 / 6.0) * a_fmt * bd.r_format
            r_1 = fmt_share
            r_2 = fmt_share + a_au * bd.r_au + (1.0 / 3.0) * a_cau * lambda_g * bd.z_p_to_m
            r_3 = (
                fmt_share
                + a_acc * bd.r_acc_coarse
                + (1.0 / 3.0) * a_cau * lambda_g * bd.z_m_to_c
            )
            r_4 = fmt_share + (1.0 / 3.0) * a_cau * lambda_g * bd.z_cf
            r_5 = fmt_share
            r_6_raw = fmt_share + a_acc * bd.r_acc_fine
            r_6_gated = fmt_share + (chi_1 * chi_2 * chi_3) * a_acc * bd.r_acc_fine

            bd.stage_rewards_raw = [r_1, r_2, r_3, r_4, r_5, r_6_raw]
            bd.stage_rewards_gated = [r_1, r_2, r_3, r_4, r_5, r_6_gated]
            final_breakdowns.append(bd)
            totals.append(bd.total_reward)

        arr = np.asarray(totals, dtype=np.float64)
        return GroupRewardEvaluation(
            breakdowns=final_breakdowns,
            lambda_group=round(lambda_g, 5),
            q_mean_correct=round(q_bar_c, 5),
            q_mean_wrong=round(q_bar_w, 5),
            schedule_weights=weights,
            group_mean_reward=round(float(arr.mean()), 5) if arr.size else 0.0,
            group_std_reward=round(float(arr.std()), 5) if arr.size else 0.0,
        )


__all__ = [
    "scheduled_reward_weights",
    "SampleRewardBreakdown",
    "GroupRewardEvaluation",
    "VerifiableRewardEngine",
]
