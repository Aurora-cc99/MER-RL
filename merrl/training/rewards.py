from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from ..config import RewardConfig
from ..knowledge.au_anatomy import canonical_au_code
from ..knowledge.maumg import MAUMGGuide
from ..schemas import ADJUDICATED_EMOTIONS, ALL_FINE_EMOTIONS, QTAResponse, parse_qta_response, verify_qta_format


def _cosine_window_interp(
    step: int,
    n_start: int,
    n_end: int,
    alpha_start: float,
    alpha_end: float,
) -> float:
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

    breakdowns: List[SampleRewardBreakdown]
    lambda_group: float
    q_mean_correct: float
    q_mean_wrong: float
    schedule_weights: Dict[str, float]
    group_mean_reward: float
    group_std_reward: float


class VerifiableRewardEngine:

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
        return max(0.0, raw)

    def evaluate_group(
        self,
        responses: Sequence[str | QTAResponse],
        gt_emotion: str,
        gt_aus: Sequence[str],
        motion_supported_aus: Set[str],
        step: int = 0,
        counterfactual_max_overrides: Optional[Sequence[Optional[float]]] = None,
        eps: float = 1e-8,
        routed_emotions: Optional[Sequence[str]] = None,
        acceptance_gates: Optional[Sequence[int]] = None,
    ) -> GroupRewardEvaluation:
        for values in (counterfactual_max_overrides, routed_emotions, acceptance_gates):
            if values is not None and len(values) != len(responses):
                raise ValueError("One verification result is required per response.")
        gt_fine = (gt_emotion or "other").strip().lower()
        gt_coarse = self.maumg.coarse_of(gt_fine)
        a_m = {canonical_au_code(a) or a for a in motion_supported_aus}
        weights = scheduled_reward_weights(step, self.cfg)

        breakdowns: List[SampleRewardBreakdown] = []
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
            valid_answer = str(qta.answer.get("emotion", "")).strip().lower() in ALL_FINE_EMOTIONS
            correct_fine = valid_answer and e_hat == gt_fine
            correct_coarse = valid_answer and coarse_hat == gt_coarse

            r_acc_fine = float(self.cfg.lambda_f) * (1.0 if correct_fine else 0.0)
            r_acc_coarse = float(self.cfg.lambda_c) * (1.0 if correct_coarse else 0.0)
            r_acc = r_acc_fine + r_acc_coarse

            act_aus = qta.activated_aus
            r_au = self.compute_au_reward(act_aus, gt_aus, gt_fine, eps=eps)

            act_set = {canonical_au_code(a) or a for a in act_aus}
            if not valid_answer:
                z_pm = 0
            elif act_set:
                salience = {
                    a: 0.1 if e_hat == "other" else self.maumg.salience_weight(a, e_hat)
                    for a in act_set
                }
                total_sal = math.fsum(salience.values())
                obs_sal = math.fsum(salience[a] for a in act_set & a_m)
                z_pm = int(total_sal > 0 and obs_sal >= float(self.cfg.tau_p_to_m) * total_sal)
            else:
                z_pm = int(e_hat == "other" and not a_m)

            route = routed_emotions[idx] if routed_emotions is not None else qta.routed_emotion
            z_mc = int(valid_answer and route in ADJUDICATED_EMOTIONS and e_hat == route)

            measured = counterfactual_max_overrides[idx] if counterfactual_max_overrides is not None else None
            delta_max = qta.delta_p_max if measured is None else float(measured)
            z_cf = int(valid_answer and bool(qta.path_aus) and self.cfg.tau_cfi <= delta_max <= 1.0)
            accepted = acceptance_gates[idx] if acceptance_gates is not None else qta.z_acc
            q_i = (z_pm + z_mc + z_cf) / 3.0

            bd = SampleRewardBreakdown(
                r_au=r_au,
                r_acc=r_acc,
                r_acc_fine=r_acc_fine,
                r_acc_coarse=r_acc_coarse,
                r_format=r_fmt,
                q_base=q_i,
                z_p_to_m=z_pm,
                z_m_to_c=z_mc,
                z_cf=z_cf,
                z_acc_gate=int(accepted == 1 and z_mc and z_cf),
                is_correct_fine=correct_fine,
                is_correct_coarse=correct_coarse,
                format_checks=fmt_checks,
            )
            breakdowns.append(bd)

        correct_qs = [bd.q_base for bd in breakdowns if bd.is_correct_fine]
        wrong_qs = [bd.q_base for bd in breakdowns if not bd.is_correct_fine]
        q_bar_c = float(np.mean(correct_qs)) if correct_qs else 0.0
        q_bar_w = float(np.mean(wrong_qs)) if wrong_qs else 0.0

        if not correct_qs:
            lambda_g = 0.0
        elif not wrong_qs:
            lambda_g = 1.0
        else:
            lambda_g = min(1.0, math.exp(q_bar_c - q_bar_w))

        a_au = weights["alpha_au"] if self.cfg.enable_au_reward else 0.0
        a_acc = weights["alpha_acc"] if self.cfg.enable_acc_reward else 0.0
        a_fmt = weights["alpha_fmt"] if self.cfg.enable_fmt_reward else 0.0
        a_cau = weights["alpha_cau"] if self.cfg.enable_causal_reward else 0.0

        totals: List[float] = []

        for bd in breakdowns:
            bd.r_causal_calibrated = lambda_g * bd.q_base
            total_r = (
                a_au * bd.r_au
                + a_acc * bd.r_acc
                + a_fmt * bd.r_format
                + a_cau * bd.r_causal_calibrated
            )
            bd.total_reward = float(total_r)

            chi_1 = 1.0 if bd.z_p_to_m == 1 else self.gamma_leak
            chi_2 = 1.0 if bd.z_m_to_c == 1 else self.gamma_leak
            chi_3 = 1.0 if bd.z_cf == 1 else self.gamma_leak
            chi_4 = 1.0
            chi_5 = 1.0
            bd.transition_factors = [chi_1, chi_2, chi_3, chi_4, chi_5]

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
            totals.append(bd.total_reward)

        arr = np.asarray(totals, dtype=np.float64)
        return GroupRewardEvaluation(
            breakdowns=breakdowns,
            lambda_group=lambda_g,
            q_mean_correct=q_bar_c,
            q_mean_wrong=q_bar_w,
            schedule_weights=weights,
            group_mean_reward=float(arr.mean()) if arr.size else 0.0,
            group_std_reward=float(arr.std()) if arr.size else 0.0,
        )


__all__ = [
    "scheduled_reward_weights",
    "SampleRewardBreakdown",
    "GroupRewardEvaluation",
    "VerifiableRewardEngine",
]
