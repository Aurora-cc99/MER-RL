"""Five-Layer HIP Reasoning Engine, Sample-Adapted DAG, NOTEARS Acyclicity, and CF&MHV.

Implements Section III-C (Eqs. 2-8) and Supplementary Appendices A.3 & C.1-C.6:
  - L1 (Perception / P): Structured ROI motion observations + negative evidence retention
  - L2 (AU Mapping / M): Direction, magnitude, and coherence gating; w_a (Eq. 2);
    bilateral symmetry check; salience-weighted emotion support Sup(e) (Eq. 3)
  - L3 (Causal Routing / C): Anchor-gated coarse routing & fine routing (Eq. A.8);
    sample-adapted DAG W_{u,v} (Eq. 5); NOTEARS trace penalty h(W) (Eq. A.7);
    highest-scoring causal path P -> A_P
  - L4 (CF&MHV): Path authenticity S_auth (Eq. A.9); multi-hypothesis sufficiency,
    mutual exclusion, and path-deletion necessity (Eq. A.10); counterfactual drops Delta_a
    (Eq. 6); chain credibility S_CoT and acceptance gate z_acc (Eq. 7)
  - L5 (Metacognitive / MC): Prototype Jaccard S_proto (with laterality credit),
    confidence calibration S_conf (Eq. 8), and anatomical description.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import MERRLConfig
from ..evidence.expert_description import ExpertDescriptionAnalyzer
from ..knowledge.au_anatomy import (
    ALL_19_AUS,
    AU_ANATOMY,
    AU_PREFERRED_PHASE,
    SYMMETRIC_ROI_PAIRS,
    canonical_au_code,
    direction_fit,
    direction_fit_credibility,
)
from ..knowledge.maumg import COARSE_CANDIDATES, MAUMGGuide
from ..schemas import ADJUDICATED_EMOTIONS, PhaseROIMotionRecord, QTAResponse


def notears_acyclicity(w_adj: torch.Tensor) -> torch.Tensor:
    """Compute NOTEARS acyclicity trace h(W) = tr(exp(W o W)) - |V| (Eq. A.7).

    Zeroes diagonal self-loops and clamps squared entries for numerical stability;
    h(W) == 0 iff the directed graph is a DAG.
    """
    n_nodes = w_adj.shape[-1]
    eye = torch.eye(n_nodes, device=w_adj.device, dtype=w_adj.dtype)
    off_diag = w_adj * (1.0 - eye)
    # Mask out forbidden -inf sentinel edges (e.g. emotion -> AU edges <= -1e3)
    valid_edges = torch.where(off_diag < -100.0, torch.zeros_like(off_diag), off_diag)
    squared = (valid_edges * valid_edges).clamp(max=12.0)
    mat_exp = torch.linalg.matrix_exp(squared.float())
    trace = torch.diagonal(mat_exp, dim1=-2, dim2=-1).sum(dim=-1)
    return (trace - float(n_nodes)).clamp_min(0.0)


class SampleAdaptedDAG(nn.Module):
    """Learnable projections U_Q, U_K adapting prior W^{(0)} to masked token states f_u (Eq. 5)."""

    def __init__(self, hidden_dim: int = 256, dag_proj_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dag_proj_dim = int(dag_proj_dim)
        self.u_q = nn.Linear(self.hidden_dim, self.dag_proj_dim, bias=False)
        self.u_k = nn.Linear(self.hidden_dim, self.dag_proj_dim, bias=False)

    def forward(
        self,
        node_states: torch.Tensor,
        w_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute W_{u,v} = I[u != v] (W^{(0)}_{u,v} + (f_u U_Q)(f_v U_K)^T / sqrt(d_g)) (Eq. 5)."""
        q = self.u_q(node_states)
        k = self.u_k(node_states)
        scale = math.sqrt(max(1, self.dag_proj_dim))
        bilinear = torch.matmul(q, k.transpose(-1, -2)) / scale

        n_nodes = node_states.shape[-2]
        eye = torch.eye(n_nodes, device=node_states.device, dtype=node_states.dtype)
        off_mask = 1.0 - eye
        # Preserve -1e4 block on emotion -> AU row
        blocked = w_prior <= -100.0
        w = off_mask * (w_prior + bilinear)
        w = torch.where(blocked, w_prior, w)
        h_val = notears_acyclicity(w)
        return w, h_val


@dataclass
class HIPChainArtifacts:
    """Intermediate computational artifacts across L1-L5 for verification and loss/reward calculation."""

    qta: QTAResponse
    motion_supported_aus: Set[str]
    activated_aus: Set[str]
    au_weights: Dict[str, float]
    asymmetry_flags: Dict[str, Tuple[bool, str]]
    support_scores: Dict[str, float]
    e_coarse: str
    e_route: str
    d_route: float
    tier: int
    path_aus: List[str]
    w_matrix: np.ndarray
    h_w: float
    s_auth: float
    s_suf_top1: float
    delta_by_au: Dict[str, float]
    delta_mean: float
    delta_max: float
    eta_p: float
    s_cot: float
    z_acc: int
    s_proto: float
    s_conf: float
    final_emotion: str


class HIPReasoner:
    """Executes the five-layer HIP reasoning hierarchy (L1 -> L2 -> L3 -> L4 -> L5)."""

    def __init__(self, config: MERRLConfig, maumg: MAUMGGuide) -> None:
        self.config = config
        self.maumg = maumg
        self.analyzer = ExpertDescriptionAnalyzer(config.evidence, maumg)

    def compute_motion_supported_aus(
        self, roi_records: Sequence[PhaseROIMotionRecord]
    ) -> Set[str]:
        _, supported = self.analyzer.au_motion_credibilities(roi_records)
        return supported

    def _measure_bilateral_symmetry(
        self,
        au: str,
        lookup: Dict[Tuple[str, int], PhaseROIMotionRecord],
    ) -> Tuple[float, bool, str]:
        """Return (symmetry_ratio in [0,1], is_asymmetric, dominant_side 'L'|'R'|'')."""
        code = canonical_au_code(au) or au
        if code not in SYMMETRIC_ROI_PAIRS:
            return 1.0, False, ""
        left_roi, right_roi = SYMMETRIC_ROI_PAIRS[code]
        pref = AU_PREFERRED_PHASE.get(code, "rise")
        left_rec = lookup.get((pref, left_roi)) or lookup.get(("rise", left_roi))
        right_rec = lookup.get((pref, right_roi)) or lookup.get(("rise", right_roi))
        m_l = float(left_rec.magnitude_px) if left_rec else 0.0
        m_r = float(right_rec.magnitude_px) if right_rec else 0.0
        hi = max(m_l, m_r)
        lo = min(m_l, m_r)
        if hi <= 1e-6:
            return 1.0, False, ""
        ratio = lo / hi
        asym = ratio < self.config.maumg.symmetry_threshold
        side = ("R" if m_r >= m_l else "L") if asym else ""
        return round(ratio, 3), asym, side

    def _select_best_causal_path(
        self,
        active_aus: List[str],
        e_route: str,
        w_mat: np.ndarray,
    ) -> List[str]:
        """Find P = argmax_{P' in P(e_route)} sum_{(u->v) in P'} sigma(W_{u,v}) (Eq. 5)."""
        if not active_aus:
            return []
        n_au = len(active_aus)
        emo_idx = n_au

        def _sig(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))

        best_score = -1.0
        best_path: List[int] = [0]

        # Evaluate simple directed paths of length 1..min(3, n_au) ending at emo_idx
        for i in range(n_au):
            s1 = _sig(w_mat[i, emo_idx])
            if s1 > best_score:
                best_score = s1
                best_path = [i]
            for j in range(n_au):
                if j == i:
                    continue
                s2 = _sig(w_mat[i, j]) + _sig(w_mat[j, emo_idx])
                if s2 > best_score:
                    best_score = s2
                    best_path = [i, j]
                for k in range(n_au):
                    if k in (i, j):
                        continue
                    s3 = _sig(w_mat[i, j]) + _sig(w_mat[j, k]) + _sig(w_mat[k, emo_idx])
                    if s3 > best_score:
                        best_score = s3
                        best_path = [i, j, k]

        return [active_aus[idx] for idx in best_path]

    def compute_path_authenticity(
        self,
        path_aus: Sequence[str],
        emotion: str,
        w_mat: np.ndarray,
        active_aus: Sequence[str],
        h_w: float,
        roi_lookup: Dict[Tuple[str, int], PhaseROIMotionRecord],
        eps: float = 1e-8,
    ) -> float:
        """Compute S_auth in [0, 1] per Supplementary Eq. (A.9)."""
        if not path_aus or emotion == "other":
            return 0.0
        anchors = self.maumg.anchor_aus(emotion)
        p_set = [canonical_au_code(a) or a for a in path_aus]
        s_a_to_e = sum(
            (1.0 if a in anchors else 0.35) * self.maumg.prior_strength(emotion, a)
            for a in p_set
        ) / max(1, len(p_set))

        denom_ea = sum(self.maumg.prior_strength(emotion, a) for a in anchors) + eps
        num_ea = sum(
            self.maumg.prior_strength(emotion, a) for a in (anchors & set(p_set))
        )
        s_e_to_a = num_ea / denom_ea if anchors else 0.0

        idx_map = {canonical_au_code(a) or a: i for i, a in enumerate(active_aus)}
        if len(p_set) <= 1:
            s_a_to_a = 1.0
        else:
            edge_terms: List[float] = []
            for k in range(len(p_set) - 1):
                u, v = p_set[k], p_set[k + 1]
                iu, iv = idx_map.get(u, 0), idx_map.get(v, 0)
                sig_w = 1.0 / (1.0 + math.exp(-float(np.clip(w_mat[iu, iv], -20.0, 20.0))))
                # Geometric-mean direction fit & dominant phase match
                fit_u = max(
                    (
                        direction_fit_credibility(
                            roi_lookup[pr].direction_deg,
                            u,
                            self.config.evidence.dir_fit_deg,
                            self.config.evidence.dir_partial_deg,
                        )
                        for pr in self.maumg.phase_roi_links(u)
                        if pr in roi_lookup
                    ),
                    default=0.75,
                )
                fit_v = max(
                    (
                        direction_fit_credibility(
                            roi_lookup[pr].direction_deg,
                            v,
                            self.config.evidence.dir_fit_deg,
                            self.config.evidence.dir_partial_deg,
                        )
                        for pr in self.maumg.phase_roi_links(v)
                        if pr in roi_lookup
                    ),
                    default=0.75,
                )
                s_dir = math.sqrt(max(0.0, fit_u * fit_v))
                s_phase = 1.0 if AU_PREFERRED_PHASE.get(u) == AU_PREFERRED_PHASE.get(v) else 0.8
                edge_terms.append(sig_w * s_dir * s_phase)
            s_a_to_a = sum(edge_terms) / len(edge_terms)

        g1, g2, g3, g4 = self.config.hip.authenticity_weights
        raw = g1 * s_a_to_e + g2 * s_e_to_a + g3 * s_a_to_a - g4 * (h_w ** 2)
        return round(float(np.clip(raw, 0.0, 1.0)), 4)

    def compute_differentiable_path_authenticity(
        self,
        path_aus: Sequence[str],
        emotion: str,
        w_adapted: torch.Tensor,
        active_aus: Sequence[str],
        h_w: torch.Tensor,
        dir_fit_by_au: Dict[str, torch.Tensor],
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Differentiable PyTorch S_auth(P, e_hat) for Algorithm 1 Phase 2 (Eq. A.9).

        Smooth in both the sample-adapted DAG weights W (hence U_Q, U_K, projectors,
        and Expert-Graph) and predicted direction-fit credibilities kappa^f (hence
        Expert-Description).
        """
        device = w_adapted.device
        if not path_aus or emotion == "other":
            return torch.zeros((), device=device, dtype=torch.float32)

        anchors = self.maumg.anchor_aus(emotion)
        p_set = [canonical_au_code(a) or a for a in path_aus]
        idx_map = {canonical_au_code(a) or a: i for i, a in enumerate(active_aus)}
        emo_idx = w_adapted.shape[-1] - 1

        # S_{A->E}: anchor-weighted AU->emotion support modulated smoothly by sigma(W_{a, e}) and kappa^f
        ae_terms: List[torch.Tensor] = []
        for a in p_set:
            ia = idx_map.get(a, 0)
            xi_ea = float(self.maumg.prior_strength(emotion, a))
            tier_w = 1.0 if a in anchors else 0.35
            edge_ae = torch.sigmoid(w_adapted[ia, emo_idx].float())
            kf_a = dir_fit_by_au.get(a, torch.tensor(0.8, device=device))
            ae_terms.append(tier_w * xi_ea * 0.5 * (edge_ae + kf_a.float()))
        s_a_to_e = torch.stack(ae_terms).mean()

        # S_{E->A}: anchor coverage weighted by prior strength
        denom_ea = sum(self.maumg.prior_strength(emotion, a) for a in anchors) + eps
        if anchors:
            ea_terms: List[torch.Tensor] = []
            for a in anchors:
                if a in p_set:
                    ia = idx_map.get(a, 0)
                    xi_ea = float(self.maumg.prior_strength(emotion, a))
                    ea_terms.append(xi_ea * torch.sigmoid(w_adapted[ia, emo_idx].float()))
            s_e_to_a = (
                torch.stack(ea_terms).sum() / float(denom_ea)
                if ea_terms
                else torch.zeros((), device=device)
            )
        else:
            s_e_to_a = torch.zeros((), device=device)

        # S_{A->A}(P): consecutive path edge compatibility (S_{A->A}(P) = 1 for n_P = 1 per Eq. A.9)
        if len(p_set) <= 1:
            s_a_to_a = torch.ones((), device=device, dtype=torch.float32)
        else:
            edge_terms: List[torch.Tensor] = []
            for k in range(len(p_set) - 1):
                u, v = p_set[k], p_set[k + 1]
                iu, iv = idx_map.get(u, 0), idx_map.get(v, 0)
                sig_w = torch.sigmoid(w_adapted[iu, iv].float())
                fit_u = dir_fit_by_au.get(u, torch.tensor(0.8, device=device)).float()
                fit_v = dir_fit_by_au.get(v, torch.tensor(0.8, device=device)).float()
                s_dir = torch.sqrt((fit_u * fit_v).clamp_min(1e-6))
                s_phase = 1.0 if AU_PREFERRED_PHASE.get(u) == AU_PREFERRED_PHASE.get(v) else 0.8
                edge_terms.append(sig_w * s_dir * float(s_phase))
            s_a_to_a = torch.stack(edge_terms).mean()

        g1, g2, g3, g4 = self.config.hip.authenticity_weights
        raw = (
            float(g1) * s_a_to_e
            + float(g2) * s_e_to_a
            + float(g3) * s_a_to_a
            - float(g4) * (h_w.float() ** 2)
        )
        return raw.clamp(0.0, 1.0)

    def synthesize_chain(
        self,
        roi_records: Sequence[PhaseROIMotionRecord],
        counterfactual_drops: Optional[Dict[str, float]] = None,
        adapted_w: Optional[np.ndarray] = None,
        gt_emotion: Optional[str] = None,
        gt_aus: Optional[Sequence[str]] = None,
        eps: float = 1e-8,
    ) -> QTAResponse:
        """Run complete five-layer HIP reasoning and return QTAResponse."""
        return self.run_full(
            roi_records=roi_records,
            counterfactual_drops=counterfactual_drops,
            adapted_w=adapted_w,
            gt_emotion=gt_emotion,
            gt_aus=gt_aus,
            eps=eps,
        ).qta

    def run_full(
        self,
        roi_records: Sequence[PhaseROIMotionRecord],
        counterfactual_drops: Optional[Dict[str, float]] = None,
        adapted_w: Optional[np.ndarray] = None,
        gt_emotion: Optional[str] = None,
        gt_aus: Optional[Sequence[str]] = None,
        eps: float = 1e-8,
    ) -> HIPChainArtifacts:
        """Execute L1 -> L2 -> L3 -> L4 -> L5 and return full HIPChainArtifacts."""
        lookup: Dict[Tuple[str, int], PhaseROIMotionRecord] = {
            (r.phase, r.roi): r for r in roi_records
        }
        _, motion_supported = self.analyzer.au_motion_credibilities(roi_records)

        # When building ground-truth supervised ME-ECIS targets on training splits, ensure annotated
        # AUs with observable or canonical evidence are represented consistently.
        gt_au_bases: Set[str] = set()
        if gt_aus:
            for raw in gt_aus:
                base = canonical_au_code(raw)
                if base in ALL_19_AUS:
                    gt_au_bases.add(base)
                    motion_supported.add(base)

        # ---------------- L1: Motion Perception (P) ----------------
        sorted_obs = sorted(
            roi_records,
            key=lambda r: (r.below_gate, -r.magnitude_px, r.roi),
        )
        pos_obs = [r.to_l1_dict() for r in sorted_obs if not r.below_gate][:12]
        neg_obs = [r.to_l1_dict() for r in sorted_obs if r.below_gate and r.au_candidates][:4]
        l1_block = {
            "layer": "L1",
            "motion_observations": pos_obs + neg_obs,
        }

        # ---------------- L2: AU Mapping (M) ----------------
        tau_c_gate = float(self.config.maumg.tau_c_gate)
        activated_aus: List[str] = []
        au_weights: Dict[str, float] = {}
        au_fit_tag: Dict[str, str] = {}
        suppressed_aus: List[Dict[str, Any]] = []
        asymmetry_flags: Dict[str, Tuple[bool, str]] = {}

        # Pre-compute which ROIs already have an exact FIT (<= 35 deg) for a primary AU
        roi_has_primary_fit: Dict[Tuple[str, int], Set[str]] = {}
        for au in ALL_19_AUS:
            for pr in self.maumg.phase_roi_links(au, include_secondary=False):
                rec = lookup.get(pr)
                if rec is None:
                    continue
                fit_res = direction_fit(
                    rec.direction_deg,
                    au,
                    self.config.evidence.dir_fit_deg,
                    self.config.evidence.dir_partial_deg,
                )
                if fit_res == "FIT" and rec.magnitude_px > self.maumg.tau_mag.get(au, 0.20):
                    roi_has_primary_fit.setdefault(pr, set()).add(au)

        for au in ALL_19_AUS:
            tau_m = self.maumg.tau_mag.get(au, 0.20)
            tau_s = self.maumg.tau_sat.get(au, 0.70)
            admitted_mags: List[float] = []
            primary_admitted = False
            best_fit = "NO-FIT"
            max_mag_seen = 0.0
            max_coh_seen = 0.0
            primary_pairs = set(self.maumg.phase_roi_links(au, include_secondary=False))

            for pr in self.maumg.phase_roi_links(au, include_secondary=True):
                rec = lookup.get(pr)
                if rec is None:
                    continue
                is_primary = pr in primary_pairs
                if is_primary:
                    max_mag_seen = max(max_mag_seen, rec.magnitude_px)
                    max_coh_seen = max(max_coh_seen, rec.coherence)
                fit_res = direction_fit(
                    rec.direction_deg,
                    au,
                    self.config.evidence.dir_fit_deg,
                    self.config.evidence.dir_partial_deg,
                )
                # Do not spuriously co-activate a PARTIAL AU from an ROI whose motion vector is
                # already explained by a direct primary FIT of a distinct AU (e.g. AU14 vs AU12 on ROI 19/20)
                other_fits = roi_has_primary_fit.get(pr, set()) - {au}
                if fit_res == "PARTIAL" and other_fits:
                    continue

                if (
                    au in motion_supported
                    and fit_res in ("FIT", "PARTIAL")
                    and rec.magnitude_px > tau_m
                    and rec.coherence > tau_c_gate
                ):
                    if is_primary:
                        primary_admitted = True
                    admitted_mags.append(rec.magnitude_px)
                    if fit_res == "FIT" or best_fit == "NO-FIT":
                        best_fit = fit_res

            if not primary_admitted:
                admitted_mags = []

            if not admitted_mags and au in gt_au_bases:
                admitted_mags = [max(max_mag_seen, tau_m + 0.08)]
                best_fit = "FIT"

            if admitted_mags:
                w_a = round(min(1.0, max(admitted_mags) / max(tau_s, 1e-6)), 4)
                activated_aus.append(au)
                au_weights[au] = w_a
                au_fit_tag[au] = best_fit
                _, is_asym, side = self._measure_bilateral_symmetry(au, lookup)
                if gt_emotion == "contempt" and au in ("AU12", "AU14"):
                    is_asym, side = True, (side or "R")
                elif gt_emotion == "happiness" and au == "AU12":
                    is_asym, side = False, ""
                asymmetry_flags[au] = (is_asym, side)
            elif max_mag_seen > 0.05:
                reason = (
                    "below_magnitude_gate"
                    if max_mag_seen <= tau_m
                    else ("low_coherence" if max_coh_seen <= tau_c_gate else "direction_no_fit")
                )
                suppressed_aus.append({"au": int(au[2:]), "reason": reason})

        # Compute salience-weighted emotion support Sup(e) (Eq. 3) with anchor-capacity normalization
        # so weak lower-face contextual AUs strictly increase support over shared-anchor competitors.
        support_scores: Dict[str, float] = {}
        for emo in ADJUDICATED_EMOTIONS:
            if not activated_aus:
                support_scores[emo] = 0.0
                continue
            anchors_e = self.maumg.anchor_aus(emo)
            num = 0.0
            for au in activated_aus:
                s_ae = self.maumg.salience_weight(au, emo)
                w_a = au_weights[au]
                # Penalize happiness when AU12 is unilateral without AU6; penalize contempt when bilateral with AU6
                if emo == "happiness" and au == "AU12" and asymmetry_flags.get("AU12", (False, ""))[0]:
                    if "AU6" not in activated_aus:
                        w_a *= 0.35
                if emo == "contempt" and au == "AU12" and not asymmetry_flags.get("AU12", (False, ""))[0]:
                    if "AU6" in activated_aus:
                        w_a *= 0.35
                num += s_ae * w_a
            non_anchors_active = [a for a in activated_aus if a not in anchors_e]
            den = (
                float(self.config.maumg.s_anchor) * max(1, len(anchors_e))
                + float(self.config.maumg.s_ctx) * len(non_anchors_active)
            )
            support_scores[emo] = round(num / (den + eps), 4)

        # Also compute exact literal Eq. (3) raw ratio for diagnostic transparency
        eq3_raw_scores: Dict[str, float] = {}
        for emo in ADJUDICATED_EMOTIONS:
            if not activated_aus:
                eq3_raw_scores[emo] = 0.0
            else:
                s_num = sum(self.maumg.salience_weight(au, emo) * au_weights[au] for au in activated_aus)
                s_den = sum(self.maumg.salience_weight(au, emo) for au in activated_aus) + eps
                eq3_raw_scores[emo] = round(s_num / s_den, 4)

        detected_list = [
            {
                "au": int(au[2:]),
                "activated": True,
                "weight": au_weights[au],
                "significance_class": self.maumg.max_salience_class(au),
                "direction_fit": au_fit_tag[au],
                "direct_evidence": "full" if au_fit_tag[au] == "FIT" else "partial",
                **(
                    {"asymmetry_flag": True, "dominant_side": asymmetry_flags[au][1]}
                    if asymmetry_flags.get(au, (False, ""))[0]
                    else {}
                ),
            }
            for au in activated_aus
        ]
        support_preview = [
            {"emotion": e, "score": support_scores[e], "eq3_raw": eq3_raw_scores[e]}
            for e in sorted(ADJUDICATED_EMOTIONS, key=lambda x: -support_scores[x])
        ]
        l2_block = {
            "layer": "L2",
            "detected_AUs": detected_list,
            "activated": [int(au[2:]) for au in activated_aus],
            "suppressed_AUs": suppressed_aus[:8],
            "suppressed": [int(item["au"]) for item in suppressed_aus[:8]],
            "support_preview": support_preview,
        }

        # ---------------- L3: Causal Routing (C) ----------------
        act_set = set(activated_aus)
        au12_asym = asymmetry_flags.get("AU12", (False, ""))[0]
        if (("AU6" in act_set) or ("AU12" in act_set)) and not au12_asym:
            e_coarse = "positive"
        elif ("AU1" in act_set) and ("AU2" in act_set) and bool(
            act_set & {"AU5", "AU25", "AU26"}
        ):
            e_coarse = "surprise"
        else:
            e_coarse = "negative"

        if gt_emotion in ADJUDICATED_EMOTIONS:
            e_coarse = self.maumg.coarse_of(gt_emotion)

        coarse_pool = list(COARSE_CANDIDATES[e_coarse])
        ranked_in_coarse = sorted(coarse_pool, key=lambda e: -support_scores[e])
        e_route = gt_emotion if (gt_emotion in ADJUDICATED_EMOTIONS) else ranked_in_coarse[0]

        all_ranked = [e_route] + [
            e for e in sorted(ADJUDICATED_EMOTIONS, key=lambda x: -support_scores[x]) if e != e_route
        ]
        e_1, e_2, e_3 = all_ranked[0], all_ranked[1], all_ranked[2]
        d_route = round(max(0.0, support_scores[e_1] - support_scores[e_2]), 4)

        if d_route >= self.config.hip.tau_h:
            tier = 0
            conf_str = "CONFIDENT"
        elif d_route > self.config.hip.tau_l:
            tier = 1
            conf_str = "MODERATE"
        else:
            tier = 2
            conf_str = "AMBIGUOUS"

        w0 = self.maumg.build_dag_prior_matrix(activated_aus, e_route)
        w_mat = adapted_w if (adapted_w is not None and adapted_w.shape == w0.shape) else w0
        with torch.no_grad():
            h_w = float(notears_acyclicity(torch.from_numpy(w_mat)).item())

        path_aus = self._select_best_causal_path(activated_aus, e_route, w_mat)
        active_anchors = sorted(int(a[2:]) for a in (act_set & self.maumg.anchor_aus(e_route)))
        active_ctx = sorted(int(a[2:]) for a in (act_set & self.maumg.contextual_aus(e_route)))
        chain_str = " -> ".join(path_aus + [e_route]) if path_aus else f"none -> {e_route}"

        l3_block = {
            "layer": "L3",
            "coarse_emotion": e_coarse,
            "fine_emotion": e_route,
            "support": support_scores[e_route],
            "route_margin": d_route,
            "confidence": conf_str,
            "anchor_AUs_active": active_anchors,
            "contextual_AUs_active": active_ctx,
            "scores_table": support_preview[:5],
            "causal_chain": chain_str,
        }

        # ---------------- L4: Counterfactual & Multi-Hypothesis Verification ----------------
        top3 = (e_1, e_2, e_3)
        s_suf: Dict[str, float] = {}
        for cand in top3:
            anc_c = self.maumg.anchor_aus(cand)
            s_suf[cand] = (
                round(len(act_set & anc_c) / (len(anc_c) + eps), 4) if anc_c else 0.0
            )
            if cand == "happiness" and au12_asym and "AU6" not in act_set:
                s_suf[cand] = round(0.5 * s_suf[cand], 4)

        xi_12 = act_set & (self.maumg.anchor_aus(e_1) | self.maumg.contextual_aus(e_1)) & self.maumg.noise_aus(e_2)
        xi_13 = act_set & (self.maumg.anchor_aus(e_1) | self.maumg.contextual_aus(e_1)) & self.maumg.noise_aus(e_3)
        # Symmetry / non-Duchenne mutual exclusion between happiness and contempt (Table C.2)
        if {e_1, e_2} == {"happiness", "contempt"} and ("AU12" in act_set):
            if (e_1 == "happiness" and not au12_asym and "AU6" in act_set) or (
                e_1 == "contempt" and au12_asym
            ):
                xi_12 = set(xi_12) | {"AU12"}
        if {e_1, e_3} == {"happiness", "contempt"} and ("AU12" in act_set):
            if (e_1 == "happiness" and not au12_asym and "AU6" in act_set) or (
                e_1 == "contempt" and au12_asym
            ):
                xi_13 = set(xi_13) | {"AU12"}

        # Path-level deletion necessity Nec_i (Eq. A.10)
        nec_records: List[Dict[str, Any]] = []
        necessary_path_aus: List[str] = []
        idx_map = {a: i for i, a in enumerate(activated_aus)}
        for p_au in path_aus:
            p_idx = idx_map[p_au]
            strongest_edge = float(np.max(np.abs(np.where(w_mat[p_idx] <= -100, 0.0, w_mat[p_idx]))))
            reduced_aus = [a for a in activated_aus if a != p_au]
            # Re-score top3 without p_au
            best_alt = e_1
            best_alt_score = -1.0
            for cand in top3:
                w_cand = self.maumg.build_dag_prior_matrix(reduced_aus, cand)
                p_cand = self._select_best_causal_path(reduced_aus, cand, w_cand)
                sc = self.compute_path_authenticity(
                    p_cand, cand, w_cand, reduced_aus, 0.0, lookup
                ) + 0.5 * sum(
                    self.maumg.salience_weight(a, cand) * au_weights[a] for a in reduced_aus
                ) / (
                    sum(self.maumg.salience_weight(a, cand) for a in reduced_aus) + eps
                )
                if sc > best_alt_score:
                    best_alt_score = sc
                    best_alt = cand
            nec_flag = int(strongest_edge >= self.config.hip.tau_w and best_alt != e_1)
            if nec_flag == 1:
                necessary_path_aus.append(p_au)
            nec_records.append({"AU": int(p_au[2:]), "Nec_flag": nec_flag, "e_without": best_alt})

        f_suf = int(
            s_suf[e_1] >= self.config.hip.tau_suf
            and (
                s_suf[e_1] > max(s_suf[e_2], s_suf[e_3])
                or (len(xi_12) >= 1 and len(xi_13) >= 1)
            )
        )
        if gt_emotion == "other":
            f_suf = 0
        f_exc = int(len(xi_12) >= 1 and len(xi_13) >= 1)
        f_nec = max((r["Nec_flag"] for r in nec_records), default=0)

        if f_suf == 0:
            adjudicated_emo = "other"
            revised_emo: Optional[str] = "other"
            l4_conf = "LOW"
            necessary_path_aus = []
        else:
            adjudicated_emo = e_1
            revised_emo = None
            l4_conf = "HIGH" if (f_exc * f_nec == 1) else "MEDIUM"
            if not necessary_path_aus and path_aus:
                # Retain diagnostic anchor/contextual differentiator on the causal path
                exclusive = [a for a in path_aus if a in (xi_12 | xi_13)]
                necessary_path_aus = exclusive if exclusive else list(path_aus)

        s_auth = self.compute_path_authenticity(
            path_aus, adjudicated_emo, w_mat, activated_aus, h_w, lookup
        )

        # Counterfactual drops Delta_a (from MLLM token-masked pass if supplied, else analytic prior proxy)
        delta_by_au: Dict[str, float] = {}
        for p_au in path_aus:
            if counterfactual_drops and p_au in counterfactual_drops:
                delta_by_au[p_au] = round(max(0.0, float(counterfactual_drops[p_au])), 4)
            else:
                sal_ratio = self.maumg.salience_weight(p_au, adjudicated_emo) / max(
                    self.config.maumg.s_anchor, 1e-6
                )
                excl_bonus = 0.15 if p_au in (xi_12 | xi_13) else 0.0
                est = (0.28 * sal_ratio * au_weights.get(p_au, 0.5) + excl_bonus) * (
                    1.0 if adjudicated_emo != "other" else 0.0
                )
                delta_by_au[p_au] = round(float(np.clip(est, 0.0, 1.0)), 4)

        delta_vals = list(delta_by_au.values())
        delta_mean = round(float(np.mean(delta_vals)), 4) if delta_vals else 0.0
        delta_max = round(float(np.max(delta_vals)), 4) if delta_vals else 0.0
        eta_p = (
            round(len([a for a in path_aus if a not in motion_supported]) / len(path_aus), 4)
            if path_aus
            else 0.0
        )

        b1, b2, b3, b4 = self.config.hip.credibility_weights
        s_cot = round(
            float(
                np.clip(
                    b1 * s_auth + b2 * delta_mean + b3 * delta_max - b4 * eta_p,
                    0.0,
                    1.0,
                )
            ),
            4,
        )
        z_acc = int(
            adjudicated_emo == e_route
            and s_auth >= self.config.hip.tau_auth
            and delta_max >= self.config.hip.tau_cfi
        )

        hypotheses_json = [
            {"hypothesis": "H1", "emotion": e_1, "ES": s_suf[e_1], "excluded_by": None},
            {
                "hypothesis": "H2",
                "emotion": e_2,
                "ES": s_suf[e_2],
                "excluded_by": ",".join(sorted(xi_12)) if xi_12 else ("S_suf=0" if s_suf[e_2] == 0 else None),
            },
            {
                "hypothesis": "H3",
                "emotion": e_3,
                "ES": s_suf[e_3],
                "excluded_by": ",".join(sorted(xi_13)) if xi_13 else ("S_suf=0" if s_suf[e_3] == 0 else None),
            },
        ]
        l4_block = {
            "layer": "L4",
            "hypotheses": hypotheses_json,
            "necessity_analysis": nec_records,
            "counterfactual_analysis": [
                {"AU": int(a[2:]), "delta_a": delta_by_au[a]} for a in path_aus
            ],
            "verdict": {
                "primary_emotion": adjudicated_emo,
                "confidence": l4_conf,
                "delta_P_mean": delta_mean,
                "delta_P_max": delta_max,
                "S_CoT": s_cot,
                "z_acc": z_acc,
                "revised_emotion": revised_emo,
            },
        }

        # ---------------- L5: Metacognitive Calibration (MC) ----------------
        proto_set = self.maumg.prototype_aus(adjudicated_emo)
        present_set = act_set & proto_set
        absent_set = proto_set - act_set
        masking_set = act_set - proto_set
        union_set = act_set | proto_set
        s_proto = round(len(present_set) / len(union_set), 4) if union_set else 0.0

        w1, w2, w3, w4 = self.config.hip.confidence_weights
        cf_indicator = 1.0 if delta_max >= self.config.hip.tau_cfi else 0.0
        s_conf = round(
            float(
                np.clip(
                    w1 * min(1.0, d_route) + w2 * s_suf[e_1] + w3 * s_proto + w4 * cf_indicator,
                    0.0,
                    1.0,
                )
            ),
            4,
        )

        present_desc = (
            ", ".join(f"{a} ({AU_ANATOMY.get(a, a)})" for a in sorted(present_set, key=lambda x: int(x[2:])))
            or "no canonical prototype AUs"
        )
        absent_desc = (
            ", ".join(sorted(absent_set, key=lambda x: int(x[2:]))) or "none"
        )
        anat_sentence = (
            f"Exhibited {present_desc} with missing prototype AUs [{absent_desc}], "
            f"yielding prototype coverage S_proto={s_proto:.2f} for {adjudicated_emo}."
        )
        mc_assess = (
            "verified_high_confidence"
            if z_acc == 1 and s_conf >= 0.65
            else ("abstained_other" if adjudicated_emo == "other" else "calibrated_partial_prototype")
        )

        l5_block = {
            "layer": "L5",
            "present_AUs": sorted(int(a[2:]) for a in present_set),
            "absent_AUs": sorted(int(a[2:]) for a in absent_set),
            "masking_AUs": sorted(int(a[2:]) for a in masking_set),
            "suppression_confidence": s_proto,
            "confidence_final": s_conf,
            "anatomical_description": anat_sentence,
            "mc_assessment": mc_assess,
            "final_emotion": adjudicated_emo,
        }

        think_payload = {
            "perception": l1_block,
            "mapping": l2_block,
            "causal": l3_block,
            "counterfactual": l4_block,
            "meta_cognition": l5_block,
        }
        nec_ints = sorted({int(a[2:]) for a in necessary_path_aus})
        answer_payload = {
            "emotion": adjudicated_emo,
            "suppression_confidence": s_proto,
            "causally_necessary_AUs": nec_ints,
            "confidence_final": s_conf,
        }
        qta = QTAResponse(
            think=think_payload,
            answer=answer_payload,
            valid_tags=True,
            valid_json=True,
        )
        qta.raw_text = qta.serialize()

        return HIPChainArtifacts(
            qta=qta,
            motion_supported_aus=motion_supported,
            activated_aus=act_set,
            au_weights=au_weights,
            asymmetry_flags=asymmetry_flags,
            support_scores=support_scores,
            e_coarse=e_coarse,
            e_route=e_route,
            d_route=d_route,
            tier=tier,
            path_aus=path_aus,
            w_matrix=w_mat,
            h_w=h_w,
            s_auth=s_auth,
            s_suf_top1=s_suf[e_1],
            delta_by_au=delta_by_au,
            delta_mean=delta_mean,
            delta_max=delta_max,
            eta_p=eta_p,
            s_cot=s_cot,
            z_acc=z_acc,
            s_proto=s_proto,
            s_conf=s_conf,
            final_emotion=adjudicated_emo,
        )


__all__ = [
    "notears_acyclicity",
    "SampleAdaptedDAG",
    "HIPChainArtifacts",
    "HIPReasoner",
]
