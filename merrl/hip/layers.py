from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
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
    candidate_aus_for_roi,
    canonical_au_code,
    direction_fit,
    direction_fit_credibility,
)
from ..knowledge.maumg import COARSE_CANDIDATES, MAUMGGuide
from ..schemas import ADJUDICATED_EMOTIONS, ALL_FINE_EMOTIONS, PhaseROIMotionRecord, QTAResponse


def _display_score(value: float) -> float:
    return float(Decimal(str(round(value, 12))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def notears_acyclicity(w_adj: torch.Tensor) -> torch.Tensor:
    n_nodes = w_adj.shape[-1]
    eye = torch.eye(n_nodes, device=w_adj.device, dtype=torch.bool)
    valid_edges = w_adj.float().masked_fill(eye | (w_adj <= -100.0), 0.0)
    mat_exp = torch.linalg.matrix_exp(valid_edges.square().clamp(max=12.0))
    trace = torch.diagonal(mat_exp, dim1=-2, dim2=-1).sum(dim=-1)
    return (trace - float(n_nodes)).clamp_min(0.0)


class SampleAdaptedDAG(nn.Module):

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
        q = self.u_q(node_states)
        k = self.u_k(node_states)
        scale = math.sqrt(max(1, self.dag_proj_dim))
        bilinear = torch.matmul(q, k.transpose(-1, -2)) / scale

        n_nodes = node_states.shape[-2]
        blocked = torch.eye(n_nodes, device=node_states.device, dtype=torch.bool)
        blocked[-1, :] = True
        w = (w_prior + bilinear).masked_fill(blocked | (w_prior <= -100.0), 0.0)
        h_val = notears_acyclicity(w)
        return w, h_val


@dataclass
class HIPChainArtifacts:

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
        code = canonical_au_code(au) or au
        if code not in SYMMETRIC_ROI_PAIRS:
            return 1.0, False, ""
        left_roi, right_roi = SYMMETRIC_ROI_PAIRS[code]
        pref = AU_PREFERRED_PHASE.get(code, "rise")
        phases = (pref, "fall" if pref == "rise" else "rise")

        def magnitudes(phase: str) -> Tuple[float, float]:
            left = lookup.get((phase, left_roi))
            right = lookup.get((phase, right_roi))
            return float(left.magnitude_px) if left else 0.0, float(right.magnitude_px) if right else 0.0

        m_l, m_r = max((magnitudes(p) for p in phases), key=max)
        hi = max(m_l, m_r)
        lo = min(m_l, m_r)
        if hi <= 0:
            return 1.0, False, ""
        ratio = lo / hi
        asym = ratio < self.config.maumg.symmetry_threshold
        side = ("R" if m_r >= m_l else "L") if asym else ""
        return round(ratio, 3), asym, side

    @staticmethod
    def _valid_path(path: Sequence[str], active: Sequence[str]) -> bool:
        nodes = {canonical_au_code(a) for a in path}
        return 1 <= len(nodes) == len(path) <= 3 and nodes.issubset(active)

    def _weighted_mean(
        self, emotion: str, weights: Dict[str, float], eps: float
    ) -> float:
        salience = {a: self.maumg.salience_weight(a, emotion) for a in weights}
        return sum(salience[a] * w for a, w in weights.items()) / (sum(salience.values()) + eps)

    def rank_hypotheses(
        self,
        au_weights: Dict[str, float],
        au12_asym: bool = False,
        gt_emotion: Optional[str] = None,
        eps: float = 1e-12,
    ) -> Tuple[str, List[str], Dict[str, float], float, int]:
        active = set(au_weights)
        if active & {"AU6", "AU12"} and not au12_asym:
            coarse = "positive"
        elif {"AU1", "AU2"} <= active and active & {"AU5", "AU25", "AU26"}:
            coarse = "surprise"
        else:
            coarse = "negative"

        scores = {}
        for emo in ADJUDICATED_EMOTIONS:
            anchors = self.maumg.anchor_aus(emo)
            attenuate = (
                (emo == "happiness" and au12_asym and "AU6" not in active)
                or (emo == "contempt" and not au12_asym and "AU6" in active)
            )
            num = sum(
                self.maumg.salience_weight(a, emo) * w * (0.35 if a == "AU12" and attenuate else 1.0)
                for a, w in au_weights.items()
            )
            den = self.config.maumg.s_anchor * max(1, len(anchors)) + len(active - anchors)
            scores[emo] = num / (den + eps)

        ranked = sorted(ADJUDICATED_EMOTIONS, key=lambda e: -scores[e])
        if gt_emotion in ADJUDICATED_EMOTIONS:
            first = gt_emotion
            coarse = self.maumg.coarse_of(first)
        else:
            first = next(e for e in ranked if e in COARSE_CANDIDATES[coarse])
        ranked.remove(first)
        margin = max(0.0, scores[first] - scores[ranked[0]])
        if margin >= self.config.hip.tau_h or math.isclose(margin, self.config.hip.tau_h, rel_tol=1e-12):
            tier = 0
        elif margin > self.config.hip.tau_l and not math.isclose(margin, self.config.hip.tau_l, rel_tol=1e-12):
            tier = 1
        else:
            tier = 2
        return coarse, [first, *ranked], scores, margin, tier

    def _observations(self, records: Sequence[PhaseROIMotionRecord]) -> List[Dict[str, Any]]:
        ordered = sorted(records, key=lambda r: (r.below_gate, -r.magnitude_px, r.roi))
        positives = [r for r in ordered if not r.below_gate][:12]
        negatives = [r for r in ordered if r.below_gate and candidate_aus_for_roi(r.roi)][:4]
        observations = []
        for rec in positives + negatives:
            candidates = [
                {
                    "au": int(au[2:]),
                    "direction_fit": direction_fit(
                        rec.direction_deg, au, self.config.evidence.dir_fit_deg,
                        self.config.evidence.dir_partial_deg,
                    ),
                }
                for au in candidate_aus_for_roi(rec.roi)
            ]
            observations.append({
                "phase": rec.phase, "roi": int(rec.roi),
                "direction_deg": round(float(rec.direction_deg), 2),
                "magnitude_px": round(float(rec.magnitude_px), 4),
                "coherence": round(float(rec.coherence), 4),
                "below_gate": bool(rec.below_gate),
                "au_candidates": candidates,
            })
        return observations

    def _select_best_causal_path(
        self,
        active_aus: List[str],
        e_route: str,
        w_mat: np.ndarray,
    ) -> List[str]:
        if not active_aus:
            return []
        n_au = len(active_aus)
        emo_idx = n_au

        def _sig(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))

        best_score = -1.0
        best_path: List[int] = [0]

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
        if not self._valid_path(path_aus, active_aus) or emotion not in ADJUDICATED_EMOTIONS:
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
            fit = {
                a: max(
                    (direction_fit_credibility(
                        roi_lookup[pr].direction_deg, a, self.config.evidence.dir_fit_deg,
                        self.config.evidence.dir_partial_deg,
                    ) for pr in self.maumg.phase_roi_links(a) if pr in roi_lookup),
                    default=0.0,
                )
                for a in p_set
            }
            edge_terms: List[float] = []
            for k in range(len(p_set) - 1):
                u, v = p_set[k], p_set[k + 1]
                iu, iv = idx_map[u], idx_map[v]
                sig_w = 1.0 / (1.0 + math.exp(-float(np.clip(w_mat[iu, iv], -20.0, 20.0))))
                s_dir = math.sqrt(max(0.0, fit[u] * fit[v]))
                s_phase = 1.0 if AU_PREFERRED_PHASE.get(u) == AU_PREFERRED_PHASE.get(v) else 0.8
                edge_terms.append(sig_w * s_dir * s_phase)
            s_a_to_a = sum(edge_terms) / len(edge_terms)

        g1, g2, g3, g4 = self.config.hip.authenticity_weights
        raw = g1 * s_a_to_e + g2 * s_e_to_a + g3 * s_a_to_a - g4 * (h_w ** 2)
        return float(np.clip(raw, 0.0, 1.0))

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
        device = w_adapted.device
        if not self._valid_path(path_aus, active_aus) or emotion not in ADJUDICATED_EMOTIONS:
            return torch.zeros((), device=device, dtype=torch.float32)

        anchors = self.maumg.anchor_aus(emotion)
        p_set = [canonical_au_code(a) or a for a in path_aus]
        idx_map = {canonical_au_code(a) or a: i for i, a in enumerate(active_aus)}
        emo_idx = w_adapted.shape[-1] - 1

        ae_terms: List[torch.Tensor] = []
        for a in p_set:
            ia = idx_map[a]
            xi_ea = float(self.maumg.prior_strength(emotion, a))
            tier_w = 1.0 if a in anchors else 0.35
            edge_ae = torch.sigmoid(w_adapted[ia, emo_idx].float())
            kf_a = dir_fit_by_au.get(a, torch.tensor(0.8, device=device))
            ae_terms.append(tier_w * xi_ea * 0.5 * (edge_ae + kf_a.float()))
        s_a_to_e = torch.stack(ae_terms).mean()

        denom_ea = sum(self.maumg.prior_strength(emotion, a) for a in anchors) + eps
        if anchors:
            ea_terms: List[torch.Tensor] = []
            for a in anchors:
                if a in p_set:
                    ia = idx_map[a]
                    xi_ea = float(self.maumg.prior_strength(emotion, a))
                    ea_terms.append(xi_ea * torch.sigmoid(w_adapted[ia, emo_idx].float()))
            s_e_to_a = (
                torch.stack(ea_terms).sum() / float(denom_ea)
                if ea_terms
                else torch.zeros((), device=device)
            )
        else:
            s_e_to_a = torch.zeros((), device=device)

        if len(p_set) <= 1:
            s_a_to_a = torch.ones((), device=device, dtype=torch.float32)
        else:
            edge_terms: List[torch.Tensor] = []
            for k in range(len(p_set) - 1):
                u, v = p_set[k], p_set[k + 1]
                iu, iv = idx_map[u], idx_map[v]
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
        eps: float = 1e-12,
    ) -> QTAResponse:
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
        eps: float = 1e-12,
        reported_path: Optional[Sequence[str]] = None,
        reported_emotion: Optional[str] = None,
    ) -> HIPChainArtifacts:
        lookup: Dict[Tuple[str, int], PhaseROIMotionRecord] = {
            (r.phase, r.roi): r for r in roi_records
        }
        _, motion_supported = self.analyzer.au_motion_credibilities(roi_records)

        gt_au_bases: Set[str] = set()
        if gt_aus:
            for raw in gt_aus:
                base = canonical_au_code(raw)
                if base in ALL_19_AUS:
                    gt_au_bases.add(base)

        l1_block = {"layer": "L1", "motion_observations": self._observations(roi_records)}

        tau_c_gate = float(self.config.maumg.tau_c_gate)
        activated_aus: List[str] = []
        au_weights: Dict[str, float] = {}
        suppressed_aus: List[Dict[str, Any]] = []
        asymmetry_flags: Dict[str, Tuple[bool, str]] = {}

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

            if not primary_admitted:
                admitted_mags = []

            if not admitted_mags and au in gt_au_bases:
                observed = (
                    lookup[pr].magnitude_px for pr in self.maumg.phase_roi_links(au) if pr in lookup
                )
                admitted_mags = [max(max(observed, default=0.0), tau_m + 0.08)]

            if admitted_mags:
                w_a = min(1.0, max(admitted_mags) / max(tau_s, 1e-6))
                activated_aus.append(au)
                au_weights[au] = w_a
                _, is_asym, side = self._measure_bilateral_symmetry(au, lookup)
                asymmetry_flags[au] = (is_asym, side)
            elif max_mag_seen > 0.05:
                reason = (
                    "below_magnitude_gate"
                    if max_mag_seen <= tau_m
                    else ("low_coherence" if max_coh_seen <= tau_c_gate else "direction_no_fit")
                )
                suppressed_aus.append({"au": int(au[2:]), "reason": reason})

        act_set = set(activated_aus)
        au12_asym = asymmetry_flags.get("AU12", (False, ""))[0]
        e_coarse, ranked, scores, margin, tier = self.rank_hypotheses(
            au_weights, au12_asym, gt_emotion, eps
        )
        e_1, e_2, e_3 = ranked[:3]
        e_route = e_1
        d_route = _display_score(margin)
        support_scores = {e: _display_score(v) for e, v in scores.items()}
        score_table = [
            {"emotion": e, "score": support_scores[e]}
            for e in sorted(ADJUDICATED_EMOTIONS, key=lambda e: -scores[e])
        ]
        l2_block = {
            "layer": "L2",
            "detected_AUs": [
                {"au": int(au[2:]), "weight": round(w, 4)} for au, w in au_weights.items()
            ],
            "suppressed_AUs": suppressed_aus,
            "asymmetry_flag": au12_asym,
            "support_preview": [
                {**row, "eq3_raw": round(self._weighted_mean(row["emotion"], au_weights, eps), 4)}
                for row in score_table
            ],
        }

        w0 = self.maumg.build_dag_prior_matrix(activated_aus, e_route)
        if adapted_w is not None and adapted_w.shape != w0.shape:
            raise ValueError("Adapted graph must include each active AU and the routed emotion")
        w_mat = np.array(adapted_w if adapted_w is not None else w0, dtype=np.float32, copy=True)
        w_mat[w0 <= -100] = 0.0
        w_mat[-1, :] = 0.0
        np.fill_diagonal(w_mat, 0.0)
        with torch.no_grad():
            h_w = float(notears_acyclicity(torch.from_numpy(w_mat)).item())

        selected_path = self._select_best_causal_path(activated_aus, e_route, w_mat)
        path_aus = selected_path
        if reported_path is not None:
            codes = [canonical_au_code(a) for a in reported_path]
            path_aus = list(codes) if all(code in ALL_19_AUS for code in codes) else []
        active_anchors = sorted(int(a[2:]) for a in (act_set & self.maumg.anchor_aus(e_route)))
        active_ctx = sorted(int(a[2:]) for a in (act_set & self.maumg.contextual_aus(e_route)))
        chain_str = " -> ".join(selected_path + [e_route]) if selected_path else f"none -> {e_route}"

        l3_block = {
            "layer": "L3",
            "coarse_emotion": e_coarse,
            "fine_emotion": e_route,
            "support": support_scores[e_route],
            "route_margin": d_route,
            "confidence": ("CONFIDENT", "MODERATE", "AMBIGUOUS")[tier],
            "anchor_AUs_active": active_anchors,
            "contextual_AUs_active": active_ctx,
            "scores_table": score_table,
            "causal_chain": chain_str,
        }

        top3 = (e_1, e_2, e_3)
        s_suf: Dict[str, float] = {}
        for cand in top3:
            anc_c = self.maumg.anchor_aus(cand)
            s_suf[cand] = len(act_set & anc_c) / max(1, len(anc_c))
            if cand == "happiness" and au12_asym and "AU6" not in act_set:
                s_suf[cand] *= 0.5

        xi_12 = act_set & (self.maumg.anchor_aus(e_1) | self.maumg.contextual_aus(e_1)) & self.maumg.noise_aus(e_2)
        xi_13 = act_set & (self.maumg.anchor_aus(e_1) | self.maumg.contextual_aus(e_1)) & self.maumg.noise_aus(e_3)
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

        nec_records: List[Dict[str, Any]] = []
        necessary_path_aus: List[str] = []
        idx_map = {a: i for i, a in enumerate(activated_aus)}
        for p_au in selected_path:
            p_idx = idx_map[p_au]
            if np.max(np.abs(w_mat[p_idx])) < self.config.hip.tau_w:
                continue
            reduced_aus = [a for a in activated_aus if a != p_au]
            best_alt = e_1
            best_alt_score = -1.0
            for cand in top3:
                w_cand = self.maumg.build_dag_prior_matrix(reduced_aus, cand)
                p_cand = self._select_best_causal_path(reduced_aus, cand, w_cand)
                sc = self.compute_path_authenticity(
                    p_cand, cand, w_cand, reduced_aus, 0.0, lookup
                ) + 0.5 * self._weighted_mean(cand, {a: au_weights[a] for a in reduced_aus}, eps)
                if sc > best_alt_score:
                    best_alt_score = sc
                    best_alt = cand
            nec_flag = int(best_alt != e_1)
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
        if gt_emotion in ALL_FINE_EMOTIONS:
            f_suf = int(gt_emotion != "other")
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
            if not necessary_path_aus and selected_path:
                exclusive = [a for a in selected_path if a in (xi_12 | xi_13)]
                necessary_path_aus = exclusive if exclusive else list(selected_path)

        scored_emotion = adjudicated_emo if reported_emotion is None else reported_emotion
        s_auth = self.compute_path_authenticity(
            path_aus, scored_emotion, w_mat, activated_aus, h_w, lookup
        )

        delta_by_au: Dict[str, float] = {}
        for p_au in path_aus:
            if counterfactual_drops is not None:
                delta_by_au[p_au] = min(1.0, max(0.0, float(counterfactual_drops.get(p_au, 0.0))))
            elif gt_emotion in ALL_FINE_EMOTIONS:
                sal_ratio = self.maumg.salience_weight(p_au, adjudicated_emo) / max(
                    self.config.maumg.s_anchor, 1e-6
                )
                excl_bonus = 0.15 if p_au in (xi_12 | xi_13) else 0.0
                est = (0.28 * sal_ratio * au_weights.get(p_au, 0.5) + excl_bonus) * (
                    1.0 if adjudicated_emo != "other" else 0.0
                )
                delta_by_au[p_au] = float(np.clip(est, 0.0, 1.0))
            else:
                delta_by_au[p_au] = 0.0

        delta_vals = list(delta_by_au.values())
        delta_mean = float(np.mean(delta_vals)) if delta_vals else 0.0
        delta_max = max(delta_vals, default=0.0)
        eta_p = (
            len(set(path_aus) - motion_supported) / len(set(path_aus))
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
            scored_emotion == e_route
            and s_auth >= self.config.hip.tau_auth
            and delta_max >= self.config.hip.tau_cfi
        )

        hypotheses_json = [
            {"emotion": e_1, "ES": round(s_suf[e_1], 4), "excluded_by": None},
            {
                "emotion": e_2,
                "ES": round(s_suf[e_2], 4),
                "excluded_by": ",".join(sorted(xi_12)) if xi_12 else None,
            },
            {
                "emotion": e_3,
                "ES": round(s_suf[e_3], 4),
                "excluded_by": ",".join(sorted(xi_13)) if xi_13 else None,
            },
        ]
        l4_block = {
            "layer": "L4",
            "hypotheses": hypotheses_json,
            "necessity_analysis": nec_records,
            "counterfactual_analysis": [
                {"AU": int(a[2:]), "delta_a": round(delta_by_au[a], 4)} for a in path_aus
            ],
            "verdict": {
                "primary_emotion": e_1,
                "confidence": l4_conf,
                "delta_P_mean": round(delta_mean, 4),
                "delta_P_max": round(delta_max, 4),
                "S_CoT": s_cot,
                "z_acc": z_acc,
                "revised_emotion": revised_emo,
            },
        }

        proto_set = self.maumg.prototype_aus(scored_emotion)
        absent_set = proto_set - act_set
        masking_set = act_set - proto_set
        union_set = act_set | proto_set
        s_proto = len(act_set & proto_set) / len(union_set) if union_set else 0.0

        w1, w2, w3, w4 = self.config.hip.confidence_weights
        cf_indicator = 1.0 if delta_max >= self.config.hip.tau_cfi else 0.0
        s_conf = round(
            float(
                np.clip(
                    w1 * margin + w2 * s_suf[e_1] + w3 * s_proto + w4 * cf_indicator,
                    0.0,
                    1.0,
                )
            ),
            4,
        )

        present_desc = (
            ", ".join(f"{a} ({AU_ANATOMY.get(a, a)})" for a in sorted(act_set, key=lambda x: int(x[2:])))
            or "no activated AUs"
        )
        absent_desc = (
            ", ".join(sorted(absent_set, key=lambda x: int(x[2:]))) or "none"
        )
        anat_sentence = f"Observed {present_desc}."
        if absent_set:
            anat_sentence = f"Observed {present_desc}, with {absent_desc} absent."
        l5_block = {
            "layer": "L5",
            "present_AUs": sorted(int(a[2:]) for a in act_set),
            "absent_AUs": sorted(int(a[2:]) for a in absent_set),
            "masking_AUs": sorted(int(a[2:]) for a in masking_set),
            "suppression_confidence": round(s_proto, 4),
            "confidence_final": s_conf,
            "anatomical_description": anat_sentence,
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
            "suppression_confidence": round(s_proto, 4),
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
        while len(qta.raw_text) > self.config.reward.max_response_chars and l1_block["motion_observations"]:
            l1_block["motion_observations"].pop()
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
