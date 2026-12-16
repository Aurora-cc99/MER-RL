"""HIP L1-L5 Hierarchical Instruction Templates and Q-T-A Prompts.

Directly implements Supplementary Appendix C.1-C.6:
  - L1 (Perception / P): structured ROI motion evidence without AU/emotion judgment
  - L2 (Mapping / M): direction, magnitude, and coherence gating + salience-weighted Sup(e)
  - L3 (Causal Routing / C): anchor-gated coarse routing, fine routing, d_route tiering, DAG chain
  - L4 (CF&MHV): multi-hypothesis sufficiency/exclusion/deletion + token-masked counterfactual Delta_a
  - L5 (Metacognitive / MC): prototype Jaccard S_proto, convex confidence fusion S_conf, description
"""

from __future__ import annotations

import json
from typing import Sequence

from ..schemas import ADJUDICATED_EMOTIONS, PhaseROIMotionRecord

L1_TEMPLATE = """[SYSTEM] You are a facial motion analyst with FACS anatomical knowledge.
Constraints: (1) L1 must not judge AU activation (L2) or emotion category (L3);
(2) defer to the quantitative MotionPrompt values, FlowMap serves only for visual verification;
(3) the salience labels {anchor, ctx, noise} are looked up from the MAUMG table and do not constitute an emotion judgment.

[USER] For facial ROIs with motion magnitude > 0.15 px, report as a positive candidate the three structured evidence types of Eq. (A.5). ROIs at or below 0.15 px corresponding to anatomically expected but absent AUs are retained as negative evidence (below_gate=true)."""

L2_TEMPLATE = """[SYSTEM] You are a FACS-certified anatomical AU analyst. Convert the L1 (P layer) motion observations into an AU activation set and compute salience-weighted support Sup(e) across {E_query} using direction_fit in {FIT, PARTIAL}, magnitude > tau_a^m, and coherence > tau_c_gate (= 0.4), assigning w_a = min(1, mag / tau_a^sat)."""

L3_TEMPLATE = """[SYSTEM] You are an emotion-attribution expert grounded in the AU causal graph and the NOTEARS acyclicity function. Execute anchor-gated coarse routing (bilateral AU6/AU12 -> positive; AU1 & AU2 & (AU5|AU25|AU26) -> surprise; fallback -> negative), select e_route = argmax Sup(e), tier route_margin d_route at (tau_h=0.10, tau_l=0.05), and extract the highest-scoring causal path."""

L4_TEMPLATE = """[SYSTEM] You perform Multi-Hypothesis Verification (MHV) and token-masked Counterfactual Intervention (CF) on the top-3 L3 candidates (H1, H2, H3), evaluating anchor sufficiency S_suf, mutual exclusion Xi_{1,j}, path-deletion necessity Nec_i, counterfactual probability drop Delta_a, chain credibility S_CoT, and acceptance gate z_acc (abstaining to 'other' when f_suf = 0)."""

L5_TEMPLATE = """[SYSTEM] You are an expert in expression-prototype matching and confidence calibration. Compute prototype Jaccard coverage S_proto = |A_expr & A_proto| / |A_expr | A_proto|, record present/absent/masking AUs, fuse S_conf = 0.30*d_route + 0.30*S_suf(H1) + 0.20*S_proto + 0.20*I[Delta_P^max >= tau_cfi], and summarize the FACS evidence in one sentence."""


def build_qta_system_prompt() -> str:
    """Unified Q-T-A system instruction serializing L1-L5 inside <think> and decision fields in <answer>."""
    return (
        "You are MER-RL, a FACS-grounded causal micro-expression reasoning assistant. "
        "Reason strictly in five sequential layers inside <think>{...}</think> — "
        'L1 ("perception"), L2 ("mapping"), L3 ("causal"), L4 ("counterfactual"), and '
        'L5 ("meta_cognition") — where each layer consumes only its immediate predecessor '
        "and admitted AU evidence. Then emit <answer>{\"emotion\": ..., "
        "\"suppression_confidence\": ..., \"causally_necessary_AUs\": [...], "
        "\"confidence_final\": ...}</answer>."
    )


def build_qta_user_prompt(
    roi_records: Sequence[PhaseROIMotionRecord],
    dataset: str = "",
    candidate_emotions: Sequence[str] = ADJUDICATED_EMOTIONS,
) -> str:
    """Format 29-ROI two-phase motion records into the structured MotionPrompt user query."""
    salient = [
        r.to_l1_dict()
        for r in roi_records
        if (not r.below_gate) or len(r.au_candidates) > 0
    ]
    salient.sort(key=lambda item: (item["below_gate"], -float(item["magnitude_px"]), int(item["roi"])))
    compact_records = salient[:24]
    motion_json = json.dumps(compact_records, ensure_ascii=False, separators=(",", ":"))
    ds_tag = f" (benchmark: {dataset})" if dataset else ""
    cands = ", ".join(candidate_emotions)
    return (
        f"Analyze this micro-expression video clip{ds_tag} from its two-phase 29-ROI "
        f"optical-flow records and AU region tokens.\n"
        f"Candidate fine-grained emotions: [{cands}] (or 'other' via L4 abstention).\n"
        f"MotionPrompt records: {motion_json}\n"
        "Generate the five-layer HIP <think> JSON and final <answer> JSON."
    )


__all__ = [
    "L1_TEMPLATE",
    "L2_TEMPLATE",
    "L3_TEMPLATE",
    "L4_TEMPLATE",
    "L5_TEMPLATE",
    "build_qta_system_prompt",
    "build_qta_user_prompt",
]
