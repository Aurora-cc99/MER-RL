from __future__ import annotations

import json
from typing import Sequence

from ..schemas import ADJUDICATED_EMOTIONS, PhaseROIMotionRecord

L1_TEMPLATE = """[SYSTEM] For each retained ROI, report phase, magnitude, direction, coherence and directional agreement with candidate AUs. Mark motions at or below 0.15 pixels as below_gate."""

L2_TEMPLATE = """[SYSTEM] Map motion-supported AUs to primary ROIs. Require a full or partial directional match, magnitude above the AU threshold, and coherence above 0.40. Normalize the largest retained magnitude by the saturation threshold, capped at 1. Report AU12 asymmetry, routing support and the weighted mean separately."""

L3_TEMPLATE = """[SYSTEM] Route AU6 or AU12 to positive unless AU12 is asymmetric. Otherwise route AU1 and AU2 with AU5, AU25 or AU26 to surprise, and all remaining cases to negative. Select the highest support on the route and the two highest remaining scores across all labels. Use the unrounded margin for the tier and report the best path of one to three distinct AUs."""

L4_TEMPLATE = """[SYSTEM] Verify all three hypotheses. Require at least 0.50 anchor coverage. Confirm the first only if it also exceeds both rivals in coverage or excludes both. Otherwise return other. Test eligible path deletions separately from fixed-response token masking. Report score drops, credibility and acceptance."""

L5_TEMPLATE = """[SYSTEM] List expressed AUs, missing prototype AUs and extra AUs. Report Jaccard coverage and combine the routing margin, anchor sufficiency, coverage and masking indicator with weights 0.30, 0.30, 0.20 and 0.20. Describe the movements in one sentence."""


def build_qta_system_prompt() -> str:
    return (
        "Analyze facial motion with FACS. Return <think> JSON with five ordered blocks "
        "perception (L1), mapping (L2), causal (L3), counterfactual (L4), "
        "meta_cognition (L5). Close </think>, then return <answer> JSON with "
        "emotion, causally_necessary_AUs, suppression_confidence (prototype coverage) "
        "and confidence_final. Close </answer>."
    )


def build_qta_user_prompt(
    roi_records: Sequence[PhaseROIMotionRecord],
    dataset: str = "",
    candidate_emotions: Sequence[str] = ADJUDICATED_EMOTIONS,
    include_motion: bool = True,
) -> str:
    ds_tag = f" (benchmark: {dataset})" if dataset else ""
    prompt = (
        f"Analyze the facial motion and AU evidence for this clip{ds_tag}. "
        f"Candidate emotions: {', '.join(candidate_emotions)}. "
        "Use other only for an L4 abstention."
    )
    if not include_motion:
        return prompt
    salient = sorted(
        (r for r in roi_records if not r.below_gate or r.au_candidates),
        key=lambda r: (r.below_gate, -r.magnitude_px, r.roi),
    )
    records = [
        [r.phase, int(r.roi), round(float(r.magnitude_px), 4),
         round(float(r.direction_deg), 2), round(float(r.coherence), 4)]
        for phase in ("rise", "fall")
        for r in [rec for rec in salient if rec.phase == phase][:4]
    ]
    motion = json.dumps(records, separators=(",", ":"))
    return f"{prompt}\nMotion [phase,ROI,pixels,degrees,coherence]: {motion}"


__all__ = [
    "L1_TEMPLATE",
    "L2_TEMPLATE",
    "L3_TEMPLATE",
    "L4_TEMPLATE",
    "L5_TEMPLATE",
    "build_qta_system_prompt",
    "build_qta_user_prompt",
]
