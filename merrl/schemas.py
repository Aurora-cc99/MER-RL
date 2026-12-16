"""Structured contracts, sample records, and Q-T-A JSON Schema verification for MER-RL.

Implements Section III-A, Section IV-A (Eq. 13 format reward checks b_{i,1}..b_{i,5}),
and Supplementary Appendix C.1-C.6 (<think> L1-L5 JSON sub-blocks + <answer> JSON block).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"

ADJUDICATED_EMOTIONS: Tuple[str, ...] = (
    "happiness",
    "surprise",
    "disgust",
    "anger",
    "fear",
    "sadness",
    "contempt",
    "repression",
)
ALL_FINE_EMOTIONS: Tuple[str, ...] = ADJUDICATED_EMOTIONS + ("other",)
COARSE_EMOTIONS: Tuple[str, ...] = ("positive", "surprise", "negative")

HIP_LAYER_KEYS: Tuple[Tuple[str, str], ...] = (
    ("perception", "L1"),
    ("mapping", "L2"),
    ("causal", "L3"),
    ("counterfactual", "L4"),
    ("meta_cognition", "L5"),
)

# Executable JSON Schema from Supplementary Appendix C.6 verifying R_format (Eq. 13).
QTA_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "think": {
            "type": "object",
            "properties": {
                "perception": {
                    "type": "object",
                    "properties": {
                        "layer": {"const": "L1"},
                        "motion_observations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "magnitude_px": {"type": "number"},
                                    "below_gate": {"type": "boolean"},
                                },
                            },
                        },
                    },
                    "required": ["layer"],
                },
                "mapping": {
                    "type": "object",
                    "properties": {"layer": {"const": "L2"}},
                    "required": ["layer"],
                },
                "causal": {
                    "type": "object",
                    "properties": {"layer": {"const": "L3"}},
                    "required": ["layer"],
                },
                "counterfactual": {
                    "type": "object",
                    "properties": {"layer": {"const": "L4"}},
                    "required": ["layer"],
                },
                "meta_cognition": {
                    "type": "object",
                    "properties": {"layer": {"const": "L5"}},
                    "required": ["layer"],
                },
            },
            "required": [
                "perception",
                "mapping",
                "causal",
                "counterfactual",
                "meta_cognition",
            ],
        },
        "answer": {
            "type": "object",
            "properties": {
                "emotion": {
                    "type": "string",
                    "enum": [
                        "surprise",
                        "happiness",
                        "disgust",
                        "fear",
                        "sadness",
                        "anger",
                        "contempt",
                        "repression",
                        "other",
                    ],
                },
                "suppression_confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "causally_necessary_AUs": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "confidence_final": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
            },
            "required": [
                "emotion",
                "suppression_confidence",
                "causally_necessary_AUs",
                "confidence_final",
            ],
        },
    },
    "required": ["think", "answer"],
}


@dataclass
class PhaseROIMotionRecord:
    """Structured ROI motion record o_{p,r} = (o^T_{p,r}, o^E_{p,r}, o^C_{p,r}) (Eq. A.5)."""

    phase: str  # "rise" (onset-to-apex) or "fall" (apex-to-offset)
    roi: int  # 1..29
    region_name: str
    direction_deg: float
    direction_label: str
    magnitude_px: float
    magnitude_class: str  # "Micro" | "Moderate" | "Macro"
    coherence: float
    coherence_label: str  # "Low" | "Medium" | "High"
    below_gate: bool
    kappa_m: float = 0.0
    kappa_c: float = 0.0
    kappa_f: Dict[str, float] = field(default_factory=dict)
    au_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def to_l1_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "roi": int(self.roi),
            "region_name": self.region_name,
            "au_candidates": list(self.au_candidates),
            "direction_deg": round(float(self.direction_deg), 2),
            "direction_label": self.direction_label,
            "magnitude_px": round(float(self.magnitude_px), 4),
            "magnitude_class": self.magnitude_class,
            "coherence": round(float(self.coherence), 4),
            "coherence_label": self.coherence_label,
            "below_gate": bool(self.below_gate),
        }


@dataclass
class MESample:
    """Single micro-expression clip sample across the five public benchmarks."""

    sample_id: str
    dataset: str
    subject: str
    clip: str
    onset: int
    apex: int
    offset: int
    fine_label: str = ""
    coarse_label: str = ""
    raw_label: str = ""
    aus: List[str] = field(default_factory=list)
    keyframe_rels: List[str] = field(default_factory=list)
    rise_flow_rel: str = ""
    fall_flow_rel: str = ""
    split: str = "train"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def au_ints(self) -> List[int]:
        out: List[int] = []
        for code in self.aus:
            digits = "".join(ch for ch in str(code) if ch.isdigit())
            if digits:
                val = int(digits)
                if val not in out:
                    out.append(val)
        return sorted(out)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QTAResponse:
    """Parsed five-layer HIP <think> + <answer> structured response."""

    think: Dict[str, Any] = field(default_factory=dict)
    answer: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    valid_tags: bool = False
    valid_json: bool = False

    @property
    def predicted_emotion(self) -> str:
        emo = str(self.answer.get("emotion", "")).strip().lower()
        if not emo:
            emo = (
                str(self.think.get("meta_cognition", {}).get("final_emotion", ""))
                .strip()
                .lower()
            )
        return emo if emo in ALL_FINE_EMOTIONS else "other"

    @property
    def necessary_aus(self) -> List[str]:
        raw = self.answer.get("causally_necessary_AUs", [])
        out: List[str] = []
        if isinstance(raw, (list, tuple)):
            for item in raw:
                digits = "".join(ch for ch in str(item) if ch.isdigit())
                if digits:
                    code = f"AU{int(digits)}"
                    if code not in out:
                        out.append(code)
        return out

    @property
    def activated_aus(self) -> List[str]:
        mapping = self.think.get("mapping", {})
        out: List[str] = []
        detected = mapping.get("detected_AUs") or mapping.get("activated") or []
        for entry in detected:
            if isinstance(entry, dict):
                if entry.get("activated", True) is False:
                    continue
                au_val = entry.get("au")
            else:
                au_val = entry
            digits = "".join(ch for ch in str(au_val) if ch.isdigit())
            if digits:
                code = f"AU{int(digits)}"
                if code not in out:
                    out.append(code)
        if not out:
            return self.necessary_aus
        return out

    @property
    def path_aus(self) -> List[str]:
        """Extract causal path AUs A_P from L3 causal_chain or L4 counterfactual_analysis."""
        out: List[str] = []
        cf = self.think.get("counterfactual", {})
        if isinstance(cf, dict):
            for item in cf.get("counterfactual_analysis", []) or []:
                if isinstance(item, dict) and "AU" in item:
                    digits = "".join(ch for ch in str(item["AU"]) if ch.isdigit())
                    if digits:
                        code = f"AU{int(digits)}"
                        if code not in out:
                            out.append(code)
        if out:
            return out
        chain_raw = str(self.think.get("causal", {}).get("causal_chain", ""))
        for m in re.finditer(r"\bAU\s*(\d+)", chain_raw, flags=re.IGNORECASE):
            code = f"AU{int(m.group(1))}"
            if code not in out:
                out.append(code)
        return out if out else self.necessary_aus

    @property
    def routed_emotion(self) -> str:
        causal = self.think.get("causal", {})
        return str(causal.get("fine_emotion", "")).strip().lower()

    @property
    def delta_p_max(self) -> float:
        cf = self.think.get("counterfactual", {})
        verdict = cf.get("verdict", {}) if isinstance(cf, dict) else {}
        if "delta_P_max" in verdict:
            try:
                return float(verdict["delta_P_max"])
            except (TypeError, ValueError):
                pass
        analyses = cf.get("counterfactual_analysis", []) if isinstance(cf, dict) else []
        vals = []
        for item in analyses:
            if isinstance(item, dict) and "delta_a" in item:
                try:
                    vals.append(float(item["delta_a"]))
                except (TypeError, ValueError):
                    continue
        return max(vals) if vals else 0.0

    @property
    def z_acc(self) -> int:
        cf = self.think.get("counterfactual", {})
        verdict = cf.get("verdict", {}) if isinstance(cf, dict) else {}
        try:
            return int(verdict.get("z_acc", 0))
        except (TypeError, ValueError):
            return 0

    @property
    def anatomical_description(self) -> str:
        mc = self.think.get("meta_cognition", {})
        if isinstance(mc, dict):
            return str(mc.get("anatomical_description", ""))
        return ""

    def serialize(self) -> str:
        think_json = json.dumps(self.think, ensure_ascii=False, separators=(",", ":"))
        answer_json = json.dumps(self.answer, ensure_ascii=False, separators=(",", ":"))
        return f"{THINK_OPEN}{think_json}{THINK_CLOSE}\n{ANSWER_OPEN}{answer_json}{ANSWER_CLOSE}"


_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def parse_qta_response(raw_text: str) -> QTAResponse:
    """Parse a raw MLLM completion into QTAResponse (<think> L1-L5 + <answer>)."""
    text = raw_text or ""
    think_matches = list(_THINK_RE.finditer(text))
    answer_matches = list(_ANSWER_RE.finditer(text))

    valid_tags = (
        len(think_matches) >= 1
        and len(answer_matches) == 1
        and text.count("<think>") == text.count("</think>")
        and text.count("<answer>") == text.count("</answer>")
    )

    think_obj: Dict[str, Any] = {}
    answer_obj: Dict[str, Any] = {}
    think_ok = False
    answer_ok = False

    if len(think_matches) == 1:
        try:
            parsed = json.loads(think_matches[0].group(1))
            if isinstance(parsed, dict):
                think_obj = parsed
                think_ok = True
        except Exception:
            think_ok = False
    elif len(think_matches) > 1:
        # Support multi-block <think>{"perception":...}</think> serialization as well
        merged_ok = True
        for m in think_matches:
            try:
                part = json.loads(m.group(1))
                if isinstance(part, dict):
                    think_obj.update(part)
                else:
                    merged_ok = False
            except Exception:
                merged_ok = False
        think_ok = merged_ok and bool(think_obj)

    if len(answer_matches) >= 1:
        try:
            parsed_ans = json.loads(answer_matches[-1].group(1))
            if isinstance(parsed_ans, dict):
                answer_obj = parsed_ans
                answer_ok = True
        except Exception:
            answer_ok = False

    return QTAResponse(
        think=think_obj,
        answer=answer_obj,
        raw_text=text,
        valid_tags=valid_tags,
        valid_json=(think_ok and answer_ok),
    )


def verify_qta_format(
    raw_text: str,
    min_chars: int = 120,
    max_chars: int = 8192,
) -> Tuple[float, Dict[str, int]]:
    """Evaluate the 5 binary format checks b_{i,1}..b_{i,5} of Eq. (13) & Appendix C.6.

    Checks:
      b_1: JSON validity of both <think> and <answer> payloads (plus schema conformance)
      b_2: Layer completeness (L1..L5 sub-blocks present with matching layer tags + required answer keys)
      b_3: Numerical range compliance (suppression_confidence, confidence_final in [0, 1])
      b_4: Tag closure (<think>...</think> followed by <answer>...</answer>)
      b_5: Length compliance (min_chars <= len(raw_text) <= max_chars, anti-stacking)
    """
    parsed = parse_qta_response(raw_text)
    text = (raw_text or "").strip()

    # b_4: Tag closure & ordering
    think_end = text.rfind("</think>")
    ans_start = text.find("<answer>")
    b_tag_closure = int(
        parsed.valid_tags and think_end != -1 and ans_start != -1 and think_end < ans_start
    )

    # b_1: JSON validity
    b_json_valid = int(parsed.valid_json)

    # b_2: Layer completeness (L1..L5 + 4 answer keys)
    layers_complete = True
    for key, expected_tag in HIP_LAYER_KEYS:
        sub = parsed.think.get(key)
        if not isinstance(sub, dict) or sub.get("layer") != expected_tag:
            layers_complete = False
            break
    ans_req = (
        "emotion",
        "suppression_confidence",
        "causally_necessary_AUs",
        "confidence_final",
    )
    if not all(k in parsed.answer for k in ans_req):
        layers_complete = False
    if parsed.answer.get("emotion") not in ALL_FINE_EMOTIONS:
        layers_complete = False
    if not isinstance(parsed.answer.get("causally_necessary_AUs"), list):
        layers_complete = False
    b_layer_complete = int(parsed.valid_json and layers_complete)

    # Optional jsonschema cross-check when installed
    if b_json_valid and b_layer_complete:
        try:
            import jsonschema

            jsonschema.validate(
                instance={"think": parsed.think, "answer": parsed.answer},
                schema=QTA_JSON_SCHEMA,
            )
        except ImportError:
            pass
        except Exception:
            b_json_valid = 0

    # b_3: Numerical range checks [0, 1]
    b_num_range = 0
    if parsed.valid_json:
        try:
            sc = float(parsed.answer["suppression_confidence"])
            cf = float(parsed.answer["confidence_final"])
            aus_ok = all(
                isinstance(x, int) and not isinstance(x, bool)
                for x in parsed.answer.get("causally_necessary_AUs", [])
            )
            range_ok = (0.0 <= sc <= 1.0) and (0.0 <= cf <= 1.0) and aus_ok
            # Check L1 magnitude >= 0 and coherence in [0, 1] if present
            obs = parsed.think.get("perception", {}).get("motion_observations", [])
            if isinstance(obs, list):
                for item in obs:
                    if isinstance(item, dict):
                        if "magnitude_px" in item and float(item["magnitude_px"]) < 0.0:
                            range_ok = False
                        if "coherence" in item and not (0.0 <= float(item["coherence"]) <= 1.0):
                            range_ok = False
            b_num_range = int(range_ok)
        except (KeyError, TypeError, ValueError):
            b_num_range = 0

    # b_5: Length compliance
    b_length = int(min_chars <= len(text) <= max_chars)

    checks = {
        "b1_json_validity": b_json_valid,
        "b2_layer_completeness": b_layer_complete,
        "b3_numerical_range": b_num_range,
        "b4_tag_closure": b_tag_closure,
        "b5_length_compliance": b_length,
    }
    r_format = sum(checks.values()) / 5.0
    return round(float(r_format), 5), checks


def locate_response_layer_char_spans(raw_text: str) -> Dict[int, Tuple[int, int]]:
    """Locate character spans of layers l=1..5 (inside <think>) and l=6 (<answer>).

    Used to map response token offsets to HIP layer indices ell(t) in {1..6}
    for token-level causal masking (Eq. 4) and RPGPO stage returns (Eqs. 17-19).
    """
    text = raw_text or ""
    spans: Dict[int, Tuple[int, int]] = {}
    layer_markers = [
        (1, '"perception"'),
        (2, '"mapping"'),
        (3, '"causal"'),
        (4, '"counterfactual"'),
        (5, '"meta_cognition"'),
    ]
    think_close_pos = text.rfind("</think>")
    ans_open_pos = text.find("<answer>")
    end_of_think = think_close_pos + len("</think>") if think_close_pos != -1 else (
        ans_open_pos if ans_open_pos != -1 else len(text)
    )

    found: List[Tuple[int, int]] = []
    for layer_id, key_str in layer_markers:
        pos = text.find(key_str)
        if pos != -1 and pos < end_of_think:
            found.append((layer_id, pos))
    found.sort(key=lambda pair: pair[1])

    for idx, (layer_id, start_pos) in enumerate(found):
        if idx == 0:
            start_pos = 0
        next_pos = found[idx + 1][1] if idx + 1 < len(found) else end_of_think
        spans[layer_id] = (start_pos, next_pos)

    if ans_open_pos != -1:
        spans[6] = (ans_open_pos, len(text))
    elif end_of_think < len(text):
        spans[6] = (end_of_think, len(text))

    return spans


__all__ = [
    "THINK_OPEN",
    "THINK_CLOSE",
    "ANSWER_OPEN",
    "ANSWER_CLOSE",
    "ADJUDICATED_EMOTIONS",
    "ALL_FINE_EMOTIONS",
    "COARSE_EMOTIONS",
    "HIP_LAYER_KEYS",
    "QTA_JSON_SCHEMA",
    "PhaseROIMotionRecord",
    "MESample",
    "QTAResponse",
    "parse_qta_response",
    "verify_qta_format",
    "locate_response_layer_char_spans",
]
