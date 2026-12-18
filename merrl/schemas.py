from __future__ import annotations

import json
import math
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


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields)}


def _array(item):
    return {"type": "array", "items": item}


_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
_TEXT = {"type": "string"}
_AU = {"type": "integer", "minimum": 1}
_BIT = {"type": "integer", "minimum": 0, "maximum": 1}
_LABEL = {"enum": list(ALL_FINE_EMOTIONS)}
_CANDIDATE = {"enum": list(ADJUDICATED_EMOTIONS)}
_SCORES = _object(emotion=_CANDIDATE, score=_UNIT)
_CONFIDENCE = {"suppression_confidence": _UNIT, "confidence_final": _UNIT}

QTA_JSON_SCHEMA = _object(
    think=_object(
        perception=_object(
            layer={"const": "L1"},
            motion_observations=_array(_object(
                phase={"enum": ["rise", "fall"]},
                roi={"type": "integer", "minimum": 1, "maximum": 29},
                magnitude_px={"type": "number", "minimum": 0},
                direction_deg={"type": "number", "minimum": 0, "maximum": 360},
                coherence=_UNIT, below_gate={"type": "boolean"},
                au_candidates=_array(_object(au=_AU, direction_fit=_TEXT)),
            )),
        ),
        mapping=_object(
            layer={"const": "L2"},
            detected_AUs=_array(_object(au=_AU, weight=_UNIT)),
            suppressed_AUs=_array(_object(au=_AU, reason=_TEXT)),
            asymmetry_flag={"type": "boolean"},
            support_preview=_array(_object(emotion=_CANDIDATE, score=_UNIT, eq3_raw=_UNIT)),
        ),
        causal=_object(
            layer={"const": "L3"}, coarse_emotion={"enum": list(COARSE_EMOTIONS)},
            fine_emotion=_CANDIDATE, support=_UNIT, route_margin=_UNIT,
            confidence={"enum": ["CONFIDENT", "MODERATE", "AMBIGUOUS"]},
            anchor_AUs_active=_array(_AU), contextual_AUs_active=_array(_AU),
            scores_table=_array(_SCORES), causal_chain=_TEXT,
        ),
        counterfactual=_object(
            layer={"const": "L4"},
            hypotheses=_array(_object(
                emotion=_CANDIDATE, ES=_UNIT, excluded_by={"type": ["string", "null"]},
            )),
            necessity_analysis=_array(_object(AU=_AU, e_without=_LABEL, Nec_flag=_BIT)),
            counterfactual_analysis=_array(_object(AU=_AU, delta_a=_UNIT)),
            verdict=_object(
                primary_emotion=_LABEL, revised_emotion={"enum": [None, *ALL_FINE_EMOTIONS]},
                delta_P_mean=_UNIT, delta_P_max=_UNIT, S_CoT=_UNIT, z_acc=_BIT,
            ),
        ),
        meta_cognition=_object(
            layer={"const": "L5"}, present_AUs=_array(_AU), absent_AUs=_array(_AU),
            masking_AUs=_array(_AU), anatomical_description=_TEXT,
            final_emotion=_LABEL, **_CONFIDENCE,
        ),
    ),
    answer=_object(
        emotion=_LABEL, causally_necessary_AUs=_array(_AU), **_CONFIDENCE,
    ),
)


@dataclass
class PhaseROIMotionRecord:

    phase: str
    roi: int
    region_name: str
    direction_deg: float
    direction_label: str
    magnitude_px: float
    magnitude_class: str
    coherence: float
    coherence_label: str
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

    think: Dict[str, Any] = field(default_factory=dict)
    answer: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    valid_tags: bool = False
    valid_json: bool = False

    def _stage(self, key: str) -> Dict[str, Any]:
        block = self.think.get(key)
        return block if isinstance(block, dict) else {}

    @property
    def predicted_emotion(self) -> str:
        emo = self.answer.get("emotion") or self._stage("meta_cognition").get("final_emotion")
        emo = str(emo).strip().lower()
        return emo if emo in ALL_FINE_EMOTIONS else "other"

    @property
    def necessary_aus(self) -> List[str]:
        return _au_codes(self.answer.get("causally_necessary_AUs"))

    @property
    def activated_aus(self) -> List[str]:
        mapping = self._stage("mapping")
        rows = mapping.get("detected_AUs", mapping.get("activated"))
        return _au_codes(rows, "au") or self.necessary_aus

    @property
    def path_aus(self) -> List[str]:
        chain = self._stage("causal").get("causal_chain")
        if isinstance(chain, str):
            return [
                f"AU{int(m)}" for m in re.findall(r"\bAU\s*([0-9]{1,3})\b", chain, re.I)
            ]
        return _au_codes(self._stage("counterfactual").get("counterfactual_analysis"), "AU")

    @property
    def routed_emotion(self) -> str:
        return str(self._stage("causal").get("fine_emotion", "")).strip().lower()

    @property
    def delta_p_max(self) -> float:
        cf = self._stage("counterfactual")
        verdict = cf.get("verdict")
        if isinstance(verdict, dict) and "delta_P_max" in verdict:
            return _unit_score(verdict["delta_P_max"])
        rows = cf.get("counterfactual_analysis")
        if not isinstance(rows, list):
            return 0.0
        return max((_unit_score(r.get("delta_a")) for r in rows if isinstance(r, dict)), default=0.0)

    @property
    def z_acc(self) -> int:
        verdict = self._stage("counterfactual").get("verdict")
        gate = verdict.get("z_acc") if isinstance(verdict, dict) else None
        return int(type(gate) is int and gate == 1)

    @property
    def anatomical_description(self) -> str:
        return str(self._stage("meta_cognition").get("anatomical_description", ""))

    def serialize(self) -> str:
        think_json = json.dumps(self.think, ensure_ascii=False, separators=(",", ":"))
        answer_json = json.dumps(self.answer, ensure_ascii=False, separators=(",", ":"))
        return f"{THINK_OPEN}{think_json}{THINK_CLOSE}\n{ANSWER_OPEN}{answer_json}{ANSWER_CLOSE}"


def _au_codes(rows, key=None):
    if not isinstance(rows, (list, tuple)):
        return []
    codes = []
    for entry in rows:
        val = entry.get(key) if key and isinstance(entry, dict) else entry
        if type(val) is int and 0 < val < 1000:
            code = f"AU{val}"
            if code not in codes:
                codes.append(code)
    return codes


def _unit_score(value):
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else 0.0


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _strict_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite number")
    return value


def _parse_block(matches):
    if len(matches) != 1:
        return None
    try:
        value = json.loads(
            matches[0].group(1), object_pairs_hook=_strict_object,
            parse_float=_finite_float, parse_constant=_finite_float,
        )
    except (ValueError, RecursionError, OverflowError):
        return None
    return value if isinstance(value, dict) else None


def parse_qta_response(raw_text: str) -> QTAResponse:
    text = (raw_text or "").strip()
    thoughts = list(_THINK_RE.finditer(text))
    answers = list(_ANSWER_RE.finditer(text))
    valid_tags = (
        len(thoughts) == len(answers) == 1
        and all(text.count(tag) == 1 for tag in (THINK_OPEN, THINK_CLOSE, ANSWER_OPEN, ANSWER_CLOSE))
        and thoughts[0].start() == 0 and answers[0].end() == len(text)
        and thoughts[0].end() <= answers[0].start()
        and not text[thoughts[0].end():answers[0].start()].strip()
    )
    think = _parse_block(thoughts)
    answer = _parse_block(answers)
    return QTAResponse(
        think=think or {}, answer=answer or {}, raw_text=raw_text,
        valid_tags=valid_tags, valid_json=think is not None and answer is not None,
    )


def _check_fields(value, schema):
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return False, False
        complete = True
        valid = True
        for name in schema["required"]:
            if name not in value:
                complete = False
                continue
            has_fields, in_range = _check_fields(value[name], schema["properties"][name])
            complete &= has_fields
            valid &= in_range
        return complete, valid
    if kind == "array":
        if not isinstance(value, list):
            return False, False
        checks = [_check_fields(item, schema["items"]) for item in value]
        return all(c for c, _ in checks), all(v for _, v in checks)
    if kind in ("number", "integer"):
        numeric = type(value) is int or (kind == "number" and type(value) is float)
        return True, numeric and schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)
    if "const" in schema:
        return value == schema["const"], True
    if "enum" in schema:
        return True, value in schema["enum"]
    if kind == "boolean":
        return isinstance(value, bool), True
    return isinstance(value, str) or (value is None and "null" in kind), True


def verify_qta_format(
    raw_text: str,
    min_chars: int = 120,
    max_chars: int = 8192,
) -> Tuple[float, Dict[str, int]]:
    parsed = parse_qta_response(raw_text)
    complete, in_range = _check_fields(
        {"think": parsed.think, "answer": parsed.answer}, QTA_JSON_SCHEMA,
    )
    in_range &= all(name in parsed.answer for name in _CONFIDENCE)
    order = [key for key in parsed.think if key in QTA_JSON_SCHEMA["properties"]["think"]["properties"]]
    complete &= order == [key for key, _ in HIP_LAYER_KEYS]
    checks = {
        "b1_json_validity": int(parsed.valid_json),
        "b2_layer_completeness": int(parsed.valid_json and complete),
        "b3_numerical_range": int(parsed.valid_json and in_range),
        "b4_tag_closure": int(parsed.valid_tags),
        "b5_length_compliance": int(min_chars <= len((raw_text or "").strip()) <= max_chars),
    }
    return sum(checks.values()) / 5.0, checks


def locate_response_layer_char_spans(raw_text: str) -> Dict[int, Tuple[int, int]]:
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
