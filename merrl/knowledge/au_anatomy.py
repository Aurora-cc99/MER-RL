from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

ROI_ORDER: List[Tuple[str, str]] = [
    ("left_eye_lower_left", "Left Lower Eyelid (Left Side)"),
    ("left_eye_lower_center", "Left Lower Eyelid (Center)"),
    ("left_eye_lower_right", "Left Lower Eyelid (Right Side)"),
    ("right_eye_lower_left", "Right Lower Eyelid (Left Side)"),
    ("right_eye_lower_center", "Right Lower Eyelid (Center)"),
    ("right_eye_lower_right", "Right Lower Eyelid (Right Side)"),
    ("left_eye_upper_left", "Left Upper Eyelid (Outer)"),
    ("left_eye_upper_center", "Left Upper Eyelid (Inner)"),
    ("left_eye_aperture", "Left Eye Aperture"),
    ("right_eye_aperture", "Right Eye Aperture"),
    ("right_eye_upper_inner", "Right Upper Eyelid (Inner)"),
    ("right_eye_upper_outer", "Right Upper Eyelid (Outer)"),
    ("left_outer_brow", "Left Outer Eyebrow"),
    ("left_inner_brow", "Left Inner Eyebrow"),
    ("right_outer_brow", "Right Outer Eyebrow"),
    ("right_inner_brow", "Right Inner Eyebrow"),
    ("left_cheek_nasal", "Left Cheek & Nasal Wing"),
    ("right_cheek_nasal", "Right Cheek & Nasal Wing"),
    ("left_mouth_corner", "Left Mouth Corner"),
    ("right_mouth_corner", "Right Mouth Corner"),
    ("upper_lip_left", "Upper Lip (Left)"),
    ("upper_lip_right", "Upper Lip (Right)"),
    ("lip_margin_left", "Lip Margin (Left)"),
    ("lip_margin_right", "Lip Margin (Right)"),
    ("lower_lip_left", "Lower Lip (Left)"),
    ("lower_lip_right", "Lower Lip (Right)"),
    ("chin_left", "Chin Boss (Left)"),
    ("chin_right", "Chin Boss (Right)"),
    ("chin_center", "Chin Center"),
]

N_ROI: int = len(ROI_ORDER)
ROI_NAMES: List[str] = [name for name, _ in ROI_ORDER]
ROI_LABELS: Dict[str, str] = {name: label for name, label in ROI_ORDER}
ROI_INDEX: Dict[str, int] = {name: idx for idx, (name, _) in enumerate(ROI_ORDER, start=1)}
INDEX_TO_ROI: Dict[int, str] = {idx: name for name, idx in ROI_INDEX.items()}

CORE_12_AUS: Tuple[str, ...] = (
    "AU1",
    "AU2",
    "AU4",
    "AU5",
    "AU6",
    "AU7",
    "AU9",
    "AU10",
    "AU12",
    "AU14",
    "AU15",
    "AU17",
)

ALL_19_AUS: Tuple[str, ...] = (
    "AU1",
    "AU2",
    "AU4",
    "AU5",
    "AU6",
    "AU7",
    "AU9",
    "AU10",
    "AU12",
    "AU14",
    "AU15",
    "AU17",
    "AU20",
    "AU23",
    "AU24",
    "AU25",
    "AU26",
    "AU38",
    "AU43",
)

AU_ANATOMY: Dict[str, str] = {
    "AU1": "Inner Brow Raiser",
    "AU2": "Outer Brow Raiser",
    "AU4": "Brow Lowerer",
    "AU5": "Upper Lid Raiser",
    "AU6": "Cheek Raiser",
    "AU7": "Lid Tightener",
    "AU9": "Nose Wrinkler",
    "AU10": "Upper Lip Raiser",
    "AU12": "Lip Corner Puller",
    "AU14": "Dimpler",
    "AU15": "Lip Corner Depressor",
    "AU17": "Chin Raiser",
    "AU20": "Lip Stretcher",
    "AU23": "Lip Tightener",
    "AU24": "Lip Presser",
    "AU25": "Lips Part",
    "AU26": "Jaw Drop",
    "AU38": "Nostril Dilator",
    "AU43": "Eye Closure",
}

AU_PRIMARY_ROIS: Dict[str, Tuple[int, ...]] = {
    "AU1": (14, 16),
    "AU2": (13, 15),
    "AU4": (14, 16),
    "AU5": (7, 12),
    "AU6": (17, 18),
    "AU7": (7, 8, 11, 12),
    "AU9": (17, 18),
    "AU10": (21, 22),
    "AU12": (19, 20),
    "AU14": (19, 20),
    "AU15": (19, 20),
    "AU17": (27, 28),
    "AU20": (19, 20),
    "AU23": (23, 24),
    "AU24": (23, 24),
    "AU25": (25, 26),
    "AU26": (27, 28),
    "AU38": (17, 18),
    "AU43": (9, 10, 11, 12),
}

AU_SECONDARY_ROIS: Dict[str, Tuple[int, ...]] = {
    "AU1": (7, 11),
    "AU2": (7, 12),
    "AU4": (13, 15),
    "AU5": (8, 11),
    "AU6": (7, 12, 19, 20),
    "AU7": (),
    "AU9": (14, 16),
    "AU10": (17, 18),
    "AU12": (17, 18, 21),
    "AU14": (21, 22),
    "AU15": (23, 24),
    "AU17": (25, 26),
    "AU20": (23, 24),
    "AU23": (19, 20),
    "AU24": (19, 20),
    "AU25": (23, 24),
    "AU26": (25,),
    "AU38": (15, 16),
    "AU43": (),
}

AU_CANONICAL_DIRS: Dict[str, Tuple[float, ...]] = {
    "AU1": (90.0,),
    "AU2": (90.0,),
    "AU4": (270.0, 235.0, 305.0),
    "AU5": (90.0,),
    "AU6": (90.0, 65.0, 115.0),
    "AU7": (90.0, 270.0),
    "AU9": (90.0, 65.0, 115.0),
    "AU10": (90.0,),
    "AU12": (45.0, 135.0),
    "AU14": (180.0, 0.0, 198.0, 342.0),
    "AU15": (225.0, 315.0, 270.0),
    "AU17": (90.0,),
    "AU20": (180.0, 0.0),
    "AU23": (0.0, 180.0),
    "AU24": (270.0,),
    "AU25": (270.0,),
    "AU26": (270.0,),
    "AU38": (0.0, 180.0),
    "AU43": (270.0,),
}

AU_PREFERRED_PHASE: Dict[str, str] = {au: "rise" for au in ALL_19_AUS}

SYMMETRIC_ROI_PAIRS: Dict[str, Tuple[int, int]] = {
    "AU1": (14, 16),
    "AU2": (13, 15),
    "AU4": (14, 16),
    "AU5": (7, 12),
    "AU6": (17, 18),
    "AU10": (21, 22),
    "AU12": (19, 20),
    "AU14": (19, 20),
    "AU15": (19, 20),
    "AU17": (27, 28),
    "AU24": (23, 24),
}

AU_SYNERGISTS: Tuple[Tuple[str, str], ...] = (
    ("AU1", "AU2"),
    ("AU2", "AU5"),
    ("AU1", "AU5"),
    ("AU4", "AU7"),
    ("AU4", "AU9"),
    ("AU7", "AU9"),
    ("AU9", "AU10"),
    ("AU4", "AU10"),
    ("AU4", "AU14"),
    ("AU7", "AU14"),
    ("AU4", "AU24"),
    ("AU7", "AU24"),
    ("AU6", "AU12"),
    ("AU12", "AU14"),
    ("AU14", "AU24"),
    ("AU24", "AU17"),
    ("AU17", "AU15"),
    ("AU14", "AU15"),
)

AU_ANTAGONISTS: Tuple[Tuple[str, str], ...] = (
    ("AU4", "AU1"),
    ("AU4", "AU2"),
    ("AU4", "AU12"),
    ("AU12", "AU15"),
    ("AU12", "AU24"),
    ("AU5", "AU7"),
    ("AU5", "AU43"),
    ("AU24", "AU25"),
    ("AU6", "AU4"),
)


def canonical_au_code(raw: object) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return None
    return f"AU{int(digits)}"


def parse_laterality(raw: object) -> Tuple[Optional[str], Optional[str]]:
    if raw is None:
        return None, None
    text = str(raw).strip().upper()
    base = canonical_au_code(text)
    if base is None:
        return None, None
    side = None
    if text.endswith("L"):
        side = "L"
    elif text.endswith("R"):
        side = "R"
    return base, side


def linked_rois_of(au: str, include_secondary: bool = True) -> List[int]:
    code = canonical_au_code(au) or au
    rois = list(AU_PRIMARY_ROIS.get(code, ()))
    if include_secondary:
        for sec in AU_SECONDARY_ROIS.get(code, ()):
            if sec not in rois:
                rois.append(sec)
    return rois


def candidate_aus_for_roi(roi_index: int) -> List[str]:
    out: List[str] = []
    for au in ALL_19_AUS:
        if roi_index in AU_PRIMARY_ROIS.get(au, ()) or roi_index in AU_SECONDARY_ROIS.get(au, ()):
            out.append(au)
    return out


def angular_distance(a_deg: float, b_deg: float) -> float:
    diff = abs(float(a_deg) - float(b_deg)) % 360.0
    return diff if diff <= 180.0 else 360.0 - diff


def min_sector_deviation(angle_deg: float, au: str) -> float:
    code = canonical_au_code(au) or au
    sectors = AU_CANONICAL_DIRS.get(code, ())
    if not sectors:
        return 180.0
    return min(angular_distance(angle_deg, ref) for ref in sectors)


def direction_fit(
    angle_deg: float,
    au: str,
    fit_deg: float = 35.0,
    partial_deg: float = 70.0,
) -> str:
    delta = min_sector_deviation(angle_deg, au)
    if delta <= fit_deg:
        return "FIT"
    if delta <= partial_deg:
        return "PARTIAL"
    return "NO-FIT"


def direction_fit_credibility(
    angle_deg: float,
    au: str,
    fit_deg: float = 35.0,
    partial_deg: float = 70.0,
) -> float:
    delta = min_sector_deviation(angle_deg, au)
    if delta <= fit_deg:
        return round(1.0 - 0.25 * (delta / max(fit_deg, 1e-6)), 4)
    if delta <= partial_deg:
        span = max(partial_deg - fit_deg, 1e-6)
        return round(0.75 - 0.45 * ((delta - fit_deg) / span), 4)
    rem = max(180.0 - partial_deg, 1e-6)
    return round(max(0.0, 0.20 * (1.0 - (delta - partial_deg) / rem)), 4)


def compass_sector_label(angle_deg: float) -> str:
    angle = float(angle_deg) % 360.0
    edges = (
        (22.5, "right"),
        (67.5, "up-right"),
        (112.5, "up"),
        (157.5, "up-left"),
        (202.5, "left"),
        (247.5, "down-left"),
        (292.5, "down"),
        (337.5, "down-right"),
    )
    for boundary, label in edges:
        if angle < boundary:
            return label
    return "right"


def compass_sector_index(angle_deg: float) -> int:
    labels = (
        "right",
        "up-right",
        "up",
        "up-left",
        "left",
        "down-left",
        "down",
        "down-right",
    )
    return labels.index(compass_sector_label(angle_deg))


__all__ = [
    "ROI_ORDER",
    "N_ROI",
    "ROI_NAMES",
    "ROI_LABELS",
    "ROI_INDEX",
    "INDEX_TO_ROI",
    "CORE_12_AUS",
    "ALL_19_AUS",
    "AU_ANATOMY",
    "AU_PRIMARY_ROIS",
    "AU_SECONDARY_ROIS",
    "AU_CANONICAL_DIRS",
    "AU_PREFERRED_PHASE",
    "SYMMETRIC_ROI_PAIRS",
    "AU_SYNERGISTS",
    "AU_ANTAGONISTS",
    "canonical_au_code",
    "parse_laterality",
    "linked_rois_of",
    "candidate_aus_for_roi",
    "angular_distance",
    "min_sector_deviation",
    "direction_fit",
    "direction_fit_credibility",
    "compass_sector_label",
    "compass_sector_index",
]
