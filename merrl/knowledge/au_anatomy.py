"""FACS 29-ROI anatomical definitions, ROI-AU assignments, and direction sectors.

Implements the anatomical specifications of Supplementary Appendix A.1 (Table A.1)
and Appendix A.2 (Expert-Description 29-ROI partition and circular deviation gates).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

# 29-region FACS partition aligned with Table A.1 primary (PRI) and secondary (SEC) ROI indices (1..29).
ROI_ORDER: List[Tuple[str, str]] = [
    ("left_eye_lower_left", "Left Lower Eyelid (Left Side)"),         # 1
    ("left_eye_lower_center", "Left Lower Eyelid (Center)"),          # 2
    ("left_eye_lower_right", "Left Lower Eyelid (Right Side)"),       # 3
    ("right_eye_lower_left", "Right Lower Eyelid (Left Side)"),       # 4
    ("right_eye_lower_center", "Right Lower Eyelid (Center)"),        # 5
    ("right_eye_lower_right", "Right Lower Eyelid (Right Side)"),     # 6
    ("left_eye_upper_left", "Left Upper Eyelid (Outer)"),             # 7
    ("left_eye_upper_center", "Left Upper Eyelid (Inner)"),           # 8
    ("left_eye_aperture", "Left Eye Aperture"),                       # 9
    ("right_eye_aperture", "Right Eye Aperture"),                     # 10
    ("right_eye_upper_inner", "Right Upper Eyelid (Inner)"),          # 11
    ("right_eye_upper_outer", "Right Upper Eyelid (Outer)"),          # 12
    ("left_outer_brow", "Left Outer Eyebrow"),                        # 13
    ("left_inner_brow", "Left Inner Eyebrow"),                        # 14
    ("right_outer_brow", "Right Outer Eyebrow"),                      # 15
    ("right_inner_brow", "Right Inner Eyebrow"),                      # 16
    ("left_cheek_nasal", "Left Cheek & Nasal Wing"),                  # 17
    ("right_cheek_nasal", "Right Cheek & Nasal Wing"),                # 18
    ("left_mouth_corner", "Left Mouth Corner"),                       # 19
    ("right_mouth_corner", "Right Mouth Corner"),                     # 20
    ("upper_lip_left", "Upper Lip (Left)"),                           # 21
    ("upper_lip_right", "Upper Lip (Right)"),                         # 22
    ("lip_margin_left", "Lip Margin (Left)"),                         # 23
    ("lip_margin_right", "Lip Margin (Right)"),                       # 24
    ("lower_lip_left", "Lower Lip (Left)"),                           # 25
    ("lower_lip_right", "Lower Lip (Right)"),                         # 26
    ("chin_left", "Chin Boss (Left)"),                                # 27
    ("chin_right", "Chin Boss (Right)"),                              # 28
    ("chin_center", "Chin Center"),                                   # 29
]

N_ROI: int = len(ROI_ORDER)
ROI_NAMES: List[str] = [name for name, _ in ROI_ORDER]
ROI_LABELS: Dict[str, str] = {name: label for name, label in ROI_ORDER}
ROI_INDEX: Dict[str, int] = {name: idx for idx, (name, _) in enumerate(ROI_ORDER, start=1)}
INDEX_TO_ROI: Dict[int, str] = {idx: name for name, idx in ROI_INDEX.items()}

# 12 evaluated core AUs (Section V-B & Supplementary Appendix A.1 / B.3)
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

# Complete 19-AU inventory in MAUMG Table A.1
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

# Exact Primary (PRI) and Secondary (SEC) ROI indices from Supplementary Table A.1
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

# Canonical motion direction sectors Theta_a (degrees in [0, 360), 90=up, 270=down, 0=right, 180=left)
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

# Preferred phase Phi_a in {"rise", "fall"} (Appendix A.1)
AU_PREFERRED_PHASE: Dict[str, str] = {au: "rise" for au in ALL_19_AUS}

# Left/right ROI symmetry pairs (1-based ROI indices) for laterality analysis (AU12/AU14/AU6)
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

# Anatomical synergists and antagonists for prior DAG W^{(0)} and co-occurrence prior F^{pop}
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
    """Normalize arbitrary AU string/integer (e.g. 12, 'au12r', 'AU12L') to base 'AU12'."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return None
    return f"AU{int(digits)}"


def parse_laterality(raw: object) -> Tuple[Optional[str], Optional[str]]:
    """Return (base_au, laterality) where laterality is 'L', 'R', or None."""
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
    """Classify circular deviation delta_{p,r,a} at {35 deg, 70 deg} (Appendix A.2)."""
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
    """Monotone direction-fit credibility kappa^f_{p,r,a} in [0, 1] (Eq. 1 & Appendix A.2)."""
    delta = min_sector_deviation(angle_deg, au)
    if delta <= fit_deg:
        return round(1.0 - 0.25 * (delta / max(fit_deg, 1e-6)), 4)
    if delta <= partial_deg:
        span = max(partial_deg - fit_deg, 1e-6)
        return round(0.75 - 0.45 * ((delta - fit_deg) / span), 4)
    rem = max(180.0 - partial_deg, 1e-6)
    return round(max(0.0, 0.20 * (1.0 - (delta - partial_deg) / rem)), 4)


def compass_sector_label(angle_deg: float) -> str:
    """Eight 45-degree compass sectors Dir(theta) (Appendix A.2)."""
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
    """Quantize direction angle to sector index 0..7."""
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
