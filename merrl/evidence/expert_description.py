"""Expert-Description: Two-phase 29-ROI optical-flow records, motion credibility, and L_flow.

Implements Section III-B (Eq. 1) and Supplementary Appendix A.2 (Eqs. A.5-A.6):
  1. Two-phase optical flow v_p(x), p in {"rise", "fall"} (onset->apex and apex->offset)
     with SVD rigid head-motion compensation over stable landmarks.
  2. Partition over N_ROI = 29 FACS ROIs:
       m_{p,r} = (1 / |ROI_r|) sum ||v_p(x)||_2,
       c_{p,r} = ||v_bar_{p,r}||_2 / (|ROI_r| m_{p,r} + eps),
       theta_{p,r} = atan2(-v_bar^y_{p,r}, v_bar^x_{p,r}) mod 360 deg  (Eq. A.5)
  3. Compass quantizer Dir(theta) (8 x 45 deg sectors), magnitude tiers at {0.15, 0.30, 0.80} px,
     coherence tiers at {0.35, 0.65}, and direction-fit deviation at {35 deg, 70 deg}.
  4. Monotone credibilities kappa^m_{p,r}, kappa^c_{p,r}, kappa^f_{p,r,a} -> AU motion
     credibility kappa_a and motion-supported set A_m = {a : kappa_a > tau_obs} (Eq. 1).
  5. Dynamic token encoder Y^{dynamic} in R^{58 x F_d} and optical-flow description loss L_flow (Eq. A.6).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import THIRD_PARTY_MELLM_DIR, EvidenceConfig, PathsConfig
from ..knowledge.au_anatomy import (
    ALL_19_AUS,
    AU_CANONICAL_DIRS,
    INDEX_TO_ROI,
    N_ROI,
    ROI_LABELS,
    candidate_aus_for_roi,
    compass_sector_label,
    direction_fit,
    direction_fit_credibility,
    linked_rois_of,
)
from ..knowledge.maumg import MAUMGGuide
from ..schemas import PhaseROIMotionRecord

LOGGER = logging.getLogger(__name__)

STABLE_68_INDICES: Tuple[int, ...] = tuple(range(0, 17)) + (27, 28, 29, 30)

_DLIB_CACHE: Dict[str, Any] = {"detector": None, "predictors": {}}
_MEFLOWNET_CACHE: Dict[str, Any] = {}


def detect_68_landmarks(
    image_rgb: np.ndarray,
    dlib_predictor_path: str = "",
) -> Optional[np.ndarray]:
    """Detect 68 facial landmarks using dlib when `dlib_predictor_path` is configured."""
    pred_path = (dlib_predictor_path or "").strip()
    if not pred_path or not Path(pred_path).is_file():
        return None
    try:
        import cv2
        import dlib
    except ImportError:
        return None

    if _DLIB_CACHE["detector"] is None:
        _DLIB_CACHE["detector"] = dlib.get_frontal_face_detector()
    if pred_path not in _DLIB_CACHE["predictors"]:
        _DLIB_CACHE["predictors"][pred_path] = dlib.shape_predictor(pred_path)

    detector = _DLIB_CACHE["detector"]
    predictor = _DLIB_CACHE["predictors"][pred_path]

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    faces = detector(gray, 1)
    if not faces:
        h, w = gray.shape[:2]
        faces = [dlib.rectangle(0, 0, w - 1, h - 1)]
    face = max(faces, key=lambda r: (r.right() - r.left()) * (r.bottom() - r.top()))
    shape = predictor(gray, face)
    return np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float64)


class MEFlowNetExtractor:
    """Wrapper around vendored `third_party/MELLM-main/MELLM_pipeline` MEFlowNet."""

    def __init__(
        self,
        meflownet_ckpt: str,
        depth_anything_ckpt: str = "",
        device: Optional[str] = None,
    ) -> None:
        ckpt_file = Path(meflownet_ckpt)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"MEFlowNet checkpoint not found: {ckpt_file}")

        tp_dir = str(THIRD_PARTY_MELLM_DIR)
        if tp_dir not in sys.path:
            sys.path.insert(0, tp_dir)

        cfg_json_path = THIRD_PARTY_MELLM_DIR / "config" / "meflownet.json"
        cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8"))
        ns = argparse.Namespace(**cfg_dict)

        from model.meflownet import MEFlowNet

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MEFlowNet(ns)

        if depth_anything_ckpt and Path(depth_anything_ckpt).is_file():
            da_state = torch.load(depth_anything_ckpt, map_location="cpu")
            target_da = getattr(self.model.da_feature, "depth_anything", self.model.da_feature)
            target_da.load_state_dict(da_state, strict=False)

        raw_state = torch.load(str(ckpt_file), map_location="cpu")
        if isinstance(raw_state, dict) and "state_dict" in raw_state:
            raw_state = raw_state["state_dict"]
        cleaned_state = {
            (k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()
        }
        self.model.load_state_dict(cleaned_state, strict=False)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def compute_expression_flow(self, src_rgb: np.ndarray, dst_rgb: np.ndarray) -> np.ndarray:
        """Return head-motion-compensated expression optical flow [H, W, 2] from MEFlowNet."""
        img1 = torch.from_numpy(src_rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        img2 = torch.from_numpy(dst_rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        outputs = self.model(img1, img2)
        expr_flow = outputs["expression_flow"][-1][0]  # [2, H, W]
        return expr_flow.permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)


def build_29_roi_boxes(
    landmarks_68: Optional[np.ndarray],
    width: int,
    height: int,
) -> Dict[int, Tuple[int, int, int, int]]:
    """Build 1-based bounding boxes for the 29 FACS ROIs from 68-point facial landmarks.

    Falls back to a normalized anatomical facial grid when landmarks are unavailable.
    """
    pts: Optional[np.ndarray] = None
    if landmarks_68 is not None:
        arr = np.asarray(landmarks_68, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 68:
            pts = arr

    if pts is not None:
        left_eye = pts[36:42].mean(axis=0)
        right_eye = pts[42:48].mean(axis=0)
        iod = max(12.0, float(np.linalg.norm(right_eye - left_eye)))
        half = max(4, int(round(iod * 0.11)))

        centres: Dict[int, np.ndarray] = {
            1: pts[41],
            2: pts[40],
            3: 0.5 * (pts[40] + pts[39]),
            4: 0.5 * (pts[42] + pts[47]),
            5: pts[47],
            6: pts[46],
            7: pts[37],
            8: pts[38],
            9: pts[36:42].mean(axis=0),
            10: pts[42:48].mean(axis=0),
            11: pts[43],
            12: pts[44],
            13: pts[18],
            14: pts[21],
            15: pts[25],
            16: pts[22],
            17: 0.5 * (pts[31] + pts[2]),
            18: 0.5 * (pts[35] + pts[14]),
            19: pts[48],
            20: pts[54],
            21: pts[50],
            22: pts[52],
            23: 0.5 * (pts[48] + pts[51]),
            24: 0.5 * (pts[54] + pts[51]),
            25: pts[59],
            26: pts[55],
            27: 0.5 * (pts[7] + pts[58]),
            28: 0.5 * (pts[9] + pts[56]),
            29: pts[8],
        }
        boxes: Dict[int, Tuple[int, int, int, int]] = {}
        for r_idx in range(1, N_ROI + 1):
            cx, cy = float(centres[r_idx][0]), float(centres[r_idx][1])
            x1 = int(max(0, min(width - 1, round(cx - half))))
            y1 = int(max(0, min(height - 1, round(cy - half))))
            x2 = int(max(x1 + 1, min(width, round(cx + half))))
            y2 = int(max(y1 + 1, min(height, round(cy + half))))
            boxes[r_idx] = (x1, y1, x2, y2)
        return boxes

    # Nominal proportional grid fallback when dlib landmarks are absent
    nominal_uv: Dict[int, Tuple[float, float]] = {
        1: (0.30, 0.40), 2: (0.35, 0.41), 3: (0.40, 0.40),
        4: (0.60, 0.40), 5: (0.65, 0.41), 6: (0.70, 0.40),
        7: (0.32, 0.36), 8: (0.38, 0.36), 9: (0.35, 0.38),
        10: (0.65, 0.38), 11: (0.62, 0.36), 12: (0.68, 0.36),
        13: (0.28, 0.30), 14: (0.41, 0.31), 15: (0.72, 0.30), 16: (0.59, 0.31),
        17: (0.38, 0.53), 18: (0.62, 0.53),
        19: (0.37, 0.71), 20: (0.63, 0.71),
        21: (0.45, 0.68), 22: (0.55, 0.68),
        23: (0.43, 0.72), 24: (0.57, 0.72),
        25: (0.45, 0.76), 26: (0.55, 0.76),
        27: (0.45, 0.86), 28: (0.55, 0.86), 29: (0.50, 0.89),
    }
    rx = max(3, int(round(width * 0.05)))
    ry = max(3, int(round(height * 0.05)))
    boxes = {}
    for r_idx, (u, v) in nominal_uv.items():
        cx, cy = int(round(u * width)), int(round(v * height))
        x1, y1 = max(0, cx - rx), max(0, cy - ry)
        x2, y2 = min(width, max(x1 + 1, cx + rx)), min(height, max(y1 + 1, cy + ry))
        boxes[r_idx] = (x1, y1, x2, y2)
    return boxes


def compensate_rigid_head_flow(
    flow: np.ndarray,
    landmarks_src: Optional[np.ndarray] = None,
    landmarks_dst: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Subtract pixel-wise Procrustes similarity rigid head motion (scale, rotation, translation)."""
    out = np.array(flow, dtype=np.float32, copy=True)
    h, w = out.shape[:2]
    if (
        landmarks_src is not None
        and landmarks_dst is not None
        and len(landmarks_src) >= 31
        and len(landmarks_dst) >= 31
    ):
        src = np.asarray(landmarks_src, dtype=np.float64)[list(STABLE_68_INDICES)]
        dst = np.asarray(landmarks_dst, dtype=np.float64)[list(STABLE_68_INDICES)]
        src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
        src_c, dst_c = src - src_mean, dst - dst_mean
        src_var = float((src_c ** 2).sum() / len(src))
        if src_var > 1e-8:
            cov = (dst_c.T @ src_c) / len(src)
            u_mat, singular, vt_mat = np.linalg.svd(cov)
            corr = np.eye(2)
            if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
                corr[1, 1] = -1.0
            rot = u_mat @ corr @ vt_mat
            scale = float((singular * np.diag(corr)).sum() / src_var)
            trans = dst_mean - scale * (rot @ src_mean)

            xs, ys = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
            coords = np.stack([xs, ys], axis=-1)  # [H, W, 2]
            warped = scale * (coords @ rot.T.astype(np.float32)) + trans.astype(np.float32)
            rigid_flow = warped - coords
            return out - rigid_flow

    # Median nose-bridge global translation fallback when landmarks are unavailable
    bridge = out[int(0.35 * h) : int(0.50 * h), int(0.46 * w) : int(0.54 * w)]
    if bridge.size >= 8:
        out[..., 0] -= float(np.median(bridge[..., 0]))
        out[..., 1] -= float(np.median(bridge[..., 1]))
    return out


def compute_two_phase_flow(
    onset_rgb: np.ndarray,
    apex_rgb: np.ndarray,
    offset_rgb: np.ndarray,
    landmarks_onset: Optional[np.ndarray] = None,
    landmarks_apex: Optional[np.ndarray] = None,
    landmarks_offset: Optional[np.ndarray] = None,
    method: str = "meflownet",
    paths_cfg: Optional[PathsConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute onset-to-apex (rise) and apex-to-offset (fall) dense optical flow.

    Uses vendored MEFlowNet when `method == 'meflownet'` and `paths_cfg.meflownet_ckpt`
    is configured locally; otherwise falls back cleanly to TV-L1 or Farneback + Procrustes
    rigid head-motion subtraction.
    """
    import cv2

    meflow_ckpt = (paths_cfg.meflownet_ckpt if paths_cfg else "") or ""
    depth_ckpt = (paths_cfg.depth_anything_ckpt if paths_cfg else "") or ""
    dlib_ckpt = (paths_cfg.dlib_predictor if paths_cfg else "") or ""

    if landmarks_onset is None and dlib_ckpt:
        landmarks_onset = detect_68_landmarks(onset_rgb, dlib_ckpt)
    if landmarks_apex is None and dlib_ckpt:
        landmarks_apex = detect_68_landmarks(apex_rgb, dlib_ckpt)
    if landmarks_offset is None and dlib_ckpt:
        landmarks_offset = detect_68_landmarks(offset_rgb, dlib_ckpt)

    if method == "meflownet" and meflow_ckpt.strip() and Path(meflow_ckpt).is_file():
        cache_key = f"{meflow_ckpt}|{depth_ckpt}"
        if cache_key not in _MEFLOWNET_CACHE:
            _MEFLOWNET_CACHE[cache_key] = MEFlowNetExtractor(meflow_ckpt, depth_ckpt)
        extractor: MEFlowNetExtractor = _MEFLOWNET_CACHE[cache_key]
        rise = extractor.compute_expression_flow(onset_rgb, apex_rgb)
        fall = extractor.compute_expression_flow(apex_rgb, offset_rgb)
        return rise, fall

    def _pair_flow(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY) if img_a.ndim == 3 else img_a
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY) if img_b.ndim == 3 else img_b
        if method == "tvl1" and hasattr(cv2, "optflow"):
            tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
            return tvl1.calc(gray_a, gray_b, None).astype(np.float32)
        return cv2.calcOpticalFlowFarneback(
            gray_a,
            gray_b,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        ).astype(np.float32)

    rise = compensate_rigid_head_flow(
        _pair_flow(onset_rgb, apex_rgb), landmarks_onset, landmarks_apex
    )
    fall = compensate_rigid_head_flow(
        _pair_flow(apex_rgb, offset_rgb), landmarks_apex, landmarks_offset
    )
    return rise, fall


class ExpertDescriptionAnalyzer:
    """Computes ROI motion records o_{p,r}, monotone credibilities, and A_m (Eq. 1 & Eq. A.5)."""

    def __init__(self, config: Optional[EvidenceConfig] = None, maumg: Optional[MAUMGGuide] = None) -> None:
        self.cfg = config or EvidenceConfig()
        self.maumg = maumg or MAUMGGuide()

    def classify_magnitude(self, mag_px: float) -> str:
        if mag_px < self.cfg.mag_micro_px:
            return "Micro"
        if mag_px <= self.cfg.mag_macro_px:
            return "Moderate"
        return "Macro"

    def classify_coherence(self, coh: float) -> str:
        if coh < self.cfg.coh_low:
            return "Low"
        if coh < self.cfg.coh_high:
            return "Medium"
        return "High"

    def magnitude_credibility(self, mag_px: float) -> float:
        """Monotone magnitude credibility kappa^m_{p,r} in [0, 1] thresholded at {0.15, 0.30, 0.80} px."""
        if mag_px <= 0.02:
            return 0.0
        if mag_px <= self.cfg.mag_gate_px:
            return round(0.15 * (mag_px / max(self.cfg.mag_gate_px, 1e-6)), 4)
        if mag_px <= self.cfg.mag_micro_px:
            frac = (mag_px - self.cfg.mag_gate_px) / max(
                self.cfg.mag_micro_px - self.cfg.mag_gate_px, 1e-6
            )
            return round(0.15 + 0.35 * frac, 4)
        if mag_px <= self.cfg.mag_macro_px:
            frac = (mag_px - self.cfg.mag_micro_px) / max(
                self.cfg.mag_macro_px - self.cfg.mag_micro_px, 1e-6
            )
            return round(0.50 + 0.40 * frac, 4)
        return round(min(1.0, 0.90 + 0.10 * min(1.0, (mag_px - self.cfg.mag_macro_px) / 0.40)), 4)

    def coherence_credibility(self, coh: float) -> float:
        """Monotone coherence credibility kappa^c_{p,r} in [0, 1] thresholded at {0.35, 0.65}."""
        coh = float(np.clip(coh, 0.0, 1.0))
        if coh < self.cfg.coh_low:
            return round(0.25 * (coh / max(self.cfg.coh_low, 1e-6)), 4)
        if coh < self.cfg.coh_high:
            frac = (coh - self.cfg.coh_low) / max(self.cfg.coh_high - self.cfg.coh_low, 1e-6)
            return round(0.25 + 0.45 * frac, 4)
        frac = (coh - self.cfg.coh_high) / max(1.0 - self.cfg.coh_high, 1e-6)
        return round(0.70 + 0.30 * frac, 4)

    def measure_phase_flow(
        self,
        flow: np.ndarray,
        phase: str,
        roi_boxes: Dict[int, Tuple[int, int, int, int]],
        eps: float = 1e-8,
    ) -> List[PhaseROIMotionRecord]:
        """Compute 29-ROI records o_{p,r} for one optical-flow phase via Eq. (A.5)."""
        records: List[PhaseROIMotionRecord] = []
        for r_idx in range(1, N_ROI + 1):
            roi_key = INDEX_TO_ROI[r_idx]
            region_name = ROI_LABELS[roi_key]
            x1, y1, x2, y2 = roi_boxes.get(r_idx, (0, 0, 0, 0))
            patch = flow[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
            if patch.size == 0:
                m_pr, c_pr, theta_pr = 0.0, 0.0, 0.0
            else:
                vecs = patch.reshape(-1, 2).astype(np.float64)
                n_pix = max(1, vecs.shape[0])
                norms = np.linalg.norm(vecs, axis=1)
                m_pr = float(norms.sum() / n_pix)
                v_bar = vecs.sum(axis=0)
                c_pr = float(np.linalg.norm(v_bar) / (n_pix * m_pr + eps)) if m_pr > eps else 0.0
                c_pr = float(np.clip(c_pr, 0.0, 1.0))
                theta_pr = (
                    float(np.degrees(np.arctan2(-v_bar[1], v_bar[0])) % 360.0)
                    if m_pr > eps
                    else 0.0
                )

            below_gate = bool(m_pr <= self.cfg.mag_gate_px)
            km = self.magnitude_credibility(m_pr)
            kc = self.coherence_credibility(c_pr)

            cand_aus = candidate_aus_for_roi(r_idx)
            kf_map: Dict[str, float] = {}
            au_cand_list: List[Dict[str, object]] = []
            for au in cand_aus:
                fit_str = direction_fit(
                    theta_pr, au, self.cfg.dir_fit_deg, self.cfg.dir_partial_deg
                )
                kf = direction_fit_credibility(
                    theta_pr, au, self.cfg.dir_fit_deg, self.cfg.dir_partial_deg
                )
                kf_map[au] = kf
                au_cand_list.append(
                    {
                        "au": int(au[2:]),
                        "significance": self.maumg.max_salience_class(au),
                        "direction_fit": fit_str,
                    }
                )

            records.append(
                PhaseROIMotionRecord(
                    phase=phase,
                    roi=r_idx,
                    region_name=region_name,
                    direction_deg=round(theta_pr, 2),
                    direction_label=compass_sector_label(theta_pr),
                    magnitude_px=round(m_pr, 4),
                    magnitude_class=self.classify_magnitude(m_pr),
                    coherence=round(c_pr, 4),
                    coherence_label=self.classify_coherence(c_pr),
                    below_gate=below_gate,
                    kappa_m=km,
                    kappa_c=kc,
                    kappa_f=kf_map,
                    au_candidates=au_cand_list,
                )
            )
        return records

    def extract_two_phase_records(
        self,
        rise_flow: np.ndarray,
        fall_flow: np.ndarray,
        landmarks_68: Optional[np.ndarray] = None,
    ) -> List[PhaseROIMotionRecord]:
        h, w = rise_flow.shape[:2]
        boxes = build_29_roi_boxes(landmarks_68, w, h)
        return self.measure_phase_flow(rise_flow, "rise", boxes) + self.measure_phase_flow(
            fall_flow, "fall", boxes
        )

    def au_motion_credibilities(
        self,
        records: Sequence[PhaseROIMotionRecord],
    ) -> Tuple[Dict[str, float], Set[str]]:
        """Compute kappa_a and motion-supported AU set A_m = {a : kappa_a > tau_obs} (Eq. 1)."""
        lookup: Dict[Tuple[str, int], PhaseROIMotionRecord] = {
            (rec.phase, rec.roi): rec for rec in records
        }
        credibilities: Dict[str, float] = {}
        supported: Set[str] = set()
        for au in ALL_19_AUS:
            omega_a = self.maumg.phase_roi_links(au)
            best = 0.0
            for pair in omega_a:
                rec = lookup.get(pair)
                if rec is None:
                    continue
                kf = rec.kappa_f.get(
                    au,
                    direction_fit_credibility(
                        rec.direction_deg,
                        au,
                        self.cfg.dir_fit_deg,
                        self.cfg.dir_partial_deg,
                    ),
                )
                triple_min = min(float(rec.kappa_m), float(rec.kappa_c), float(kf))
                if triple_min > best:
                    best = triple_min
            credibilities[au] = round(best, 4)
            if best > self.cfg.tau_obs:
                supported.add(au)
        return credibilities, supported

    def records_to_feature_tensor(self, records: Sequence[PhaseROIMotionRecord]) -> torch.Tensor:
        """Pack 2 x 29 = 58 phase-ROI records into [58, 8] numerical descriptors."""
        lookup = {(r.phase, r.roi): r for r in records}
        rows = np.zeros((2 * N_ROI, 8), dtype=np.float32)
        idx = 0
        for phase_idx, phase in enumerate(("rise", "fall")):
            for r_idx in range(1, N_ROI + 1):
                rec = lookup.get((phase, r_idx))
                if rec is not None:
                    rad = math.radians(rec.direction_deg)
                    rows[idx] = (
                        float(phase_idx),
                        float(r_idx) / N_ROI,
                        float(rec.magnitude_px),
                        math.sin(rad),
                        math.cos(rad),
                        float(rec.coherence),
                        float(rec.kappa_m),
                        float(rec.kappa_c),
                    )
                idx += 1
        return torch.from_numpy(rows)


class ExpertDescriptionModule(nn.Module):
    """Neural dynamic token encoder producing Y^{dynamic} in R^{58 x F_d} and L_flow (Eq. A.6)."""

    def __init__(self, config: Optional[EvidenceConfig] = None) -> None:
        super().__init__()
        self.cfg = config or EvidenceConfig()
        self.n_dynamic = 2 * int(self.cfg.n_roi)
        self.dyn_dim = int(self.cfg.dynamic_feature_dim)

        self.encoder = nn.Sequential(
            nn.Linear(8, self.dyn_dim),
            nn.LayerNorm(self.dyn_dim),
            nn.GELU(),
            nn.Linear(self.dyn_dim, self.dyn_dim),
            nn.LayerNorm(self.dyn_dim),
        )
        # Attribute heads for optical-flow description supervision L_flow (Eq. A.6)
        self.sector_head = nn.Linear(self.dyn_dim, 8)     # 8 compass trend sectors
        self.angle_head = nn.Linear(self.dyn_dim, 2)      # (sin theta, cos theta)
        self.energy_head = nn.Linear(self.dyn_dim, 1)     # predicted kappa^m in [0, 1]
        self.coherence_head = nn.Linear(self.dyn_dim, 1)  # predicted c_{p,r} in [0, 1]

    def forward(self, raw_descriptors: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode [B, 58, 8] phase-ROI motion tensors into Y^{dynamic} [B, 58, F_d]."""
        y_dyn = self.encoder(raw_descriptors)
        preds = {
            "sector_logits": self.sector_head(y_dyn),
            "angle_vec": F.normalize(self.angle_head(y_dyn), dim=-1, eps=1e-6),
            "kappa_m_pred": torch.sigmoid(self.energy_head(y_dyn)).squeeze(-1),
            "coherence_pred": torch.sigmoid(self.coherence_head(y_dyn)).squeeze(-1),
        }
        return y_dyn, preds

    def compute_flow_loss(
        self,
        preds: Dict[str, torch.Tensor],
        raw_descriptors: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Compute L_flow = -(1/|Omega|) sum log(S_trend^{w_T} S_energy^{w_E} S_cons^{w_C} + eps) (Eq. A.6)."""
        w_cfg = self.cfg.flow_loss_weights
        # Extract ground-truth attributes from raw_descriptors [B, 58, 8]
        gt_mag = raw_descriptors[..., 2]
        gt_sin = raw_descriptors[..., 3]
        gt_cos = raw_descriptors[..., 4]
        gt_coh = raw_descriptors[..., 5]
        gt_km = raw_descriptors[..., 6]

        gt_angle_deg = (torch.rad2deg(torch.atan2(gt_sin, gt_cos)) + 360.0) % 360.0
        # 8-sector target index
        sector_idx = (((gt_angle_deg + 22.5) % 360.0) // 45.0).long().clamp(0, 7)

        sector_probs = torch.softmax(preds["sector_logits"].float(), dim=-1)
        p_correct_sector = sector_probs.gather(-1, sector_idx.unsqueeze(-1)).squeeze(-1)

        pred_sin = preds["angle_vec"][..., 0].float()
        pred_cos = preds["angle_vec"][..., 1].float()
        cos_diff = (pred_cos * gt_cos + pred_sin * gt_sin).clamp(-1.0, 1.0)

        s_trend = (
            float(w_cfg.lambda_trend_cls) * p_correct_sector
            + 0.5 * float(w_cfg.lambda_theta_cos) * (1.0 + cos_diff)
        ).clamp(min=eps, max=1.0)

        km_pred = preds["kappa_m_pred"].float()
        prior_recall = torch.sigmoid(8.0 * (km_pred - 0.15)) * (gt_mag > self.cfg.mag_gate_px).float() + (
            (1.0 - km_pred) * (gt_mag <= self.cfg.mag_gate_px).float()
        )
        s_energy = (
            0.5 * prior_recall.clamp(min=eps, max=1.0)
            + 0.5 * torch.exp(-torch.abs(km_pred - gt_km) / max(w_cfg.temp_mag, 1e-4))
        ).clamp(min=eps, max=1.0)

        coh_pred = preds["coherence_pred"].float()
        coh_kernel = torch.exp(-torch.abs(coh_pred - gt_coh) / 0.25)
        fit_kernel = torch.exp(-(1.0 - cos_diff) / 0.50)
        s_cons = (0.5 * (coh_kernel + fit_kernel)).clamp(min=eps, max=1.0)

        # Weighted log-product over valid phase-ROI pairs Omega (or all 58 when none exceed gate)
        valid_mask = (gt_mag > 0.02).float()
        if float(valid_mask.sum().item()) < 1.0:
            valid_mask = torch.ones_like(gt_mag)

        log_term = (
            float(w_cfg.omega_trend) * torch.log(s_trend + eps)
            + float(w_cfg.omega_energy) * torch.log(s_energy + eps)
            + float(w_cfg.omega_cons) * torch.log(s_cons + eps)
        )
        loss = -(log_term * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
        return loss

    def differentiable_au_direction_fit(
        self,
        preds: Dict[str, torch.Tensor],
        au: str,
    ) -> torch.Tensor:
        """Compute smooth direction-fit kappa^f_hat in (0, 1] for AU `au` from predicted angle_vec.

        Used by Algorithm 1 Phase 2 (`S_auth` smooth in W and kappa^f) so `L_causal`
        propagates gradients into ExpertDescriptionModule as well as U_Q, U_K, and projectors.
        """
        rois = linked_rois_of(au, include_secondary=False) or linked_rois_of(au, True)
        sectors = AU_CANONICAL_DIRS.get(au, (90.0,))
        angle_vec = preds["angle_vec"][0]  # [58, 2] -> (sin, cos)
        roi_indices = [r - 1 for r in rois] + [N_ROI + (r - 1) for r in rois]
        pred_vecs = angle_vec[roi_indices]  # [M, 2]

        best_sims: List[torch.Tensor] = []
        for ref_deg in sectors:
            rad = math.radians(float(ref_deg))
            ref_v = torch.tensor(
                [math.sin(rad), math.cos(rad)],
                device=angle_vec.device,
                dtype=angle_vec.dtype,
            )
            cos_sim = (pred_vecs * ref_v).sum(dim=-1)  # [-1, 1]
            best_sims.append(0.5 * (1.0 + cos_sim))
        stacked = torch.stack(best_sims, dim=0).amax(dim=0)  # [M]
        return stacked.mean().clamp(0.05, 1.0)


__all__ = [
    "STABLE_68_INDICES",
    "detect_68_landmarks",
    "MEFlowNetExtractor",
    "build_29_roi_boxes",
    "compensate_rigid_head_flow",
    "compute_two_phase_flow",
    "ExpertDescriptionAnalyzer",
    "ExpertDescriptionModule",
]
