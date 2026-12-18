from __future__ import annotations

import argparse
import json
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

STABLE_68_INDICES: Tuple[int, ...] = tuple(range(0, 17)) + (27, 28, 29, 30)

_DLIB_CACHE: Dict[str, Any] = {"detector": None, "predictors": {}}
_MEFLOWNET_CACHE: Dict[str, Any] = {}


def detect_68_landmarks(
    image_rgb: np.ndarray,
    dlib_predictor_path: str = "",
) -> Optional[np.ndarray]:
    pred_path = str(dlib_predictor_path or "").strip()
    if not pred_path:
        return None
    if not Path(pred_path).is_file():
        raise FileNotFoundError(f"Missing paths.dlib_predictor: {pred_path}")
    import cv2
    import dlib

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


def _load_flow_weights(path: Path) -> Dict[str, torch.Tensor]:
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(weights, dict):
        weights = weights.get("state_dict", weights)
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Expected a model state dictionary in {path}")
    return {k.removeprefix("module."): v for k, v in weights.items()}


def _validate_flow(flow: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    expected = (*shape, 2)
    if not isinstance(flow, np.ndarray) or flow.shape != expected or min(shape) <= 0:
        raise ValueError(f"Expected dense flow of shape {expected}, got {getattr(flow, 'shape', None)}")
    flow = flow.astype(np.float32, copy=False)
    if not np.isfinite(flow).all():
        raise ValueError("Optical flow contains nonfinite values")
    return flow


class MEFlowNetExtractor:

    def __init__(
        self,
        meflownet_ckpt: str,
        depth_anything_ckpt: str = "",
        device: Optional[str] = None,
    ) -> None:
        ckpt_file = Path(meflownet_ckpt)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"MEFlowNet requires paths.meflownet_ckpt: {ckpt_file}")
        depth_file = Path(depth_anything_ckpt) if depth_anything_ckpt else None
        if depth_file and not depth_file.is_file():
            raise FileNotFoundError(f"Missing paths.depth_anything_ckpt: {depth_file}")

        cfg_json_path = THIRD_PARTY_MELLM_DIR / "config" / "meflownet.json"
        ns = argparse.Namespace(**json.loads(cfg_json_path.read_text(encoding="utf-8")))
        paths = [str(THIRD_PARTY_MELLM_DIR)]
        if (
            depth_file and depth_file.parent.name == "depth_anything_v2"
            and depth_file.with_name("dpt.py").is_file()
        ):
            paths.append(str(depth_file.resolve().parent.parent))
        original_path = sys.path[:]
        sys.path[:0] = paths
        try:
            from model.meflownet import MEFlowNet
            self.model = MEFlowNet(ns)
        finally:
            sys.path[:] = original_path

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = _load_flow_weights(ckpt_file)
        if depth_file:
            for key, value in _load_flow_weights(depth_file).items():
                state.setdefault(f"da_feature.depth_anything.{key}", value)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def compute_expression_flow(self, src_rgb: np.ndarray, dst_rgb: np.ndarray) -> np.ndarray:
        img1 = torch.from_numpy(np.ascontiguousarray(src_rgb)).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        img2 = torch.from_numpy(np.ascontiguousarray(dst_rgb)).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        outputs = self.model(img1, img2)
        expr_flow = outputs["expression_flow"][-1][0]
        return expr_flow.permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)


def build_29_roi_boxes(
    landmarks_68: Optional[np.ndarray],
    width: int,
    height: int,
) -> Dict[int, Tuple[int, int, int, int]]:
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
            coords = np.stack([xs, ys], axis=-1)
            warped = scale * (coords @ rot.T.astype(np.float32)) + trans.astype(np.float32)
            rigid_flow = warped - coords
            return out - rigid_flow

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
    method = str(method).strip().lower().replace("-", "")
    if method not in {"meflownet", "tvl1", "farneback"}:
        raise ValueError(f"Unknown flow estimator {method!r}. Use meflownet, tvl1 or farneback.")
    shape = onset_rgb.shape
    if shape != apex_rgb.shape or shape != offset_rgb.shape or len(shape) not in (2, 3) or min(shape) < 1:
        raise ValueError("Onset, apex and offset frames must have identical nonempty dimensions")
    if len(shape) == 3 and shape[2] != 3:
        raise ValueError("Expected RGB frames with three channels")
    paths = paths_cfg or PathsConfig()
    if method == "meflownet":
        if len(shape) != 3:
            raise ValueError("MEFlowNet requires RGB input")
        ckpt = paths.meflownet_ckpt or ""
        depth = paths.depth_anything_ckpt or ""
        if not Path(ckpt).is_file():
            raise FileNotFoundError(f"MEFlowNet requires paths.meflownet_ckpt: {ckpt!r}")
        cache_key = f"{Path(ckpt).resolve()}|{Path(depth).resolve() if depth else ''}"
        if cache_key not in _MEFLOWNET_CACHE:
            _MEFLOWNET_CACHE[cache_key] = MEFlowNetExtractor(ckpt, depth)
        extractor = _MEFLOWNET_CACHE[cache_key]
        rise = extractor.compute_expression_flow(onset_rgb, apex_rgb)
        fall = extractor.compute_expression_flow(apex_rgb, offset_rgb)
        return _validate_flow(rise, shape[:2]), _validate_flow(fall, shape[:2])

    import cv2

    tvl1 = None
    if method == "tvl1":
        optflow = getattr(cv2, "optflow", None)
        factory = getattr(optflow, "DualTVL1OpticalFlow_create", None) or getattr(
            optflow, "createOptFlow_DualTVL1", None
        )
        if not callable(factory):
            raise RuntimeError("TV-L1 requires OpenCV optflow from opencv-contrib-python")
        tvl1 = factory()
        if tvl1 is None:
            raise RuntimeError("OpenCV failed to initialize TV-L1")

    dlib_ckpt = paths.dlib_predictor
    if landmarks_onset is None and dlib_ckpt:
        landmarks_onset = detect_68_landmarks(onset_rgb, dlib_ckpt)
    if landmarks_apex is None and dlib_ckpt:
        landmarks_apex = detect_68_landmarks(apex_rgb, dlib_ckpt)
    if landmarks_offset is None and dlib_ckpt:
        landmarks_offset = detect_68_landmarks(offset_rgb, dlib_ckpt)

    def _pair_flow(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY) if img_a.ndim == 3 else img_a
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY) if img_b.ndim == 3 else img_b
        if tvl1 is not None:
            flow = tvl1.calc(gray_a, gray_b, None)
        else:
            flow = cv2.calcOpticalFlowFarneback(
                gray_a, gray_b, None, pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
        return _validate_flow(flow, shape[:2])

    rise = compensate_rigid_head_flow(
        _pair_flow(onset_rgb, apex_rgb), landmarks_onset, landmarks_apex
    )
    fall = compensate_rigid_head_flow(
        _pair_flow(apex_rgb, offset_rgb), landmarks_apex, landmarks_offset
    )
    return rise, fall


class ExpertDescriptionAnalyzer:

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

            m_pr, c_pr = round(m_pr, 4), round(c_pr, 4)
            theta_pr = round(theta_pr, 2) % 360.0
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
                    direction_deg=theta_pr,
                    direction_label=compass_sector_label(theta_pr),
                    magnitude_px=m_pr,
                    magnitude_class=self.classify_magnitude(m_pr),
                    coherence=c_pr,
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
        if rise_flow.ndim != 3:
            raise ValueError("Expected dense rise flow of shape (height, width, 2)")
        h, w = rise_flow.shape[:2]
        rise_flow = _validate_flow(rise_flow, (h, w))
        fall_flow = _validate_flow(fall_flow, (h, w))
        boxes = build_29_roi_boxes(landmarks_68, w, h)
        return self.measure_phase_flow(rise_flow, "rise", boxes) + self.measure_phase_flow(
            fall_flow, "fall", boxes
        )

    def au_motion_credibilities(
        self,
        records: Sequence[PhaseROIMotionRecord],
    ) -> Tuple[Dict[str, float], Set[str]]:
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
        self.sector_head = nn.Linear(self.dyn_dim, 8)
        self.angle_head = nn.Linear(self.dyn_dim, 2)
        self.energy_head = nn.Linear(self.dyn_dim, 1)
        self.coherence_head = nn.Linear(self.dyn_dim, 1)

    def forward(self, raw_descriptors: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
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
        w_cfg = self.cfg.flow_loss_weights
        raw_descriptors = raw_descriptors.float()
        gt_mag = raw_descriptors[..., 2]
        gt_sin = raw_descriptors[..., 3]
        gt_cos = raw_descriptors[..., 4]
        gt_coh = raw_descriptors[..., 5]
        gt_km = raw_descriptors[..., 6]

        gt_angle_deg = (torch.rad2deg(torch.atan2(gt_sin, gt_cos)) + 360.0) % 360.0
        sector_idx = (((gt_angle_deg + 22.5) % 360.0) // 45.0).long().clamp(0, 7)

        sector_probs = torch.softmax(preds["sector_logits"].float(), dim=-1)
        p_correct_sector = sector_probs.gather(-1, sector_idx.unsqueeze(-1)).squeeze(-1)

        pred_sin = preds["angle_vec"][..., 0].float()
        pred_cos = preds["angle_vec"][..., 1].float()
        cos_diff = (pred_cos * gt_cos + pred_sin * gt_sin).clamp(-1.0, 1.0)

        s_trend = (
            float(w_cfg.lambda_trend_cls) * p_correct_sector
            + 0.5 * float(w_cfg.lambda_theta_cos) * (1.0 + cos_diff)
        ).clamp(min=0.0, max=1.0)

        km_pred = preds["kappa_m_pred"].float()
        prior_recall = torch.sigmoid(8.0 * (km_pred - 0.15)) * (gt_mag > self.cfg.mag_gate_px).float() + (
            (1.0 - km_pred) * (gt_mag <= self.cfg.mag_gate_px).float()
        )
        s_energy = (
            0.5 * prior_recall
            + 0.5 * torch.exp(-torch.abs(km_pred - gt_km) / max(w_cfg.temp_mag, 1e-4))
        ).clamp(min=0.0, max=1.0)

        coh_pred = preds["coherence_pred"].float()
        coh_kernel = torch.exp(-torch.abs(coh_pred - gt_coh) / 0.25)
        fit_kernel = torch.exp(-(1.0 - cos_diff) / 0.50)
        s_cons = 0.5 * (coh_kernel + fit_kernel)

        valid_mask = gt_mag > 0.02
        valid_mask = valid_mask | ~valid_mask.any(dim=-1, keepdim=True)

        log_term = (
            float(w_cfg.omega_trend) * torch.log(s_trend + eps)
            + float(w_cfg.omega_energy) * torch.log(s_energy + eps)
            + float(w_cfg.omega_cons) * torch.log(s_cons + eps)
        )
        loss = -(log_term * valid_mask).sum(dim=-1) / valid_mask.sum(dim=-1).clamp_min(1)
        return loss.mean()

    def differentiable_au_direction_fit(
        self,
        preds: Dict[str, torch.Tensor],
        au: str,
    ) -> torch.Tensor:
        rois = linked_rois_of(au, include_secondary=False)
        indices = [phase + r - 1 for phase in (0, N_ROI) for r in rois]
        vectors = preds["angle_vec"][..., indices, :].float()
        valid = vectors.abs().sum(dim=-1) > 0
        sine, cosine = vectors.unbind(dim=-1)
        angles = torch.rad2deg(torch.atan2(sine, cosine.masked_fill(~valid, 1.0)))
        reference = angles.new_tensor(AU_CANONICAL_DIRS[au])
        delta = ((angles.unsqueeze(-1) - reference + 180) % 360 - 180).abs().amin(dim=-1)
        full, partial = self.cfg.dir_fit_deg, self.cfg.dir_partial_deg
        fit = torch.where(
            delta <= full,
            1.0 - 0.25 * delta / full,
            torch.where(
                delta <= partial,
                0.75 - 0.45 * (delta - full) / (partial - full),
                0.20 * (180 - delta) / (180 - partial),
            ),
        )
        return fit.masked_fill(~valid, 0.0).amax(dim=-1).mean()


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
