from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from ..config import MERRLConfig
from ..evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    compute_two_phase_flow,
    detect_68_landmarks,
)
from ..schemas import MESample, PhaseROIMotionRecord
from .paths import (
    DatasetPathError,
    format_frame_filename,
    resolve_dataset_flow_dir,
    resolve_dataset_frame_dir,
)


def extract_or_load_sample_motion(
    sample: MESample,
    cfg: MERRLConfig,
    analyzer: ExpertDescriptionAnalyzer,
    cache_computed_flow: bool = True,
) -> List[PhaseROIMotionRecord]:
    flow_dir: Optional[Path] = None
    try:
        flow_dir = resolve_dataset_flow_dir(sample.dataset, cfg.paths) / cfg.evidence.flow_estimator.lower()
        rise_file = flow_dir / sample.rise_flow_rel
        fall_file = flow_dir / sample.fall_flow_rel
    except DatasetPathError:
        flow_dir = None

    import cv2

    rel_folder = (
        str(Path(sample.keyframe_rels[0]).parent)
        if sample.keyframe_rels
        else f"{sample.subject}/{sample.clip}"
    )

    def _read_idx(idx: int) -> np.ndarray:
        frame_root = resolve_dataset_frame_dir(sample.dataset, cfg.paths)
        fname = format_frame_filename(sample.dataset, idx)
        fpath = frame_root / rel_folder / fname
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing frame image: {fpath}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if flow_dir is not None and rise_file.is_file() and fall_file.is_file():
        landmarks = (
            detect_68_landmarks(_read_idx(sample.apex), cfg.paths.dlib_predictor)
            if cfg.paths.dlib_predictor else None
        )
        return analyzer.extract_two_phase_records(
            np.load(rise_file), np.load(fall_file), landmarks_68=landmarks
        )

    onset_rgb = _read_idx(sample.onset)
    apex_rgb = _read_idx(sample.apex)
    offset_rgb = _read_idx(sample.offset)
    lm_apex = detect_68_landmarks(apex_rgb, cfg.paths.dlib_predictor)

    rise, fall = compute_two_phase_flow(
        onset_rgb=onset_rgb,
        apex_rgb=apex_rgb,
        offset_rgb=offset_rgb,
        landmarks_apex=lm_apex,
        method=cfg.evidence.flow_estimator,
        paths_cfg=cfg.paths,
    )
    if cache_computed_flow and flow_dir is not None and sample.rise_flow_rel and sample.fall_flow_rel:
        rise_file.parent.mkdir(parents=True, exist_ok=True)
        fall_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(rise_file, rise)
        np.save(fall_file, fall)

    return analyzer.extract_two_phase_records(rise, fall, landmarks_68=lm_apex)
