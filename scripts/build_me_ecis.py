"""Build the ME-ECIS (4,253-instance) Q-T-A causal instruction corpus from configured local data.

Supports loading precomputed two-phase optical-flow `.npy` tensors from `paths.flow_root`
or computing them on the fly from `onset`, `apex`, and `offset` RGB frames via vendored
`MEFlowNet` / `TV-L1` / `Farneback` with Procrustes rigid head-motion compensation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.config import MERRLConfig, load_config
from merrl.data.datasets import load_benchmark
from merrl.data.me_ecis import MEECISBuilder, save_ecis_jsonl
from merrl.data.paths import (
    DATASET_SOURCES,
    DatasetPathError,
    format_frame_filename,
    resolve_dataset_flow_dir,
    resolve_dataset_frame_dir,
    resolve_ecis_dir,
)
from merrl.evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    compute_two_phase_flow,
    detect_68_landmarks,
)
from merrl.knowledge.maumg import MAUMGGuide
from merrl.schemas import MESample, PhaseROIMotionRecord

LOGGER = logging.getLogger("build_me_ecis")


def extract_or_load_sample_motion(
    sample: MESample,
    cfg: MERRLConfig,
    analyzer: ExpertDescriptionAnalyzer,
    cache_computed_flow: bool = True,
) -> List[PhaseROIMotionRecord]:
    """Load cached two-phase flow or compute from onset/apex/offset frames on the fly."""
    flow_dir: Optional[Path] = None
    try:
        flow_dir = resolve_dataset_flow_dir(sample.dataset, cfg.paths)
        rise_file = flow_dir / sample.rise_flow_rel
        fall_file = flow_dir / sample.fall_flow_rel
        if rise_file.is_file() and fall_file.is_file():
            rise = np.load(str(rise_file))
            fall = np.load(str(fall_file))
            return analyzer.extract_two_phase_records(rise, fall)
    except DatasetPathError:
        flow_dir = None

    # Fallback: compute two-phase optical flow directly from onset/apex/offset RGB frames
    import cv2

    frame_root = resolve_dataset_frame_dir(sample.dataset, cfg.paths)
    rel_folder = (
        str(Path(sample.keyframe_rels[0]).parent)
        if sample.keyframe_rels
        else f"{sample.subject}/{sample.clip}"
    )

    def _read_idx(idx: int) -> np.ndarray:
        fname = format_frame_filename(sample.dataset, idx)
        fpath = frame_root / rel_folder / fname
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing frame image: {fpath}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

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
    if cache_computed_flow and flow_dir is not None:
        r_out = flow_dir / sample.rise_flow_rel
        f_out = flow_dir / sample.fall_flow_rel
        r_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(r_out), rise)
        np.save(str(f_out), fall)

    return analyzer.extract_two_phase_records(rise, fall, landmarks_68=lm_apex)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="", help="Path to configs/mer_rl.yaml")
    parser.add_argument(
        "--sources",
        default=",".join(DATASET_SOURCES),
        help="Comma-separated dataset sources to include",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output JSONL path (defaults to <paths.ecis_root>/me_ecis_all.jsonl)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    out_path = (
        Path(args.output)
        if args.output
        else (resolve_ecis_dir(cfg.paths) / "me_ecis_all.jsonl")
    )

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    bundles = [
        load_benchmark(src, cfg.paths, n_keyframes=cfg.evidence.n_keyframes)
        for src in sources
    ]
    train_pool = [s for b in bundles for s in b.samples if s.split == "train"]
    maumg = MAUMGGuide.fit_from_fold(
        train_pool, config=cfg.maumg, fold_name="ecis_train_pool"
    )
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, maumg)
    builder = MEECISBuilder(cfg, maumg)

    all_records = []
    for bundle in bundles:
        LOGGER.info(
            "Building ME-ECIS Q-T-A records for %s (%d samples)",
            bundle.source,
            len(bundle),
        )
        recs = builder.build_corpus(
            bundle.samples,
            motion_extractor=lambda s: extract_or_load_sample_motion(s, cfg, analyzer),
            enforce_gt_supervision=(not bundle.source.endswith(("test_a", "test_b"))),
        )
        all_records.extend(recs)

    saved = save_ecis_jsonl(all_records, out_path)
    LOGGER.info("Saved %d ME-ECIS records -> %s", len(all_records), saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
