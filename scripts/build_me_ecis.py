from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.config import load_config
from merrl.data.datasets import load_benchmark
from merrl.data.me_ecis import MEECISBuilder, fit_motion_priors, save_ecis_jsonl
from merrl.data.motion import extract_or_load_sample_motion
from merrl.data.paths import DATASET_SOURCES, resolve_ecis_dir
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer

LOGGER = logging.getLogger("build_me_ecis")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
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
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence)
    train_pool = [s for b in bundles for s in b.samples if s.split == "train"]
    motions = [extract_or_load_sample_motion(s, cfg, analyzer) for s in train_pool]
    maumg = fit_motion_priors(train_pool, motions, cfg, "ecis_train_pool")
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, maumg)
    builder = MEECISBuilder(cfg, maumg)
    training_motion = iter(motions)

    def records():
        for bundle in bundles:
            LOGGER.info("Building ME-ECIS for %s (%d samples)", bundle.source, len(bundle))
            for sample in bundle.samples:
                training = sample.split == "train"
                motion = next(training_motion) if training else extract_or_load_sample_motion(sample, cfg, analyzer)
                yield builder.build_record(sample, motion, enforce_gt_supervision=training)

    saved = save_ecis_jsonl(records(), out_path)
    LOGGER.info("Saved %d ME-ECIS records -> %s", sum(map(len, bundles)), saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
