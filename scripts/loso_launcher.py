from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, List, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.config import MERRLConfig, load_config
from merrl.data.datasets import (
    DatasetBundle,
    dfme_cross_domain_splits,
    load_benchmark,
    lodo_splits,
    loso_splits,
    unseen_dataset_split,
)
from merrl.data.me_ecis import MEECISBuilder, save_ecis_jsonl, save_training_split
from merrl.data.paths import BENCHMARKS
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer
from merrl.pipeline import MERRLPipeline
from merrl.knowledge.maumg import MAUMGGuide
from merrl.llm.local_models import apply_merrl_lora, load_local_backbone
from merrl.schemas import (
    MESample,
    PhaseROIMotionRecord,
    QTAResponse,
)
from merrl.training.protocols import FoldRunSummary, ProtocolRunner
from merrl.training.sft import MERRLSFTSystem, TokenMaskedSFTTrainer
from merrl.data.motion import extract_or_load_sample_motion
from scripts.rpgpo_launcher import (
    build_policy_and_reference_systems,
    run_rpgpo_and_cgpr,
)
from scripts.sft_launcher import _try_load_keyframe_au_crops, build_sft_batches

LOGGER = logging.getLogger("loso_launcher")


def _train_and_align_fold(
    fold_name: str,
    fold_dir: Path,
    train_samples: Sequence[MESample],
    train_motion: Sequence[Sequence[PhaseROIMotionRecord]],
    n_fit: int,
    fold_maumg: MAUMGGuide,
    cfg: MERRLConfig,
    weights_dir: str = "",
    quantization: str = "",
    dry_run: bool = False,
) -> tuple[MERRLSFTSystem, Any, str]:
    sft_dir = fold_dir / "sft"
    rl_dir = fold_dir / "rl_aligned"
    status_file = fold_dir / "fold_status.json"
    status = (
        json.loads(status_file.read_text(encoding="utf-8"))
        if status_file.is_file()
        else {"stage": "init"}
    )

    run_spec = {
        "fold": fold_name, "n_fit": n_fit, "dry_run": dry_run,
        "config": asdict(cfg), "weights_dir": weights_dir,
        "samples": [asdict(sample) for sample in train_samples],
    }
    signature = hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()
    if status_file.exists() and status.get("signature") != signature:
        raise ValueError(f"Checkpoint does not match the current training fold. Choose a new output directory: {fold_dir}")
    if status.get("stage") == "rl_done":
        pipeline = MERRLPipeline.from_checkpoint(rl_dir, cfg, sft_dir, weights_dir, dry_run)
        model = pipeline.trained_system
        return model, pipeline.tokenizer, str(next(model.projector.parameters()).device)

    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, fold_maumg)
    builder = MEECISBuilder(cfg, fold_maumg)
    records = [
        builder.build_record(sample, motion)
        for sample, motion in zip(train_samples, train_motion, strict=True)
    ]
    train_records, val_records = records[:n_fit], records[n_fit:]
    save_ecis_jsonl(train_records, fold_dir / "train_ecis.jsonl")
    fold_maumg.save(fold_dir / "maumg.json")

    if status.get("stage") in ("init", None):
        if dry_run:
            backbone_model = None
            tokenizer = None
            device = "cpu"
            hidden_dim = 128
        else:
            loaded = load_local_backbone(
                cfg.sft.backbone,
                paths_cfg=cfg.paths,
                explicit_weights_path=weights_dir,
                dtype=cfg.llm.dtype,
                quantization=(quantization or cfg.llm.quantization),
                device_map=cfg.llm.device_map,
            )
            backbone_model = apply_merrl_lora(
                loaded.model,
                r=cfg.sft.lora_r,
                alpha=cfg.sft.lora_alpha,
                dropout=cfg.sft.lora_dropout,
                target_modules=cfg.sft.target_modules,
                gradient_checkpointing=cfg.sft.gradient_checkpointing,
            )
            tokenizer = loaded.tokenizer
            device = loaded.device
            text_cfg = getattr(backbone_model.config, "text_config", backbone_model.config)
            hidden_dim = int(getattr(text_cfg, "hidden_size", 4096))

        sft_sys = MERRLSFTSystem(
            config=cfg,
            maumg=fold_maumg,
            backbone_model=backbone_model,
            llm_hidden_dim=hidden_dim,
        ).place_heads(device)
        train_b = build_sft_batches(train_records, tokenizer, fold_maumg, analyzer, cfg, device)
        val_b = build_sft_batches(val_records, tokenizer, fold_maumg, analyzer, cfg, device)

        sft_trainer = TokenMaskedSFTTrainer(sft_sys, cfg)
        sft_summary = sft_trainer.fit(train_b, val_batches=val_b, checkpoint_dir=sft_dir)
        fold_maumg.save(sft_dir / "maumg_fold.json")
        save_training_split(train_records, sft_dir)
        status = {"signature": signature, "stage": "sft_done", "sft_best_val_loss": sft_summary["best_val_loss"]}
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        del sft_trainer, sft_sys, backbone_model, train_b, val_b
        if not dry_run:
            del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    policy_sys, ref_sys, tokenizer, device = build_policy_and_reference_systems(
        cfg=cfg,
        maumg=fold_maumg,
        sft_checkpoint_dir=sft_dir,
        weights_dir=weights_dir,
        quantization=quantization,
        dry_run=dry_run,
    )
    rl_summary = run_rpgpo_and_cgpr(
        cfg=cfg,
        maumg=fold_maumg,
        records=train_records,
        policy_sys=policy_sys,
        ref_sys=ref_sys,
        tokenizer=tokenizer,
        device=device,
        out_dir=rl_dir,
        max_rollout_tokens=(48 if dry_run else cfg.llm.max_new_tokens),
        seed_anchor_in_dry_run=dry_run,
    )
    status["stage"] = "rl_done"
    status["rl_summary"] = rl_summary
    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")

    return policy_sys, tokenizer, device


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="Path to configs/mer_rl.yaml")
    parser.add_argument(
        "--protocol",
        default="loso",
        choices=["loso", "lodo", "unseen", "dfme"],
        help="Evaluation protocol (loso, lodo, unseen, or dfme cross-domain)",
    )
    parser.add_argument(
        "--dataset",
        default="casme3",
        choices=list(BENCHMARKS),
        help="Target benchmark for LOSO or Unseen evaluation",
    )
    parser.add_argument(
        "--lodo-datasets",
        default="casme2,samm,casme3,4dme",
        help="Comma-separated benchmarks for LODO / Unseen training pool",
    )
    parser.add_argument(
        "--task-classes",
        default=None,
        choices=["3class", "5class", "6class", "7class", "8class"],
        help="Target emotion taxonomy",
    )
    parser.add_argument("--backbone", default="", help="Override MLLM backbone key")
    parser.add_argument("--weights-dir", default="", help="Explicit local directory of backbone weights")
    parser.add_argument("--quantization", default="", choices=["", "none", "4bit"])
    parser.add_argument("--no-cgpr", action="store_true", help="Disable Stage-3 CGPR refinement")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate fold-isolated MAUMG + HIP verifier without retraining")
    parser.add_argument("--dry-run", action="store_true", help="Execute full 3-stage training loop on standalone CPU transformer")
    parser.add_argument("--max-folds", type=int, default=0, help="Optional cap on folds (0 = all)")
    parser.add_argument("--output", required=True, help="Output directory for pooled report")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.backbone:
        cfg.sft.backbone = args.backbone
        cfg.llm.backbone = args.backbone
    if args.quantization:
        cfg.llm.quantization = args.quantization
    if args.task_classes is None:
        args.task_classes = "7class" if args.protocol == "dfme" else "3class"
    if args.no_cgpr:
        cfg.cgpr.enabled = False

    runner = ProtocolRunner(cfg)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: List[tuple] = []
    bench_key = args.dataset

    if args.protocol == "loso":
        bundle = load_benchmark(
            args.dataset, cfg.paths, n_keyframes=cfg.evidence.n_keyframes
        )
        splits = loso_splits(bundle)
    elif args.protocol == "lodo":
        names = [s.strip() for s in args.lodo_datasets.split(",") if s.strip()]
        bundles: List[DatasetBundle] = [
            load_benchmark(n, cfg.paths, n_keyframes=cfg.evidence.n_keyframes)
            for n in names
        ]
        splits = lodo_splits(bundles)
    elif args.protocol == "unseen":
        names = [
            s.strip()
            for s in args.lodo_datasets.split(",")
            if s.strip() and s.strip() != args.dataset
        ]
        train_bundles = [
            load_benchmark(n, cfg.paths, n_keyframes=cfg.evidence.n_keyframes)
            for n in names
        ]
        target_bundle = load_benchmark(
            args.dataset, cfg.paths, n_keyframes=cfg.evidence.n_keyframes
        )
        splits = [unseen_dataset_split(train_bundles, target_bundle)]
    elif args.protocol == "dfme":
        bench_key = "dfme"
        b_train = load_benchmark("dfme_train", cfg.paths, seven_class_only=True, n_keyframes=cfg.evidence.n_keyframes)
        b_ta = load_benchmark("dfme_test_a", cfg.paths, seven_class_only=True, n_keyframes=cfg.evidence.n_keyframes)
        b_tb = load_benchmark("dfme_test_b", cfg.paths, seven_class_only=True, n_keyframes=cfg.evidence.n_keyframes)
        for set_name, (tr, te) in dfme_cross_domain_splits(b_train, b_ta, b_tb).items():
            splits.append((set_name, tr, te))

    if args.max_folds > 0:
        splits = splits[: args.max_folds]

    fold_summaries: List[FoldRunSummary] = []
    for fold_idx, (fold_name, train_samples, test_samples) in enumerate(splits, start=1):
        LOGGER.info(
            "[%d/%d] Fold %s: %d train / %d test samples",
            fold_idx,
            len(splits),
            fold_name,
            len(train_samples),
            len(test_samples),
        )
        runner.assert_strict_fold_isolation(train_samples, test_samples, fold_name)
        fold_dir = out_dir / "folds" / str(fold_name)
        n_fit = len(train_samples) if args.eval_only else len(train_samples) - len(train_samples) // 10
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence)
        motions = [extract_or_load_sample_motion(s, cfg, analyzer) for s in train_samples]
        fold_maumg = runner.fit_fold_maumg(train_samples[:n_fit], str(fold_name), motions[:n_fit])
        if args.eval_only:
            fold_maumg.save(fold_dir / "eval_maumg.json")
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence, fold_maumg)

        aligned_sys: Optional[MERRLSFTSystem] = None
        aligned_tok: Any = None
        aligned_dev: str = "cpu"
        if not args.eval_only:
            aligned_sys, aligned_tok, aligned_dev = _train_and_align_fold(
                fold_name=str(fold_name),
                fold_dir=fold_dir,
                train_samples=train_samples,
                train_motion=motions,
                n_fit=n_fit,
                fold_maumg=fold_maumg,
                cfg=cfg,
                weights_dir=args.weights_dir,
                quantization=args.quantization,
                dry_run=args.dry_run,
            )

        pipeline = MERRLPipeline(cfg, fold_maumg, trained_system=aligned_sys, tokenizer=aligned_tok)
        del motions

        def _predict(sample: MESample, guide: MAUMGGuide) -> QTAResponse:
            recs = extract_or_load_sample_motion(sample, cfg, analyzer)
            crops = None
            if aligned_sys is not None:
                rec = MEECISBuilder(cfg, guide).build_record(sample, recs, enforce_gt_supervision=False)
                crops = _try_load_keyframe_au_crops(rec, cfg, cfg.evidence.n_keyframes, aligned_dev)
            return pipeline.infer_from_records(recs, dataset=sample.dataset, au_crops=crops).qta

        summary = runner.evaluate_fold_predictions(
            fold_name=str(fold_name),
            train_samples=train_samples,
            test_samples=test_samples,
            maumg=fold_maumg,
            predict_fn=_predict,
            reference_motion_fn=lambda s: extract_or_load_sample_motion(s, cfg, analyzer),
            benchmark=str(fold_name) if args.protocol == "lodo" else bench_key,
            task_classes=args.task_classes,
        )
        fold_summaries.append(summary)
        del pipeline, aligned_sys, aligned_tok

    pooled = runner.pool_fold_summaries(
        fold_summaries, output_path=out_dir / "pooled_metrics.json"
    )
    print(json.dumps(pooled, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
