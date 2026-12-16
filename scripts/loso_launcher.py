"""End-to-End Fold-Isolated Benchmark Sweep Launcher (LOSO / LODO / Unseen / DFME).

Orchestrates strict fold-isolated training and evaluation across the five public ME
benchmarks (CASME II, SAMM, CAS(ME)^3, DFME-Test-A/B, and 4DME):
  1. Strict fold isolation assertion & fold-estimated MAUMG priors (Table A.1 / Section B.3)
  2. Fold-isolated ME-ECIS Q-T-A causal instruction construction
  3. Stage-1 Token-Masked SFT (10 epochs, rank-64 LoRA + Dual-Channel Evidence Engine)
  4. Stage-2 RPGPO (600 steps, G=4, 3-phase cosine schedule, rank-16 LoRA)
  5. Stage-3 CGPR (400 steps on cross-group verified-rejected pairs)
  6. Held-out fold inference under token-level causal masking + pooled MEGC metrics,
     with per-fold checkpoint resumption (`fold_status.json`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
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
from merrl.data.me_ecis import MEECISBuilder, save_ecis_jsonl
from merrl.data.paths import BENCHMARKS
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer
from merrl.hip.layers import HIPReasoner
from merrl.hip.templates import build_qta_system_prompt, build_qta_user_prompt
from merrl.knowledge.maumg import MAUMGGuide
from merrl.llm.local_models import apply_merrl_lora, load_local_backbone
from merrl.schemas import (
    MESample,
    PhaseROIMotionRecord,
    QTAResponse,
    parse_qta_response,
    verify_qta_format,
)
from merrl.training.protocols import FoldRunSummary, ProtocolRunner
from merrl.training.sft import MERRLSFTSystem, TokenMaskedSFTTrainer
from scripts.build_me_ecis import extract_or_load_sample_motion
from scripts.rpgpo_launcher import (
    build_policy_and_reference_systems,
    build_rl_prompt_sample,
    run_rpgpo_and_cgpr,
)
from scripts.sft_launcher import _record_to_sft_batch

LOGGER = logging.getLogger("loso_launcher")


def _train_and_align_fold(
    fold_name: str,
    fold_dir: Path,
    train_samples: Sequence[MESample],
    fold_maumg: MAUMGGuide,
    cfg: MERRLConfig,
    weights_dir: str = "",
    quantization: str = "",
    dry_run: bool = False,
) -> tuple[MERRLSFTSystem, Any, str]:
    """Run Stage-1 SFT -> Stage-2 RPGPO -> Stage-3 CGPR for a single isolated fold."""
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, fold_maumg)
    builder = MEECISBuilder(cfg, fold_maumg)
    train_records = builder.build_corpus(
        train_samples,
        motion_extractor=lambda s: extract_or_load_sample_motion(s, cfg, analyzer),
        enforce_gt_supervision=True,
    )
    save_ecis_jsonl(train_records, fold_dir / "train_ecis.jsonl")

    sft_dir = fold_dir / "sft"
    rl_dir = fold_dir / "rl_aligned"
    status_file = fold_dir / "fold_status.json"
    status = (
        json.loads(status_file.read_text(encoding="utf-8"))
        if status_file.is_file()
        else {"stage": "init"}
    )

    # ---------------- Stage 1: Token-Masked SFT ----------------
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
        ).to(device)
        batches = [
            _record_to_sft_batch(
                rec=r,
                tokenizer=tokenizer,
                maumg=fold_maumg,
                analyzer=analyzer,
                n_keyframes=cfg.evidence.n_keyframes,
                feat_dim=cfg.evidence.feature_dim,
                max_seq_len=cfg.sft.max_seq_length,
                device=device,
                cfg=cfg,
            )
            for r in train_records
        ]
        n_val = max(1, len(batches) // 10) if len(batches) >= 10 else 0
        train_b = batches[:-n_val] if n_val > 0 else batches
        val_b = batches[-n_val:] if n_val > 0 else batches

        sft_trainer = TokenMaskedSFTTrainer(sft_sys, cfg)
        sft_summary = sft_trainer.fit(train_b, val_batches=val_b, checkpoint_dir=sft_dir)
        fold_maumg.save(sft_dir / "maumg_fold.json")
        status = {"stage": "sft_done", "sft_best_val_loss": sft_summary["best_val_loss"]}
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        del sft_sys
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- Stage 2 & 3: RPGPO + CGPR ----------------
    policy_sys, ref_sys, tokenizer, device = build_policy_and_reference_systems(
        cfg=cfg,
        maumg=fold_maumg,
        sft_checkpoint_dir=sft_dir,
        weights_dir=weights_dir,
        quantization=quantization,
        dry_run=dry_run,
    )
    if status.get("stage") != "rl_done":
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
    parser = argparse.ArgumentParser(description=__doc__)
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
        default="3class",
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
        b_train = load_benchmark("dfme_train", cfg.paths, seven_class_only=True)
        b_ta = load_benchmark("dfme_test_a", cfg.paths, seven_class_only=True)
        b_tb = load_benchmark("dfme_test_b", cfg.paths, seven_class_only=True)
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
        fold_maumg = runner.fit_fold_maumg(train_samples, fold_name=str(fold_name))
        fold_maumg.save(fold_dir / "maumg.json")
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence, fold_maumg)

        aligned_sys: Optional[MERRLSFTSystem] = None
        aligned_tok: Any = None
        aligned_dev: str = "cpu"
        if not args.eval_only:
            aligned_sys, aligned_tok, aligned_dev = _train_and_align_fold(
                fold_name=str(fold_name),
                fold_dir=fold_dir,
                train_samples=train_samples,
                fold_maumg=fold_maumg,
                cfg=cfg,
                weights_dir=args.weights_dir,
                quantization=args.quantization,
                dry_run=args.dry_run,
            )

        def _predict(sample: MESample, guide: MAUMGGuide) -> QTAResponse:
            reasoner = HIPReasoner(cfg, guide)
            recs = extract_or_load_sample_motion(sample, cfg, analyzer)
            base_art = reasoner.run_full(recs)
            if aligned_sys is None:
                return base_art.qta

            # Decode through trained MERRLSFTSystem under token-level causal mask M_{causal}
            aligned_sys.eval()
            test_rec = MEECISBuilder(cfg, guide).build_record(
                sample, recs, enforce_gt_supervision=False
            )
            p_sample = build_rl_prompt_sample(
                test_rec, aligned_tok, analyzer, cfg, aligned_dev
            )
            with torch.no_grad():
                ev_toks, _, _, _ = aligned_sys.encode_evidence_prefix(
                    flow_descriptors=p_sample.flow_descriptors,
                    au_crops=p_sample.au_crops,
                    region_features=p_sample.region_features,
                )
                gen_txt, _, _, _ = aligned_sys.generate_with_token_causal_mask(
                    evidence_tokens=ev_toks,
                    prompt_ids=p_sample.prompt_ids,
                    motion_supported_aus=base_art.motion_supported_aus,
                    activated_aus=base_art.activated_aus,
                    tokenizer=aligned_tok,
                    max_new_tokens=(48 if args.dry_run else cfg.llm.max_new_tokens),
                    temperature=cfg.llm.temperature_infer,
                )
            r_fmt, _ = verify_qta_format(
                gen_txt,
                min_chars=cfg.reward.min_response_chars,
                max_chars=cfg.reward.max_response_chars,
            )
            if r_fmt >= 0.8:
                return parse_qta_response(gen_txt)
            return base_art.qta

        summary = runner.evaluate_fold_predictions(
            fold_name=str(fold_name),
            train_samples=train_samples,
            test_samples=test_samples,
            maumg=fold_maumg,
            predict_fn=_predict,
            reference_motion_fn=lambda s: extract_or_load_sample_motion(s, cfg, analyzer),
            benchmark=bench_key,
            task_classes=args.task_classes,
        )
        fold_summaries.append(summary)

    pooled = runner.pool_fold_summaries(
        fold_summaries, output_path=out_dir / "pooled_metrics.json"
    )
    print(json.dumps(pooled, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
