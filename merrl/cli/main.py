"""CLI entry point for MER-RL (`python -m merrl.cli.main`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import load_config
from ..data.datasets import BENCHMARK_TAXONOMIES, load_benchmark
from ..data.me_ecis import load_ecis_jsonl
from ..data.paths import DATASET_SOURCES, DatasetPathError
from ..eval.metrics import evaluate_full_merrl_suite
from ..knowledge.au_anatomy import CORE_12_AUS, INDEX_TO_ROI, ROI_LABELS
from ..knowledge.maumg import MAUMGGuide, noise_suppression_ratio
from ..llm.client import LLMClient
from ..llm.registry import list_models
from ..pipeline import MERRLPipeline
from ..schemas import (
    ADJUDICATED_EMOTIONS,
    MESample,
    PhaseROIMotionRecord,
    parse_qta_response,
    verify_qta_format,
)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _dump(payload: Any, output: Optional[str] = None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Saved output -> {out_path}")
    else:
        print(text)


def cmd_models(args: argparse.Namespace) -> int:
    specs = list_models(open_weights_only=args.open_weights)
    _dump({"models": [s.to_dict() for s in specs]}, args.output)
    return 0


def cmd_datasets(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    report: Dict[str, Any] = {}
    for src in DATASET_SOURCES:
        try:
            bundle = load_benchmark(src, cfg.paths, n_keyframes=cfg.evidence.n_keyframes)
            report[src] = {"status": "configured", **bundle.summary()}
        except DatasetPathError as exc:
            report[src] = {"status": "empty_local_path", "note": str(exc)}
        except Exception as exc:
            report[src] = {"status": "error", "error": str(exc)}
    report["taxonomies"] = {
        k: {sub: list(vals) for sub, vals in v.items()}
        for k, v in BENCHMARK_TAXONOMIES.items()
    }
    report["core_12_aus"] = list(CORE_12_AUS)
    _dump(report, args.output)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.backbone:
        cfg.llm.backbone = args.backbone
    if args.backend:
        cfg.llm.backend = args.backend

    if args.checkpoint:
        pipeline = MERRLPipeline.from_checkpoint(
            checkpoint_dir=args.checkpoint,
            config=cfg,
            sft_checkpoint_dir=(args.sft_checkpoint or None),
            dry_run=args.dry_run,
        )
    else:
        maumg = (
            MAUMGGuide.load(args.maumg, cfg.maumg)
            if args.maumg
            else MAUMGGuide(cfg.maumg)
        )
        client = LLMClient(cfg) if args.use_llm else None
        pipeline = MERRLPipeline(config=cfg, maumg=maumg, llm_client=client)

    result = pipeline.infer_clip_directory(
        clip_dir=args.clip,
        onset_idx=args.onset,
        apex_idx=args.apex,
        offset_idx=args.offset,
        dataset=args.dataset,
        use_llm=args.use_llm,
    )
    _dump(result, args.output)
    return 0


def cmd_fit_maumg(args: argparse.Namespace) -> int:
    """Estimate fold-isolated MAUMG priors from an ME-ECIS JSONL or configured benchmark."""
    cfg = load_config(args.config)
    samples: List[MESample] = []
    if args.ecis_jsonl:
        recs = load_ecis_jsonl(args.ecis_jsonl)
        for r in recs:
            if args.exclude_subject and r.subject == args.exclude_subject:
                continue
            if r.split == "train":
                samples.append(
                    MESample(
                        sample_id=r.record_id,
                        dataset=r.dataset,
                        subject=r.subject,
                        clip=r.clip,
                        onset=0,
                        apex=0,
                        offset=0,
                        fine_label=r.fine_label,
                        coarse_label=r.coarse_label,
                        aus=list(r.gt_aus),
                    )
                )
    elif args.dataset:
        bundle = load_benchmark(args.dataset, cfg.paths, n_keyframes=cfg.evidence.n_keyframes)
        samples = [
            s
            for s in bundle.samples
            if not (args.exclude_subject and s.subject == args.exclude_subject)
        ]

    guide = MAUMGGuide.fit_from_fold(
        samples,
        config=cfg.maumg,
        fold_name=(f"excl_{args.exclude_subject}" if args.exclude_subject else "fitted"),
    )
    if args.output:
        guide.save(args.output)
    _dump(
        {
            "fold_name": guide.fold_name,
            "n_train_samples": guide.n_train_samples,
            "proposition1_zeta_2anc_4noise": round(
                noise_suppression_ratio(2, 4, cfg.maumg.s_anchor, cfg.maumg.s_noise), 4
            ),
            "anchor_sets": {
                emo: sorted(guide.anchor_aus(emo)) for emo in ADJUDICATED_EMOTIONS
            },
        },
        None if args.output else "",
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Evaluate a JSONL file of predictions against ground-truth MER, 12-AU, and ME-VQA fields."""
    cfg = load_config(args.config)
    maumg = MAUMGGuide(cfg.maumg)
    rows = [
        json.loads(line)
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    y_true, y_pred = [], []
    y_true_c, y_pred_c = [], []
    au_true, au_pred = [], []
    cand_texts, ref_texts = [], []

    for row in rows:
        gt_emo = str(row.get("fine_label") or row.get("gt_emotion") or "other").strip().lower()
        gt_coarse = str(row.get("coarse_label") or maumg.coarse_of(gt_emo)).strip().lower()
        raw_resp = str(row.get("prediction") or row.get("qta_output") or "")
        if "<answer>" in raw_resp:
            qta = parse_qta_response(raw_resp)
            pred_emo = qta.predicted_emotion
            pred_aus = qta.activated_aus
            pred_txt = qta.anatomical_description or raw_resp
        else:
            pred_emo = str(row.get("pred_emotion") or raw_resp or "other").strip().lower()
            pred_aus = list(row.get("pred_aus") or [])
            pred_txt = str(row.get("pred_text") or raw_resp)

        y_true.append(gt_emo)
        y_pred.append(pred_emo)
        y_true_c.append(gt_coarse)
        y_pred_c.append(maumg.coarse_of(pred_emo))
        au_true.append(list(row.get("gt_aus") or []))
        au_pred.append(pred_aus)

        ref_t = str(row.get("reference_text") or row.get("target_response") or "")
        if "<think>" in ref_t:
            ref_qta = parse_qta_response(ref_t)
            ref_t = ref_qta.anatomical_description or ref_t
        if ref_t:
            cand_texts.append(pred_txt)
            ref_texts.append(ref_t)

    suite = evaluate_full_merrl_suite(
        y_true=y_true,
        y_pred=y_pred,
        au_true=au_true,
        au_pred=au_pred,
        candidate_texts=cand_texts,
        reference_texts=ref_texts,
        y_true_coarse=y_true_c,
        y_pred_coarse=y_pred_c,
    )
    suite["n_evaluated"] = len(rows)
    _dump(suite, args.output)
    return 0


def cmd_demo_chain(args: argparse.Namespace) -> int:
    """Synthesize a canonical five-layer HIP Q-T-A chain for any of the 8 emotions (Supplementary Section D)."""
    cfg = load_config(args.config)
    maumg = MAUMGGuide(cfg.maumg)
    pipeline = MERRLPipeline(config=cfg, maumg=maumg)

    presets: Dict[str, List[tuple]] = {
        "happiness": [(19, 135.0, 0.76, 0.90), (20, 45.0, 0.75, 0.89), (17, 90.0, 0.54, 0.87), (18, 90.0, 0.55, 0.88)],
        "surprise": [(13, 90.0, 0.90, 0.92), (15, 90.0, 0.91, 0.93), (14, 90.0, 0.61, 0.88), (16, 90.0, 0.62, 0.89), (7, 90.0, 0.46, 0.86)],
        "disgust": [(14, 270.0, 0.61, 0.89), (16, 270.0, 0.60, 0.88), (7, 270.0, 0.38, 0.82), (21, 92.0, 0.31, 0.78), (22, 92.0, 0.31, 0.77)],
        "anger": [(14, 270.0, 0.58, 0.88), (16, 270.0, 0.59, 0.88), (7, 270.0, 0.35, 0.80), (19, 198.0, 0.30, 0.75), (20, 342.0, 0.29, 0.74)],
        "fear": [(14, 270.0, 0.56, 0.86), (16, 270.0, 0.57, 0.87), (7, 270.0, 0.34, 0.79), (23, 272.0, 0.29, 0.76), (24, 272.0, 0.29, 0.75)],
        "sadness": [(19, 180.0, 0.45, 0.82), (20, 0.0, 0.44, 0.81), (23, 270.0, 0.34, 0.78), (27, 90.0, 0.26, 0.72)],
        "contempt": [(20, 45.0, 0.56, 0.88), (19, 135.0, 0.07, 0.30)],
        "repression": [(27, 90.0, 0.26, 0.76), (28, 90.0, 0.25, 0.75), (19, 225.0, 0.24, 0.72), (20, 315.0, 0.24, 0.73)],
    }
    specs = presets.get(args.emotion, presets["disgust"])
    records: List[PhaseROIMotionRecord] = []
    analyzer = pipeline.analyzer
    for roi_idx, deg, mag, coh in specs:
        r_name = ROI_LABELS[INDEX_TO_ROI[roi_idx]]
        records.append(
            PhaseROIMotionRecord(
                phase="rise",
                roi=roi_idx,
                region_name=r_name,
                direction_deg=deg,
                direction_label="canonical",
                magnitude_px=mag,
                magnitude_class=analyzer.classify_magnitude(mag),
                coherence=coh,
                coherence_label=analyzer.classify_coherence(coh),
                below_gate=(mag <= cfg.evidence.mag_gate_px),
                kappa_m=analyzer.magnitude_credibility(mag),
                kappa_c=analyzer.coherence_credibility(coh),
            )
        )

    artifacts = pipeline.infer_from_records(records, use_llm=False)
    r_fmt, checks = verify_qta_format(artifacts.qta.serialize())
    _dump(
        {
            "requested_emotion": args.emotion,
            "predicted_emotion": artifacts.final_emotion,
            "format_reward": r_fmt,
            "format_checks": checks,
            "S_auth": artifacts.s_auth,
            "S_CoT": artifacts.s_cot,
            "z_acc": artifacts.z_acc,
            "S_proto": artifacts.s_proto,
            "S_conf": artifacts.s_conf,
            "qta": artifacts.qta.serialize(),
        },
        args.output,
    )
    return 0


def cmd_verify_schema(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    score, checks = verify_qta_format(text)
    _dump({"R_format": score, "checks": checks}, args.output)
    return 0 if score == 1.0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merrl",
        description="MER-RL: Hierarchical Causal Reasoning and RL-Aligned Micro-Expression Understanding",
    )
    parser.add_argument("--config", default="", help="Path to YAML config (default: configs/mer_rl.yaml)")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List registered open-weight and hosted MLLM backbones")
    p_models.add_argument("--open-weights", action="store_true", help="Show open-weight models only")
    p_models.add_argument("--output", default="", help="Optional JSON output file")
    p_models.set_defaults(func=cmd_models)

    p_ds = sub.add_parser("datasets", help="Check configured status of the 5 public ME benchmarks")
    p_ds.add_argument("--output", default="", help="Optional JSON output file")
    p_ds.set_defaults(func=cmd_datasets)

    p_run = sub.add_parser("run", help="Run five-layer HIP inference on a clip frame directory")
    p_run.add_argument("--clip", required=True, help="Directory containing ME clip frames")
    p_run.add_argument("--dataset", default="casme3", help="Benchmark key (casme2, samm, casme3, dfme, 4dme)")
    p_run.add_argument("--onset", type=int, default=None, help="Optional 0-based onset frame index")
    p_run.add_argument("--apex", type=int, default=None, help="Optional 0-based apex frame index")
    p_run.add_argument("--offset", type=int, default=None, help="Optional 0-based offset frame index")
    p_run.add_argument("--checkpoint", default="", help="Optional trained SFT/RPGPO/CGPR checkpoint directory")
    p_run.add_argument("--sft-checkpoint", default="", help="Optional Stage-1 SFT dir when --checkpoint is RL-only")
    p_run.add_argument("--maumg", default="", help="Optional fold-fitted MAUMG JSON path")
    p_run.add_argument("--backbone", default="", help="Override MLLM backbone key")
    p_run.add_argument("--backend", default="", choices=["", "local", "hosted"])
    p_run.add_argument("--use-llm", action="store_true", help="Decode through configured MLLM backend")
    p_run.add_argument("--dry-run", action="store_true", help="Load standalone CPU transformer checkpoint without local MLLM weights")
    p_run.add_argument("--output", default="", help="Optional JSON output file")
    p_run.set_defaults(func=cmd_run)

    p_maumg = sub.add_parser("fit-maumg", help="Fit fold-isolated MAUMG priors on training data")
    p_maumg.add_argument("--ecis-jsonl", default="", help="Path to ME-ECIS JSONL")
    p_maumg.add_argument("--dataset", default="", help="Benchmark key if fitting directly from configured dataset")
    p_maumg.add_argument("--exclude-subject", default="", help="Held-out LOSO subject ID")
    p_maumg.add_argument("--output", default="", help="Output MAUMG JSON path")
    p_maumg.set_defaults(func=cmd_fit_maumg)

    p_eval = sub.add_parser("eval", help="Evaluate predictions JSONL on MER, 12-core AU UF1, and ME-VQA metrics")
    p_eval.add_argument("--predictions", required=True, help="JSONL file containing predictions and ground-truth labels")
    p_eval.add_argument("--output", default="", help="Optional JSON report path")
    p_eval.set_defaults(func=cmd_eval)

    p_demo = sub.add_parser("demo-chain", help="Generate and verify a five-layer HIP Q-T-A chain")
    p_demo.add_argument("--emotion", default="disgust", choices=list(ADJUDICATED_EMOTIONS))
    p_demo.add_argument("--output", default="", help="Optional JSON output file")
    p_demo.set_defaults(func=cmd_demo_chain)

    p_ver = sub.add_parser("verify-schema", help="Validate a Q-T-A completion against Appendix C.6 JSON Schema")
    p_ver.add_argument("--file", default="", help="File containing <think>...</think><answer>...</answer>")
    p_ver.add_argument("--text", default="", help="Inline completion string")
    p_ver.add_argument("--output", default="", help="Optional JSON output file")
    p_ver.set_defaults(func=cmd_verify_schema)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
