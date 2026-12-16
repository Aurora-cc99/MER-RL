"""Standalone Token-Masked Supervised Fine-Tuning (SFT) launcher for MER-RL.

Supports both full MER-RL SFT (Evidence Engine + token-level causal/counterfactual masks,
Table B.3) and +HIP instruction transfer tuning across general-purpose backbones (Table V).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.config import MERRLConfig, load_config
from merrl.data.datasets import all_19_au_vector
from merrl.data.me_ecis import ECISRecord, load_ecis_jsonl
from merrl.data.paths import DatasetPathError, resolve_dataset_frame_dir
from merrl.evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    build_29_roi_boxes,
    detect_68_landmarks,
)
from merrl.evidence.expert_graph import crop_au_regions_from_keyframes
from merrl.evidence.projectors import EvidenceTokenLayout
from merrl.hip.causal_mask import partition_sequence_tokens
from merrl.knowledge.au_anatomy import ALL_19_AUS, canonical_au_code
from merrl.knowledge.maumg import MAUMGGuide
from merrl.llm.local_models import apply_merrl_lora, load_local_backbone
from merrl.schemas import (
    ALL_FINE_EMOTIONS,
    COARSE_EMOTIONS,
    PhaseROIMotionRecord,
    parse_qta_response,
)
from merrl.training.sft import MERRLSFTSystem, SFTBatchInputs, TokenMaskedSFTTrainer

LOGGER = logging.getLogger("sft_launcher")


def _try_load_keyframe_au_crops(
    rec: ECISRecord,
    cfg: Optional[MERRLConfig],
    n_keyframes: int,
    device: str,
) -> Optional[torch.Tensor]:
    """Load real landmark-aligned FACS AU crops [1, K_f, 19, 3, H, W] when frames exist locally."""
    if cfg is None or not rec.keyframe_rels:
        return None
    try:
        frame_root = resolve_dataset_frame_dir(rec.dataset, cfg.paths)
    except (DatasetPathError, KeyError):
        return None

    import cv2

    frames_rgb = []
    boxes_list = []
    for rel in rec.keyframe_rels[:n_keyframes]:
        fpath = frame_root / rel
        if not fpath.is_file():
            return None
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lm = detect_68_landmarks(rgb, cfg.paths.dlib_predictor)
        boxes = build_29_roi_boxes(lm, rgb.shape[1], rgb.shape[0])
        frames_rgb.append(rgb)
        boxes_list.append(boxes)

    if not frames_rgb:
        return None
    while len(frames_rgb) < n_keyframes:
        frames_rgb.append(frames_rgb[-1])
        boxes_list.append(boxes_list[-1])

    crops = crop_au_regions_from_keyframes(
        frames_rgb, boxes_list, crop_size=cfg.evidence.crop_size
    )
    return crops.to(device)


def _record_to_sft_batch(
    rec: ECISRecord,
    tokenizer: object,
    maumg: MAUMGGuide,
    analyzer: ExpertDescriptionAnalyzer,
    n_keyframes: int,
    feat_dim: int,
    max_seq_len: int,
    device: str,
    cfg: Optional[MERRLConfig] = None,
) -> SFTBatchInputs:
    prompt_text = f"{rec.system_prompt}\n\n{rec.question}\n"
    resp_text = rec.target_response

    if tokenizer is not None and hasattr(tokenizer, "__call__"):
        p_ids = list(tokenizer(prompt_text, add_special_tokens=True)["input_ids"])
        try:
            r_enc = tokenizer(
                resp_text, add_special_tokens=False, return_offsets_mapping=True
            )
            r_ids = list(r_enc["input_ids"])
            offsets = [tuple(x) for x in r_enc["offset_mapping"]]
        except Exception:
            r_ids = list(tokenizer(resp_text, add_special_tokens=False)["input_ids"])
            offsets = None
    else:
        p_ids = [101 + (i % 1000) for i in range(min(64, max(4, len(prompt_text.split()))))]
        r_ids = [201 + (i % 1000) for i in range(min(128, max(8, len(resp_text.split()))))]
        offsets = None

    budget = max(32, max_seq_len - 77)
    p_ids = p_ids[: budget // 2]
    r_ids = r_ids[: budget - len(p_ids)]
    if offsets is not None:
        offsets = offsets[: len(r_ids)]

    layout = EvidenceTokenLayout.build(n_instruction_tokens=len(p_ids))
    partition = partition_sequence_tokens(
        layout=layout,
        response_text=resp_text,
        response_token_offsets=offsets,
        n_response_tokens=len(r_ids),
    )

    input_ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
    response_labels = torch.tensor(
        [[-100] * (77 + len(p_ids)) + r_ids], dtype=torch.long, device=device
    )

    roi_objs = [
        PhaseROIMotionRecord(
            phase=str(d.get("phase", "rise")),
            roi=int(d.get("roi", 1)),
            region_name=str(d.get("region_name", "")),
            direction_deg=float(d.get("direction_deg", 0.0)),
            direction_label=str(d.get("direction_label", "up")),
            magnitude_px=float(d.get("magnitude_px", 0.0)),
            magnitude_class=str(d.get("magnitude_class", "Micro")),
            coherence=float(d.get("coherence", 0.0)),
            coherence_label=str(d.get("coherence_label", "Low")),
            below_gate=bool(d.get("below_gate", True)),
            au_candidates=list(d.get("au_candidates", [])),
        )
        for d in rec.motion_records
    ]
    flow_desc = analyzer.records_to_feature_tensor(roi_objs).unsqueeze(0).to(device)

    parsed_qta = parse_qta_response(resp_text)
    act_aus = [
        canonical_au_code(a) or a
        for a in (rec.activated_aus or parsed_qta.activated_aus)
    ]
    act_aus = [a for a in act_aus if a in ALL_19_AUS]
    au_idx_map = {a: i for i, a in enumerate(ALL_19_AUS)}
    active_indices = [au_idx_map[a] for a in act_aus]

    fine_name = rec.fine_label if rec.fine_label in ALL_FINE_EMOTIONS else "other"
    coarse_name = (
        rec.coarse_label
        if rec.coarse_label in COARSE_EMOTIONS
        else maumg.coarse_of(fine_name)
    )
    w_prior = torch.from_numpy(maumg.build_dag_prior_matrix(act_aus, fine_name)).to(device)

    target_au = torch.from_numpy(all_19_au_vector(rec.gt_aus)).unsqueeze(0).to(device)
    target_coarse = torch.tensor(
        [COARSE_EMOTIONS.index(coarse_name)], dtype=torch.long, device=device
    )
    target_fine = torch.tensor(
        [ALL_FINE_EMOTIONS.index(fine_name)], dtype=torch.long, device=device
    )

    au_crops = _try_load_keyframe_au_crops(rec, cfg, n_keyframes, device)
    region_feats = None
    if au_crops is None:
        region_feats = torch.zeros(
            (1, n_keyframes, len(ALL_19_AUS), feat_dim),
            dtype=torch.float32,
            device=device,
        )
        for a_i in active_indices:
            region_feats[0, :, a_i, :] = 0.25

    return SFTBatchInputs(
        input_ids=input_ids,
        response_labels=response_labels,
        partition=partition,
        motion_supported_aus=set(rec.motion_supported_aus),
        activated_aus=set(act_aus),
        path_aus=[
            canonical_au_code(a) or a
            for a in (parsed_qta.path_aus or parsed_qta.necessary_aus)
            if canonical_au_code(a) in ALL_19_AUS
        ],
        target_au=target_au,
        target_coarse=target_coarse,
        target_fine=target_fine,
        fine_emotion_name=fine_name,
        flow_descriptors=flow_desc,
        w_prior=w_prior,
        active_au_indices=active_indices,
        au_crops=au_crops,
        region_features=region_feats,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="", help="Path to configs/mer_rl.yaml")
    parser.add_argument("--ecis-jsonl", required=True, help="Path to training ME-ECIS JSONL")
    parser.add_argument("--backbone", default="", help="Override backbone (e.g. Qwen3-VL-8B, Gemma-4-31B, Qwen2.5-VL-7B)")
    parser.add_argument("--weights-dir", default="", help="Explicit local directory of backbone weights")
    parser.add_argument("--exclude-subject", default="", help="Held-out LOSO subject ID")
    parser.add_argument("--hip-only", action="store_true", help="Table V +HIP LM-only instruction tuning mode")
    parser.add_argument("--epochs", type=int, default=0, help="Override SFT epochs (default: 10)")
    parser.add_argument("--lora-r", type=int, default=0, help="Override SFT LoRA rank (default: 64)")
    parser.add_argument("--quantization", default="", choices=["", "none", "4bit"])
    parser.add_argument("--dry-run", action="store_true", help="Run on lightweight standalone causal transformer without local MLLM weights")
    parser.add_argument("--output", required=True, help="Output checkpoint directory")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.backbone:
        cfg.sft.backbone = args.backbone
        cfg.llm.backbone = args.backbone
    if args.epochs > 0:
        cfg.sft.epochs = args.epochs
    if args.lora_r > 0:
        cfg.sft.lora_r = args.lora_r
    if args.hip_only:
        cfg.sft.enable_au_loss = False
        cfg.sft.enable_emo_loss = False
        cfg.sft.enable_flow_loss = False
        cfg.sft.enable_causal_loss = False

    records = load_ecis_jsonl(args.ecis_jsonl)
    if args.exclude_subject:
        records = [r for r in records if r.subject != args.exclude_subject]
    records = [r for r in records if r.split == "train"]
    if not records:
        LOGGER.error("No training records selected from %s", args.ecis_jsonl)
        return 1

    maumg = MAUMGGuide(cfg.maumg)
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, maumg)

    if args.dry_run:
        backbone_model = None
        tokenizer = None
        device = "cpu"
        hidden_dim = 128
    else:
        loaded = load_local_backbone(
            cfg.sft.backbone,
            paths_cfg=cfg.paths,
            explicit_weights_path=args.weights_dir,
            dtype=cfg.llm.dtype,
            quantization=(args.quantization or cfg.llm.quantization),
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

    system = MERRLSFTSystem(
        config=cfg,
        maumg=maumg,
        backbone_model=backbone_model,
        llm_hidden_dim=hidden_dim,
    ).to(device)

    batches = [
        _record_to_sft_batch(
            rec=r,
            tokenizer=tokenizer,
            maumg=maumg,
            analyzer=analyzer,
            n_keyframes=cfg.evidence.n_keyframes,
            feat_dim=cfg.evidence.feature_dim,
            max_seq_len=cfg.sft.max_seq_length,
            device=device,
            cfg=cfg,
        )
        for r in records
    ]

    n_val = max(1, len(batches) // 10) if len(batches) >= 10 else 0
    train_b = batches[:-n_val] if n_val > 0 else batches
    val_b = batches[-n_val:] if n_val > 0 else batches

    out_dir = Path(args.output)
    trainer = TokenMaskedSFTTrainer(system, cfg)
    summary = trainer.fit(train_b, val_batches=val_b, checkpoint_dir=out_dir)
    maumg.save(out_dir / "maumg_fold.json")
    (out_dir / "sft_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info(
        "SFT complete -> %s (best_val_loss=%.4f)", out_dir, summary["best_val_loss"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
