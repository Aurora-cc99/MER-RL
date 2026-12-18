from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.config import MERRLConfig, load_config
from merrl.data.me_ecis import (
    ECISRecord,
    fit_ecis_priors,
    load_ecis_jsonl,
    motion_records_from_ecis,
    alignment_split,
)
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer
from merrl.hip.layers import HIPReasoner
from merrl.knowledge.au_anatomy import ALL_19_AUS
from merrl.knowledge.maumg import MAUMGGuide
from merrl.llm.local_models import apply_merrl_lora, load_local_backbone
from merrl.training.cgpr import CGPRTrainer, mine_cross_group_pairs
from merrl.training.rewards import VerifiableRewardEngine
from merrl.training.rpgpo import (
    GroupRolloutBatch,
    MERRLPolicyRolloutEngine,
    RLPromptSample,
    RPGPOTrainer,
)
from merrl.training.sft import MERRLSFTSystem
from scripts.sft_launcher import _try_load_keyframe_au_crops, rebuild_fold_targets

LOGGER = logging.getLogger("rpgpo_launcher")


def build_rl_prompt_sample(
    rec: ECISRecord,
    tokenizer: Any,
    analyzer: ExpertDescriptionAnalyzer,
    cfg: MERRLConfig,
    device: str,
) -> RLPromptSample:
    prompt_text = f"{rec.system_prompt}\n\n{rec.question}\n"
    if tokenizer is not None and hasattr(tokenizer, "__call__"):
        p_ids = list(tokenizer(prompt_text, add_special_tokens=True)["input_ids"])
    else:
        p_ids = [101 + (i % 1000) for i in range(min(48, max(4, len(prompt_text.split()))))]
    p_ids = p_ids[: max(16, cfg.sft.max_seq_length // 2)]
    prompt_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)

    roi_objs = motion_records_from_ecis(rec, analyzer)
    flow_desc = analyzer.records_to_feature_tensor(roi_objs).unsqueeze(0).to(device)
    evidence = HIPReasoner(cfg, analyzer.maumg).run_full(roi_objs)

    au_crops = _try_load_keyframe_au_crops(rec, cfg, cfg.evidence.n_keyframes, device)
    region_feats = None
    if au_crops is None:
        if tokenizer is not None:
            raise FileNotFoundError(f"Missing AU crops for {rec.record_id}. Check keyframe_rels and dataset_root.")
        region_feats = torch.zeros(
            (1, cfg.evidence.n_keyframes, len(ALL_19_AUS), cfg.evidence.feature_dim),
            dtype=torch.float32,
            device=device,
        )

    return RLPromptSample(
        prompt_id=rec.record_id,
        prompt_ids=prompt_tensor,
        flow_descriptors=flow_desc,
        motion_supported_aus=evidence.motion_supported_aus,
        activated_aus=evidence.activated_aus,
        motion_records=roi_objs,
        gt_emotion=rec.fine_label,
        gt_aus=list(rec.gt_aus),
        au_crops=au_crops,
        region_features=region_feats,
        reference_response_text=rec.target_response if tokenizer is None else "",
    )


def build_policy_and_reference_systems(
    cfg: MERRLConfig,
    maumg: MAUMGGuide,
    sft_checkpoint_dir: Optional[Path],
    weights_dir: str = "",
    quantization: str = "",
    dry_run: bool = False,
) -> Tuple[MERRLSFTSystem, Optional[MERRLSFTSystem], Any, str]:
    sft_best = None
    if sft_checkpoint_dir is not None:
        cand = sft_checkpoint_dir / "best_sft"
        sft_best = cand if cand.is_dir() else (sft_checkpoint_dir if sft_checkpoint_dir.is_dir() else None)

    if dry_run:
        device = "cpu"
        policy_sys = MERRLSFTSystem(
            config=cfg, maumg=maumg, backbone_model=None, llm_hidden_dim=128
        ).to(device)
        if sft_best is not None and (sft_best / "evidence_and_hip_heads.pt").is_file():
            policy_sys.load_evidence_heads(sft_best)
        for mod in (
            policy_sys.expert_graph,
            policy_sys.expert_desc,
            policy_sys.projector,
            policy_sys.dag_adapter,
        ):
            for p in mod.parameters():
                p.requires_grad = False
        ref_sys = copy.deepcopy(policy_sys).eval()
        for p in ref_sys.parameters():
            p.requires_grad = False
        return policy_sys, ref_sys, None, device

    if sft_best is None:
        raise RuntimeError(
            "Live GPU RPGPO requires `--sft-checkpoint` pointing to the Stage-1 SFT directory."
        )

    sft_lora_dir = sft_best / "lora_adapter"
    if not sft_lora_dir.is_dir() or not (sft_best / "evidence_and_hip_heads.pt").is_file():
        raise FileNotFoundError(f"Both the SFT adapter and evidence heads are required in {sft_best}.")

    loaded = load_local_backbone(
        cfg.llm.backbone,
        paths_cfg=cfg.paths,
        explicit_weights_path=weights_dir,
        dtype=cfg.llm.dtype,
        quantization=(quantization or cfg.llm.quantization),
        device_map=cfg.llm.device_map,
    )
    from peft import PeftModel

    merged_sft = PeftModel.from_pretrained(loaded.model, str(sft_lora_dir), is_trainable=False)
    base_model = merged_sft.merge_and_unload()
    LOGGER.info("Merged SFT LoRA into the frozen reference policy.")

    rl_backbone = apply_merrl_lora(
        base_model,
        r=cfg.rpgpo.lora_r,
        alpha=cfg.rpgpo.lora_alpha,
        dropout=cfg.rpgpo.lora_dropout,
        target_modules=cfg.sft.target_modules,
        gradient_checkpointing=cfg.sft.gradient_checkpointing,
    )
    text_cfg = getattr(rl_backbone.config, "text_config", rl_backbone.config)
    hidden_dim = int(getattr(text_cfg, "hidden_size", 4096))

    policy_sys = MERRLSFTSystem(
        config=cfg,
        maumg=maumg,
        backbone_model=rl_backbone,
        llm_hidden_dim=hidden_dim,
    ).place_heads(loaded.device)
    policy_sys.load_evidence_heads(sft_best)

    for mod in (
        policy_sys.expert_graph,
        policy_sys.expert_desc,
        policy_sys.projector,
        policy_sys.dag_adapter,
    ):
        for p in mod.parameters():
            p.requires_grad = False

    return policy_sys, None, loaded.tokenizer, loaded.device


def run_rpgpo_and_cgpr(
    cfg: MERRLConfig,
    maumg: MAUMGGuide,
    records: List[ECISRecord],
    policy_sys: MERRLSFTSystem,
    ref_sys: Optional[MERRLSFTSystem],
    tokenizer: Any,
    device: str,
    out_dir: Path,
    max_rollout_tokens: int = 512,
    seed_anchor_in_dry_run: bool = False,
) -> Dict[str, Any]:
    if not records or any(
        rec.split.lower() != "train" or rec.dataset.lower() in {"dfme_test_a", "dfme_test_b"}
        for rec in records
    ):
        raise ValueError("Use training records from one fold for alignment.")
    if cfg.rpgpo.beta_cgpr != cfg.cgpr.beta_cgpr:
        raise ValueError("RPGPO and CGPR must share beta_cgpr.")
    analyzer = ExpertDescriptionAnalyzer(cfg.evidence, maumg)
    reward_engine = VerifiableRewardEngine(
        reward_cfg=cfg.reward,
        maumg=maumg,
        gamma_leak=cfg.rpgpo.gamma_leak,
    )
    rollout_engine = MERRLPolicyRolloutEngine(
        policy_system=policy_sys,
        reward_engine=reward_engine,
        tokenizer=tokenizer,
        ref_system=ref_sys,
        max_new_tokens=max_rollout_tokens,
    )

    trainable_params = [p for p in policy_sys.parameters() if p.requires_grad]
    rpgpo_trainer = RPGPOTrainer(
        trainable_params=trainable_params,
        logprob_evaluator=rollout_engine.evaluate_live_logprobs,
        cfg=cfg.rpgpo,
    )

    all_rollout_groups: List[GroupRolloutBatch] = []
    evidence_cache: Dict[int, torch.Tensor] = {}
    rpgpo_history: List[Dict[str, float]] = []

    for step in range(cfg.rpgpo.total_steps):
        batch_groups: List[GroupRolloutBatch] = []
        n_p = min(cfg.rpgpo.prompts_per_batch, len(records))
        for b_i in range(n_p):
            rec = records[(step * n_p + b_i) % len(records)]
            p_sample = build_rl_prompt_sample(rec, tokenizer, analyzer, cfg, device)
            grp = rollout_engine.rollout_group(
                prompt_sample=p_sample,
                step=step,
                group_size=cfg.rpgpo.group_size,
                temperature=cfg.rpgpo.temperature,
                seed_with_reference_anchor=seed_anchor_in_dry_run,
            )
            batch_groups.append(grp)

        stats = rpgpo_trainer.step(batch_groups)
        rpgpo_history.append({"step": step, **stats})
        if cfg.cgpr.enabled:
            for index, group in enumerate(batch_groups):
                record_index = (step * n_p + index) % len(records)
                first = group.trajectories[0]
                if record_index not in evidence_cache:
                    evidence_cache[record_index] = first.evidence_tokens.cpu()
                prompt_ids = first.prompt_ids.cpu()
                for traj in group.trajectories:
                    traj.evidence_tokens = evidence_cache[record_index]
                    traj.prompt_ids = prompt_ids
                    traj.completion_ids = traj.completion_ids.cpu()
                    traj.ref_token_logprobs = traj.ref_token_logprobs.cpu()
                    traj.old_token_logprobs = traj.old_token_logprobs.cpu()
            all_rollout_groups.extend(batch_groups)

        if (step + 1) == cfg.rpgpo.format_stabilization_steps:
            fmt_dir = out_dir / f"format_stabilized_{step + 1}"
            fmt_dir.mkdir(parents=True, exist_ok=True)
            if policy_sys.backbone is not None and hasattr(policy_sys.backbone, "save_pretrained"):
                policy_sys.backbone.save_pretrained(str(fmt_dir / "lora_adapter"))

        if (step + 1) % max(1, cfg.rpgpo.total_steps // 5) == 0 or step == 0:
            LOGGER.info(
                "RPGPO step %d/%d: loss=%.4f reward_mean=%.4f kl=%.5f",
                step + 1,
                cfg.rpgpo.total_steps,
                stats.get("loss_rpgpo", 0.0),
                stats.get("reward_mean", 0.0),
                stats.get("kl_tok", 0.0),
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    if policy_sys.backbone is not None and hasattr(policy_sys.backbone, "save_pretrained"):
        policy_sys.backbone.save_pretrained(str(out_dir / "rpgpo_lora_adapter"))

    cgpr_history: List[Dict[str, float]] = []
    if cfg.cgpr.enabled:
        del rpgpo_trainer
        pairs = mine_cross_group_pairs(
            all_rollout_groups,
            prioritize_shared_anchors=cfg.cgpr.prioritize_shared_anchors,
            maumg=maumg,
        )
        all_rollout_groups.clear()
        evidence_cache.clear()
        LOGGER.info("Mined %d cross-group verified-rejected pairs for CGPR.", len(pairs))
        if pairs:
            frozen = {}
            for pair in pairs:
                for traj in (pair.verified, pair.rejected):
                    if id(traj) not in frozen:
                        frozen[id(traj)] = rollout_engine.evaluate_frozen_logprobs(traj)

            cgpr_trainer = CGPRTrainer(
                trainable_params=trainable_params,
                logprob_evaluator=lambda traj: rollout_engine.evaluate_live_logprobs(traj, temperature=1.0),
                cfg=cfg.cgpr,
            )
            bsz = max(1, min(cfg.cgpr.pairs_per_batch, len(pairs)))
            for c_step in range(cfg.cgpr.total_steps):
                batch_p = [pairs[(c_step * bsz + k) % len(pairs)] for k in range(bsz)]
                f_pos = [frozen[id(p.verified)] for p in batch_p]
                f_neg = [frozen[id(p.rejected)] for p in batch_p]
                c_stats = cgpr_trainer.step(batch_p, f_pos, f_neg)
                cgpr_history.append({"step": c_step, **c_stats})

            if policy_sys.backbone is not None and hasattr(policy_sys.backbone, "save_pretrained"):
                policy_sys.backbone.save_pretrained(str(out_dir / "cgpr_lora_adapter"))

    maumg.save(out_dir / "maumg_fold.json")
    policy_sys.save_evidence_heads(out_dir)
    summary = {
        "rpgpo_steps": len(rpgpo_history),
        "cgpr_steps": len(cgpr_history),
        "final_rpgpo": rpgpo_history[-1] if rpgpo_history else {},
        "final_cgpr": cgpr_history[-1] if cgpr_history else {},
    }
    (out_dir / "alignment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="Path to configs/mer_rl.yaml")
    parser.add_argument("--ecis-jsonl", required=True, help="Path to training ME-ECIS JSONL")
    parser.add_argument("--sft-checkpoint", default="", help="Path to Stage-1 SFT checkpoint dir")
    parser.add_argument("--backbone", default="", help="Override MLLM backbone key")
    parser.add_argument("--weights-dir", default="", help="Explicit local directory of backbone weights")
    parser.add_argument("--quantization", default="", choices=["", "none", "4bit"])
    parser.add_argument("--rpgpo-steps", type=int, default=0, help="Override RPGPO steps (default: 600)")
    parser.add_argument("--cgpr-steps", type=int, default=0, help="Override CGPR steps (default: 400)")
    parser.add_argument("--group-size", type=int, default=0, help="Override G (default: 4)")
    parser.add_argument("--no-cgpr", action="store_true", help="Disable Stage-3 CGPR refinement")
    parser.add_argument("--grpo-baseline", action="store_true", help="Ablate to standard sequence-level GRPO")
    parser.add_argument("--dry-run", action="store_true", help="Run full token-masked loop on standalone CPU transformer")
    parser.add_argument("--output", required=True, help="Output directory for aligned policy")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.backbone:
        cfg.llm.backbone = args.backbone
        cfg.sft.backbone = args.backbone
    if args.rpgpo_steps > 0:
        cfg.rpgpo.total_steps = args.rpgpo_steps
        cfg.reward.total_steps = args.rpgpo_steps
    if args.cgpr_steps > 0:
        cfg.cgpr.total_steps = args.cgpr_steps
    if args.group_size > 0:
        cfg.rpgpo.group_size = args.group_size
    if args.no_cgpr:
        cfg.cgpr.enabled = False
    if args.grpo_baseline:
        cfg.rpgpo.stage_wise_preference = False

    sft_dir = Path(args.sft_checkpoint) if args.sft_checkpoint else None
    records = alignment_split(load_ecis_jsonl(args.ecis_jsonl), sft_dir)
    if not records:
        LOGGER.error("No training records found in %s", args.ecis_jsonl)
        return 1

    maumg_file = sft_dir / "maumg_fold.json" if sft_dir else None
    if sft_dir and sft_dir.name == "best_sft" and not maumg_file.is_file():
        maumg_file = sft_dir.parent / "maumg_fold.json"
    maumg = (
        MAUMGGuide.load(maumg_file, cfg.maumg)
        if maumg_file and maumg_file.is_file()
        else fit_ecis_priors(records, cfg, "alignment_train")
    )

    if maumg.n_train_samples and len(records) != maumg.n_train_samples:
        raise ValueError("Supply only records from the SFT training fold when using a legacy checkpoint")
    records = rebuild_fold_targets(records, cfg, maumg, ExpertDescriptionAnalyzer(cfg.evidence, maumg))
    policy_sys, ref_sys, tokenizer, device = build_policy_and_reference_systems(
        cfg=cfg,
        maumg=maumg,
        sft_checkpoint_dir=sft_dir,
        weights_dir=args.weights_dir,
        quantization=args.quantization,
        dry_run=args.dry_run,
    )
    max_toks = 48 if args.dry_run else cfg.llm.max_new_tokens
    out_dir = Path(args.output)
    run_rpgpo_and_cgpr(
        cfg=cfg,
        maumg=maumg,
        records=records,
        policy_sys=policy_sys,
        ref_sys=ref_sys,
        tokenizer=tokenizer,
        device=device,
        out_dir=out_dir,
        max_rollout_tokens=max_toks,
        seed_anchor_in_dry_run=args.dry_run,
    )
    LOGGER.info("RL alignment complete -> %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
