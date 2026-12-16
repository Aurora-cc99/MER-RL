"""End-to-end MER-RL inference pipeline (Evidence Engine -> MAUMG -> Token-Masked HIP -> Q-T-A)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import MERRLConfig, load_config
from .evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    build_29_roi_boxes,
    compute_two_phase_flow,
    detect_68_landmarks,
)
from .evidence.expert_graph import crop_au_regions_from_keyframes
from .evidence.projectors import EvidenceTokenLayout
from .hip.causal_mask import (
    build_token_causal_mask,
    evaluate_counterfactual_drops,
    partition_sequence_tokens,
)
from .hip.layers import HIPChainArtifacts, HIPReasoner
from .hip.templates import build_qta_system_prompt, build_qta_user_prompt
from .knowledge.au_anatomy import ALL_19_AUS, canonical_au_code
from .knowledge.maumg import MAUMGGuide
from .llm.client import LLMClient
from .llm.local_models import load_local_backbone
from .schemas import PhaseROIMotionRecord, QTAResponse, parse_qta_response, verify_qta_format
from .training.sft import MERRLSFTSystem

LOGGER = logging.getLogger(__name__)


class MERRLPipeline:
    """Unified inference pipeline for micro-expression clips.

    Supports three inference backends:
      1. Trained MER-RL checkpoint (`trained_system`: Stage-1 SFT + Stage-2 RPGPO + Stage-3 CGPR)
         executing dual-channel evidence projection, token-masked autoregressive decoding
         (`M_{causal}`), and token-masked counterfactual verification (`M^{(a)}_{cfi}`).
      2. General open-weight / hosted API MLLM (`llm_client`) with HIP verification fallback.
      3. Standalone deterministic MAUMG + five-layer HIP verifier (no GPU weights required).
    """

    def __init__(
        self,
        config: Optional[MERRLConfig] = None,
        maumg: Optional[MAUMGGuide] = None,
        llm_client: Optional[LLMClient] = None,
        trained_system: Optional[MERRLSFTSystem] = None,
        tokenizer: Optional[Any] = None,
    ) -> None:
        self.config = config or load_config()
        self.maumg = maumg or MAUMGGuide(config=self.config.maumg)
        self.analyzer = ExpertDescriptionAnalyzer(self.config.evidence, self.maumg)
        self.reasoner = HIPReasoner(self.config, self.maumg)
        self.llm_client = llm_client
        self.trained_system = trained_system
        self.tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        config: Optional[MERRLConfig] = None,
        sft_checkpoint_dir: Optional[Path | str] = None,
        weights_dir: str = "",
        dry_run: bool = False,
    ) -> "MERRLPipeline":
        """Load an SFT, RPGPO, or CGPR checkpoint directory for end-to-end token-masked inference."""
        cfg = config or load_config()
        ckpt = Path(checkpoint_dir)
        sft_dir = Path(sft_checkpoint_dir) if sft_checkpoint_dir else ckpt

        maumg_candidates = [
            ckpt / "maumg_fold.json",
            ckpt / "maumg.json",
            sft_dir / "maumg_fold.json",
            sft_dir / "maumg.json",
        ]
        maumg_file = next((p for p in maumg_candidates if p.is_file()), None)
        maumg = (
            MAUMGGuide.load(maumg_file, cfg.maumg)
            if maumg_file is not None
            else MAUMGGuide(cfg.maumg)
        )

        heads_candidates = [
            ckpt / "best_sft" / "evidence_and_hip_heads.pt",
            ckpt / "evidence_and_hip_heads.pt",
            sft_dir / "best_sft" / "evidence_and_hip_heads.pt",
            sft_dir / "evidence_and_hip_heads.pt",
        ]
        heads_file = next((p for p in heads_candidates if p.is_file()), None)

        if dry_run:
            sys_mod = MERRLSFTSystem(cfg, maumg, backbone_model=None, llm_hidden_dim=128)
            if heads_file is not None:
                sys_mod.load_evidence_heads(heads_file.parent)
            sys_mod.eval()
            return cls(config=cfg, maumg=maumg, trained_system=sys_mod, tokenizer=None)

        loaded = load_local_backbone(
            cfg.llm.backbone,
            paths_cfg=cfg.paths,
            explicit_weights_path=weights_dir,
            dtype=cfg.llm.dtype,
            quantization=cfg.llm.quantization,
            device_map=cfg.llm.device_map,
        )
        model = loaded.model

        # Apply Stage-1 SFT LoRA (merged) followed by Stage-3 CGPR or Stage-2 RPGPO LoRA if present
        from peft import PeftModel

        sft_adapter = next(
            (
                p
                for p in (
                    sft_dir / "best_sft" / "lora_adapter",
                    sft_dir / "lora_adapter",
                )
                if p.is_dir()
            ),
            None,
        )
        rl_adapter = next(
            (
                p
                for p in (
                    ckpt / "cgpr_lora_adapter",
                    ckpt / "rpgpo_lora_adapter",
                )
                if p.is_dir()
            ),
            None,
        )

        if sft_adapter is not None and rl_adapter is not None:
            model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=False)
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
            model = PeftModel.from_pretrained(model, str(rl_adapter), is_trainable=False)
        elif rl_adapter is not None:
            model = PeftModel.from_pretrained(model, str(rl_adapter), is_trainable=False)
        elif sft_adapter is not None:
            model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=False)

        text_cfg = getattr(model.config, "text_config", model.config)
        hidden_dim = int(getattr(text_cfg, "hidden_size", 4096))
        sys_mod = MERRLSFTSystem(
            cfg, maumg, backbone_model=model, llm_hidden_dim=hidden_dim
        ).to(loaded.device)
        if heads_file is not None:
            sys_mod.load_evidence_heads(heads_file.parent)
        sys_mod.eval()
        return cls(
            config=cfg,
            maumg=maumg,
            trained_system=sys_mod,
            tokenizer=loaded.tokenizer,
        )

    def extract_motion_records_from_images(
        self,
        onset_path: Path | str,
        apex_path: Path | str,
        offset_path: Path | str,
        landmarks_68: Optional[np.ndarray] = None,
    ) -> List[PhaseROIMotionRecord]:
        import cv2

        def _load_rgb(p: Path | str) -> np.ndarray:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read frame image: {p}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        onset_rgb = _load_rgb(onset_path)
        apex_rgb = _load_rgb(apex_path)
        offset_rgb = _load_rgb(offset_path)

        dlib_path = self.config.paths.dlib_predictor
        lm_onset = (
            landmarks_68
            if landmarks_68 is not None
            else detect_68_landmarks(onset_rgb, dlib_path)
        )
        lm_apex = (
            landmarks_68
            if landmarks_68 is not None
            else detect_68_landmarks(apex_rgb, dlib_path)
        )
        lm_offset = (
            landmarks_68
            if landmarks_68 is not None
            else detect_68_landmarks(offset_rgb, dlib_path)
        )

        rise_flow, fall_flow = compute_two_phase_flow(
            onset_rgb,
            apex_rgb,
            offset_rgb,
            landmarks_onset=lm_onset,
            landmarks_apex=lm_apex,
            landmarks_offset=lm_offset,
            method=self.config.evidence.flow_estimator,
            paths_cfg=self.config.paths,
        )
        return self.analyzer.extract_two_phase_records(
            rise_flow, fall_flow, landmarks_68=lm_apex
        )

    @torch.no_grad()
    def _infer_with_trained_system(
        self,
        roi_records: Sequence[PhaseROIMotionRecord],
        base_artifacts: HIPChainArtifacts,
        dataset: str = "",
        au_crops: Optional[torch.Tensor] = None,
    ) -> HIPChainArtifacts:
        assert self.trained_system is not None
        sys_mod = self.trained_system
        sys_mod.eval()
        device = next(sys_mod.parameters()).device

        flow_desc = self.analyzer.records_to_feature_tensor(roi_records).unsqueeze(0).to(device)
        region_feats = None
        if au_crops is not None:
            au_crops = au_crops.to(device)
        else:
            region_feats = torch.zeros(
                (1, self.config.evidence.n_keyframes, len(ALL_19_AUS), self.config.evidence.feature_dim),
                dtype=torch.float32,
                device=device,
            )
            au_idx_map = {a: i for i, a in enumerate(ALL_19_AUS)}
            for a in base_artifacts.activated_aus:
                code = canonical_au_code(a)
                if code in au_idx_map:
                    region_feats[0, :, au_idx_map[code], :] = 0.25

        ev_toks, _, _, _ = sys_mod.encode_evidence_prefix(
            flow_descriptors=flow_desc,
            au_crops=au_crops,
            region_features=region_feats,
        )
        prompt_str = (
            f"{build_qta_system_prompt()}\n\n"
            f"{build_qta_user_prompt(roi_records, dataset=dataset)}\n"
        )
        if self.tokenizer is not None and hasattr(self.tokenizer, "__call__"):
            p_ids = list(self.tokenizer(prompt_str, add_special_tokens=True)["input_ids"])
        else:
            p_ids = [101 + (i % 1000) for i in range(min(48, max(4, len(prompt_str.split()))))]
        p_ids = p_ids[: max(16, self.config.sft.max_seq_length // 2)]
        prompt_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)

        max_toks = 48 if self.tokenizer is None else self.config.llm.max_new_tokens
        gen_txt, comp_ids, _, _ = sys_mod.generate_with_token_causal_mask(
            evidence_tokens=ev_toks,
            prompt_ids=prompt_tensor,
            motion_supported_aus=base_artifacts.motion_supported_aus,
            activated_aus=base_artifacts.activated_aus,
            tokenizer=self.tokenizer,
            max_new_tokens=max_toks,
            temperature=self.config.llm.temperature_infer,
        )
        r_fmt, _ = verify_qta_format(
            gen_txt,
            min_chars=self.config.reward.min_response_chars,
            max_chars=self.config.reward.max_response_chars,
        )
        if r_fmt >= 0.8:
            parsed = parse_qta_response(gen_txt)
            layout = EvidenceTokenLayout.build(n_instruction_tokens=len(p_ids))
            part = partition_sequence_tokens(
                layout, gen_txt, n_response_tokens=int(comp_ids.shape[1])
            )
            text_ids = torch.cat([prompt_tensor, comp_ids], dim=1)
            text_embeds = sys_mod.embed_text_tokens(text_ids)
            full_embeds = torch.cat([ev_toks.to(text_embeds.dtype), text_embeds], dim=1)
            full_ids = torch.cat(
                [torch.zeros((1, ev_toks.shape[1]), dtype=torch.long, device=device), text_ids],
                dim=1,
            )
            m_causal = build_token_causal_mask(
                part, base_artifacts.motion_supported_aus, base_artifacts.activated_aus, device=device
            )
            _, deltas = evaluate_counterfactual_drops(
                forward_logits_fn=lambda masks, embs=None: sys_mod.forward_mllm_with_mask(
                    embs if embs is not None else full_embeds, masks
                ),
                input_ids=full_ids,
                partition=part,
                m_causal=m_causal,
                path_aus=(parsed.path_aus or base_artifacts.path_aus),
                maumg=self.maumg,
                emotion=parsed.predicted_emotion,
                intervention=self.config.hip.cfi_intervention,
                inputs_embeds=full_embeds,
            )
            cf_map = {k: float(v.mean().item()) for k, v in deltas.items()}
            refined = self.reasoner.run_full(
                roi_records=roi_records,
                counterfactual_drops=cf_map,
            )
            refined.qta = parsed
            refined.final_emotion = parsed.predicted_emotion
            return refined

        return base_artifacts

    def infer_from_records(
        self,
        roi_records: Sequence[PhaseROIMotionRecord],
        dataset: str = "",
        use_llm: bool = False,
        au_crops: Optional[torch.Tensor] = None,
    ) -> HIPChainArtifacts:
        """Run five-layer HIP reasoning (via trained checkpoint, LLM client, or deterministic verifier)."""
        artifacts = self.reasoner.run_full(roi_records=roi_records)
        if self.trained_system is not None:
            return self._infer_with_trained_system(
                roi_records, artifacts, dataset=dataset, au_crops=au_crops
            )
        if not use_llm or self.llm_client is None:
            return artifacts

        sys_prompt = build_qta_system_prompt()
        usr_prompt = build_qta_user_prompt(roi_records, dataset=dataset)
        gen = self.llm_client.generate(sys_prompt, usr_prompt)
        r_fmt, _ = verify_qta_format(
            gen.text,
            min_chars=self.config.reward.min_response_chars,
            max_chars=self.config.reward.max_response_chars,
        )
        if r_fmt >= 0.8:
            parsed: QTAResponse = parse_qta_response(gen.text)
            artifacts.qta = parsed
            artifacts.final_emotion = parsed.predicted_emotion
        else:
            LOGGER.warning(
                "LLM output format score %.2f < 0.80; falling back to token-masked HIP verifier.",
                r_fmt,
            )
        return artifacts

    def infer_clip_directory(
        self,
        clip_dir: Path | str,
        onset_idx: Optional[int] = None,
        apex_idx: Optional[int] = None,
        offset_idx: Optional[int] = None,
        dataset: str = "",
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        """Run end-to-end inference on a directory of frame images."""
        import cv2

        folder = Path(clip_dir)
        if not folder.is_dir():
            raise FileNotFoundError(f"Clip frame directory does not exist: {folder}")

        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        frames = sorted(
            [p for p in folder.iterdir() if p.suffix.lower() in exts],
            key=lambda p: (
                int("".join(c for c in p.stem if c.isdigit()) or "0"),
                p.name,
            ),
        )
        if len(frames) < 3:
            raise ValueError(f"Clip directory {folder} requires at least 3 frames.")

        onset_p = (
            frames[0]
            if onset_idx is None
            else frames[max(0, min(len(frames) - 1, onset_idx))]
        )
        apex_p = (
            frames[len(frames) // 2]
            if apex_idx is None
            else frames[max(0, min(len(frames) - 1, apex_idx))]
        )
        offset_p = (
            frames[-1]
            if offset_idx is None
            else frames[max(0, min(len(frames) - 1, offset_idx))]
        )

        records = self.extract_motion_records_from_images(onset_p, apex_p, offset_p)

        au_crops = None
        if self.trained_system is not None:
            k_f = self.config.evidence.n_keyframes
            step_indices = np.linspace(0, len(frames) - 1, num=k_f, dtype=int)
            kf_rgbs = []
            kf_boxes = []
            for idx in step_indices:
                bgr = cv2.imread(str(frames[int(idx)]), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    lm = detect_68_landmarks(rgb, self.config.paths.dlib_predictor)
                    kf_rgbs.append(rgb)
                    kf_boxes.append(build_29_roi_boxes(lm, rgb.shape[1], rgb.shape[0]))
            if len(kf_rgbs) == k_f:
                au_crops = crop_au_regions_from_keyframes(
                    kf_rgbs, kf_boxes, crop_size=self.config.evidence.crop_size
                )

        artifacts = self.infer_from_records(
            records, dataset=dataset, use_llm=use_llm, au_crops=au_crops
        )
        return {
            "clip_dir": str(folder.name),
            "frames_used": {
                "onset": onset_p.name,
                "apex": apex_p.name,
                "offset": offset_p.name,
            },
            "emotion": artifacts.final_emotion,
            "coarse_emotion": artifacts.e_coarse,
            "activated_aus": sorted(artifacts.activated_aus),
            "path_aus": artifacts.path_aus,
            "S_auth": artifacts.s_auth,
            "S_CoT": artifacts.s_cot,
            "z_acc": artifacts.z_acc,
            "S_proto": artifacts.s_proto,
            "S_conf": artifacts.s_conf,
            "qta_output": artifacts.qta.serialize(),
        }


__all__ = ["MERRLPipeline"]
