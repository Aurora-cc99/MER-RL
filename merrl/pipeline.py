from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import MERRLConfig, load_config
from .data.paths import sample_keyframe_indices
from .evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    build_29_roi_boxes,
    compute_two_phase_flow,
    detect_68_landmarks,
)
from .evidence.expert_graph import crop_au_regions_from_keyframes
from .evidence.projectors import EvidenceTokenLayout
from .hip.causal_mask import partition_generated_tokens
from .hip.layers import HIPChainArtifacts, HIPReasoner
from .hip.templates import build_qta_system_prompt, build_qta_user_prompt
from .knowledge.au_anatomy import ALL_19_AUS
from .knowledge.maumg import MAUMGGuide
from .llm.client import LLMClient
from .llm.local_models import load_local_backbone
from .schemas import PhaseROIMotionRecord, QTAResponse, parse_qta_response, verify_qta_format
from .training.sft import MERRLSFTSystem

LOGGER = logging.getLogger(__name__)


class MERRLPipeline:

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
        cfg = config or load_config()
        ckpt = Path(checkpoint_dir)
        if not ckpt.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")
        sft_dir = Path(sft_checkpoint_dir) if sft_checkpoint_dir else ckpt
        if not sft_dir.is_dir():
            raise FileNotFoundError(f"SFT checkpoint not found: {sft_dir}")

        maumg_candidates = [
            ckpt / "maumg_fold.json",
            ckpt / "maumg.json",
            sft_dir / "maumg_fold.json",
            sft_dir / "maumg.json",
        ]
        maumg_file = next((p for p in maumg_candidates if p.is_file()), None)
        if maumg_file is None and not dry_run:
            raise FileNotFoundError("Missing training-fold MAUMG priors in checkpoint directories")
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

        if heads_file is None:
            raise FileNotFoundError("Missing evidence_and_hip_heads.pt in checkpoint directories")
        if dry_run:
            sys_mod = MERRLSFTSystem(cfg, maumg, backbone_model=None, llm_hidden_dim=128)
            sys_mod.load_evidence_heads(heads_file.parent)
            sys_mod.eval()
            return cls(config=cfg, maumg=maumg, trained_system=sys_mod, tokenizer=None)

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

        if sft_adapter is None:
            raise FileNotFoundError("Missing SFT LoRA adapter. For RL checkpoints, supply --sft-checkpoint.")
        if sft_dir != ckpt and rl_adapter is None:
            raise FileNotFoundError(f"No RPGPO or CGPR adapter under {ckpt}")
        loaded = load_local_backbone(
            cfg.llm.backbone,
            paths_cfg=cfg.paths,
            explicit_weights_path=weights_dir,
            dtype=cfg.llm.dtype,
            quantization=cfg.llm.quantization,
            device_map=cfg.llm.device_map,
        )
        model = loaded.model

        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(sft_adapter), is_trainable=False)
        if rl_adapter is not None:
            model = model.merge_and_unload()
            model = PeftModel.from_pretrained(model, str(rl_adapter), is_trainable=False)

        text_cfg = getattr(model.config, "text_config", model.config)
        hidden_dim = int(getattr(text_cfg, "hidden_size", 4096))
        sys_mod = MERRLSFTSystem(
            cfg, maumg, backbone_model=model, llm_hidden_dim=hidden_dim
        ).place_heads(loaded.device)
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
        device = next(sys_mod.projector.parameters()).device

        flow_desc = self.analyzer.records_to_feature_tensor(roi_records).unsqueeze(0).to(device)
        region_feats = None
        if au_crops is not None:
            au_crops = au_crops.to(device)
        elif sys_mod.backbone is not None:
            raise ValueError("Trained inference requires the clip's AU crops")
        else:
            region_feats = torch.zeros(
                (1, self.config.evidence.n_keyframes, len(ALL_19_AUS), self.config.evidence.feature_dim),
                dtype=torch.float32,
                device=device,
            )

        ev_toks, _, _, _ = sys_mod.encode_evidence_prefix(
            flow_descriptors=flow_desc,
            au_crops=au_crops,
            region_features=region_feats,
        )
        prompt_str = (
            f"{build_qta_system_prompt()}\n\n"
            f"{build_qta_user_prompt(roi_records, dataset=dataset, include_motion=False)}\n"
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
        if r_fmt == 1.0:
            parsed = parse_qta_response(gen_txt)
            layout = EvidenceTokenLayout.build(n_instruction_tokens=len(p_ids))
            part = partition_generated_tokens(layout, gen_txt, comp_ids, self.tokenizer)
            refined = sys_mod.verify_generated_response(
                ev_toks, prompt_tensor, comp_ids, part, roi_records,
                base_artifacts.motion_supported_aus, base_artifacts.activated_aus,
                base_artifacts.e_route, parsed.path_aus, parsed.predicted_emotion,
            )
            cf = parsed.think["counterfactual"]
            measured = refined.qta.think["counterfactual"]
            cf["counterfactual_analysis"] = measured["counterfactual_analysis"]
            for key in ("delta_P_mean", "delta_P_max", "S_CoT", "z_acc"):
                cf["verdict"][key] = measured["verdict"][key]
            for key in ("suppression_confidence", "confidence_final"):
                value = refined.qta.answer[key]
                parsed.think["meta_cognition"][key] = value
                parsed.answer[key] = value
            parsed.think["meta_cognition"]["final_emotion"] = parsed.predicted_emotion
            parsed.raw_text = parsed.serialize()
            refined.qta = parsed
            refined.final_emotion = parsed.predicted_emotion
            return refined

        if self.tokenizer is not None:
            raise ValueError(f"Invalid HIP response from trained policy (format reward {r_fmt:.2f})")
        return base_artifacts

    def infer_from_records(
        self,
        roi_records: Sequence[PhaseROIMotionRecord],
        dataset: str = "",
        use_llm: bool = False,
        au_crops: Optional[torch.Tensor] = None,
    ) -> HIPChainArtifacts:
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
        if r_fmt == 1.0:
            parsed: QTAResponse = parse_qta_response(gen.text)
            artifacts.qta = parsed
            artifacts.final_emotion = parsed.predicted_emotion
        else:
            LOGGER.warning(
                "LLM output format score %.2f < 1.0. Using the HIP verifier.",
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

        onset = 0 if onset_idx is None else onset_idx
        offset = len(frames) - 1 if offset_idx is None else offset_idx
        apex = (onset + offset + 1) // 2 if apex_idx is None else apex_idx
        if not 0 <= onset <= apex <= offset < len(frames):
            raise ValueError("Expected 0 <= onset <= apex <= offset < frame count")
        onset_p, apex_p, offset_p = frames[onset], frames[apex], frames[offset]

        records = self.extract_motion_records_from_images(onset_p, apex_p, offset_p)

        au_crops = None
        if self.trained_system is not None:
            k_f = self.config.evidence.n_keyframes
            step_indices = sample_keyframe_indices(onset, apex, offset, k_f)
            kf_rgbs = []
            kf_boxes = []
            for idx in step_indices:
                bgr = cv2.imread(str(frames[int(idx)]), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Could not read frame: {frames[idx]}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                lm = detect_68_landmarks(rgb, self.config.paths.dlib_predictor)
                kf_rgbs.append(rgb)
                kf_boxes.append(build_29_roi_boxes(lm, rgb.shape[1], rgb.shape[0]))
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
            "coarse_emotion": self.maumg.coarse_of(artifacts.final_emotion),
            "routed_emotion": artifacts.e_route,
            "activated_aus": sorted(artifacts.activated_aus),
            "path_aus": artifacts.path_aus,
            "delta_by_au": artifacts.delta_by_au,
            "S_auth": artifacts.s_auth,
            "S_CoT": artifacts.s_cot,
            "z_acc": artifacts.z_acc,
            "S_proto": artifacts.s_proto,
            "S_conf": artifacts.s_conf,
            "qta_output": artifacts.qta.serialize(),
        }


__all__ = ["MERRLPipeline"]
