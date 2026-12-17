from __future__ import annotations

from contextlib import contextmanager
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import RPGPOConfig
from ..evidence.projectors import EvidenceTokenLayout
from ..hip.causal_mask import (
    SequenceTokenPartition,
    build_token_causal_mask,
    evaluate_counterfactual_drops,
    partition_sequence_tokens,
)
from ..knowledge.au_anatomy import ALL_19_AUS, canonical_au_code
from ..schemas import parse_qta_response
from .rewards import GroupRewardEvaluation, SampleRewardBreakdown, VerifiableRewardEngine
from .sft import MERRLSFTSystem

LOGGER = logging.getLogger(__name__)


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass
class RLPromptSample:

    prompt_id: str
    prompt_ids: torch.Tensor
    flow_descriptors: torch.Tensor
    motion_supported_aus: Set[str]
    activated_aus: Set[str]
    gt_emotion: str
    gt_aus: List[str]
    au_crops: Optional[torch.Tensor] = None
    region_features: Optional[torch.Tensor] = None
    reference_response_text: str = ""


@dataclass
class RolloutTrajectory:

    prompt_id: str
    response_text: str
    token_spans: List[int]
    old_token_logprobs: torch.Tensor
    ref_token_logprobs: torch.Tensor
    reward: SampleRewardBreakdown
    gt_emotion: str = ""
    prompt_ids: Optional[torch.Tensor] = None
    completion_ids: Optional[torch.Tensor] = None
    evidence_tokens: Optional[torch.Tensor] = None
    partition: Optional[SequenceTokenPartition] = None
    motion_supported_aus: Set[str] = field(default_factory=set)
    activated_aus: Set[str] = field(default_factory=set)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupRolloutBatch:

    prompt_id: str
    trajectories: List[RolloutTrajectory]
    reward_eval: GroupRewardEvaluation
    stage_returns: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    accumulated_log_ratios: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    stage_advantages: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))


def compute_stage_preference_advantages(
    trajectories: Sequence[RolloutTrajectory],
    beta_pref: float = 0.10,
    stage_wise_preference: bool = True,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    g_size = len(trajectories)
    if g_size == 0:
        empty = np.zeros((0, 6), dtype=np.float64)
        return empty, empty, empty

    if not stage_wise_preference:
        totals = np.array([t.reward.total_reward for t in trajectories], dtype=np.float64)
        mu = float(totals.mean())
        sigma = float(totals.std())
        adv_seq = (
            (totals - mu) / (sigma + eps) if sigma > eps else np.zeros_like(totals)
        )
        tiled = np.repeat(adv_seq[:, None], 6, axis=1)
        return tiled, np.zeros((g_size, 6), dtype=np.float64), tiled

    stage_r = np.array(
        [t.reward.stage_rewards_gated for t in trajectories], dtype=np.float64
    )
    total_r = np.array([t.reward.total_reward for t in trajectories], dtype=np.float64)
    sigma_r = float(total_r.std())
    mu_l = stage_r.mean(axis=0)

    chi = np.array(
        [t.reward.transition_factors for t in trajectories], dtype=np.float64
    )

    gamma_tilde = np.zeros((g_size, 6), dtype=np.float64)
    norm_denom = sigma_r + eps
    for l_idx in range(5, -1, -1):
        diff = stage_r[:, l_idx] - mu_l[l_idx]
        immediate = np.where(np.abs(diff) <= 1e-12, 0.0, diff / norm_denom)
        continuation = (
            chi[:, l_idx] * gamma_tilde[:, l_idx + 1] if l_idx < 5 else 0.0
        )
        gamma_tilde[:, l_idx] = immediate + continuation

    rho = np.zeros((g_size, 6), dtype=np.float64)
    for i, traj in enumerate(trajectories):
        old_lp = traj.old_token_logprobs.detach().cpu().float().numpy()
        ref_lp = traj.ref_token_logprobs.detach().cpu().float().numpy()
        diff_lp = np.clip(old_lp - ref_lp, -20.0, 20.0)
        spans_arr = np.asarray(traj.token_spans, dtype=np.int64)
        for span_id in range(1, 7):
            mask = spans_arr == span_id
            if np.any(mask):
                rho[i, span_id - 1] = float(diff_lp[mask].mean())
            else:
                rho[i, span_id - 1] = 0.0

    rho_bar = np.zeros((g_size, 6), dtype=np.float64)
    for l_idx in range(5, -1, -1):
        cont_rho = chi[:, l_idx] * rho_bar[:, l_idx + 1] if l_idx < 5 else 0.0
        rho_bar[:, l_idx] = rho[:, l_idx] + cont_rho

    advantages = np.zeros((g_size, 6), dtype=np.float64)
    if g_size < 2:
        return gamma_tilde, rho_bar, advantages

    for l_idx in range(6):
        g_col = gamma_tilde[:, l_idx]
        r_col = rho_bar[:, l_idx]
        gamma_diff = g_col[:, None] - g_col[None, :]
        rho_diff = float(beta_pref) * (r_col[:, None] - r_col[None, :])
        residuals = _sigmoid_np(gamma_diff) - _sigmoid_np(rho_diff)
        np.fill_diagonal(residuals, 0.0)
        advantages[:, l_idx] = residuals.sum(axis=1) / float(g_size - 1)

    return gamma_tilde, rho_bar, advantages


def compute_rpgpo_loss(
    current_token_logprobs_list: Sequence[torch.Tensor],
    group_batch: GroupRolloutBatch,
    cfg: Optional[RPGPOConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    rcfg = cfg or RPGPOConfig()
    g_size = len(group_batch.trajectories)
    if g_size == 0:
        raise ValueError("Empty GroupRolloutBatch passed to compute_rpgpo_loss.")

    device = current_token_logprobs_list[0].device
    surrogate_terms: List[torch.Tensor] = []
    kl_terms: List[torch.Tensor] = []
    clip_fracs: List[float] = []

    for i, (cur_lp, traj) in enumerate(
        zip(current_token_logprobs_list, group_batch.trajectories)
    ):
        l_i = cur_lp.shape[0]
        if l_i == 0:
            continue
        old_lp = traj.old_token_logprobs.to(device=device, dtype=torch.float32)
        ref_lp = traj.ref_token_logprobs.to(device=device, dtype=torch.float32)
        cur_lp_f = cur_lp.float()

        adv_row = group_batch.stage_advantages[i]
        tok_adv_vals = [
            float(adv_row[min(5, max(0, int(sp) - 1))]) for sp in traj.token_spans[:l_i]
        ]
        tok_adv = torch.tensor(tok_adv_vals, device=device, dtype=torch.float32)

        log_ratio = (cur_lp_f - old_lp).clamp(-10.0, 10.0)
        r_it = torch.exp(log_ratio)
        r_clipped = torch.clamp(
            r_it, 1.0 - float(rcfg.eps_clip), 1.0 + float(rcfg.eps_clip)
        )
        j_it = torch.minimum(r_it * tok_adv, r_clipped * tok_adv)
        surrogate_terms.append(j_it.mean())

        clipped_flag = ((r_it - r_clipped).abs() > 1e-6).float().mean().item()
        clip_fracs.append(float(clipped_flag))

        log_varrho = (ref_lp - cur_lp_f).clamp(-10.0, 10.0)
        varrho = torch.exp(log_varrho)
        kl_it = varrho - log_varrho - 1.0
        kl_terms.append(kl_it.mean())

    mean_surrogate = torch.stack(surrogate_terms).mean()
    mean_kl = torch.stack(kl_terms).mean()
    loss = -mean_surrogate + float(rcfg.beta_kl) * mean_kl

    stats = {
        "loss_rpgpo": float(loss.detach().item()),
        "surrogate_j": float(mean_surrogate.detach().item()),
        "kl_tok": float(mean_kl.detach().item()),
        "clip_fraction": round(float(np.mean(clip_fracs)) if clip_fracs else 0.0, 4),
        "reward_mean": group_batch.reward_eval.group_mean_reward,
        "reward_std": group_batch.reward_eval.group_std_reward,
        "lambda_group": group_batch.reward_eval.lambda_group,
    }
    return loss, stats


class MERRLPolicyRolloutEngine:

    def __init__(
        self,
        policy_system: MERRLSFTSystem,
        reward_engine: VerifiableRewardEngine,
        tokenizer: Optional[Any] = None,
        ref_system: Optional[MERRLSFTSystem] = None,
        max_new_tokens: int = 512,
    ) -> None:
        self.policy_system = policy_system
        self.ref_system = ref_system
        self.reward_engine = reward_engine
        self.tokenizer = tokenizer
        self.max_new_tokens = max(16, int(max_new_tokens))

    @contextmanager
    def _reference_context(self) -> Iterator[MERRLSFTSystem]:
        if self.ref_system is not None:
            self.ref_system.eval()
            yield self.ref_system
            return
        bb = self.policy_system.backbone
        if bb is not None and hasattr(bb, "disable_adapter"):
            with bb.disable_adapter():
                yield self.policy_system
            return
        yield self.policy_system

    def _tokenize_completion(
        self, text: str, device: torch.device
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[int, int]]]]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "__call__"):
            try:
                enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                ids = list(enc["input_ids"]) or [1]
                offs = [tuple(x) for x in enc["offset_mapping"]][: len(ids)]
                return torch.tensor([ids], dtype=torch.long, device=device), offs
            except Exception:
                ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"]) or [1]
                return torch.tensor([ids], dtype=torch.long, device=device), None
        words = (text or "<think>{}</think><answer>{}</answer>").split()
        ids = [(abs(hash(w)) % (self.policy_system.vocab_size - 200)) + 200 for w in words[:96]]
        if not ids:
            ids = [201]
        return torch.tensor([ids], dtype=torch.long, device=device), None

    @torch.no_grad()
    def _measure_mllm_counterfactual_max(
        self,
        evidence_tokens: torch.Tensor,
        prompt_ids: torch.Tensor,
        comp_ids: torch.Tensor,
        partition: SequenceTokenPartition,
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
        path_aus: Sequence[str],
        emotion: str,
    ) -> float:
        valid_path = [
            canonical_au_code(a) or a
            for a in path_aus
            if (canonical_au_code(a) or a) in ALL_19_AUS
        ]
        if not valid_path:
            return 0.0
        device = evidence_tokens.device
        text_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        text_embeds = self.policy_system.embed_text_tokens(text_ids)
        full_embeds = torch.cat([evidence_tokens.to(text_embeds.dtype), text_embeds], dim=1)
        prefix_pad = torch.zeros((1, evidence_tokens.shape[1]), dtype=torch.long, device=device)
        full_ids = torch.cat([prefix_pad, text_ids], dim=1)

        m_causal = build_token_causal_mask(
            partition=partition,
            motion_supported_aus=motion_supported_aus,
            activated_aus=activated_aus,
            device=device,
            dtype=torch.float32,
        )
        _, deltas = evaluate_counterfactual_drops(
            forward_logits_fn=lambda masks, embs=None: self.policy_system.forward_mllm_with_mask(
                embs if embs is not None else full_embeds, masks
            ),
            input_ids=full_ids,
            partition=partition,
            m_causal=m_causal,
            path_aus=valid_path,
            maumg=self.policy_system.maumg,
            emotion=emotion,
            intervention=self.policy_system.config.hip.cfi_intervention,
            inputs_embeds=full_embeds,
            inactive_aus=(set(ALL_19_AUS) - set(activated_aus)),
        )
        if not deltas:
            return 0.0
        return float(max(float(v.mean().item()) for v in deltas.values()))

    @torch.no_grad()
    def rollout_group(
        self,
        prompt_sample: RLPromptSample,
        step: int,
        group_size: int = 4,
        temperature: float = 0.70,
        seed_with_reference_anchor: bool = False,
    ) -> GroupRolloutBatch:
        self.policy_system.eval()
        device = prompt_sample.flow_descriptors.device
        evidence_tokens, _, _, _ = self.policy_system.encode_evidence_prefix(
            flow_descriptors=prompt_sample.flow_descriptors,
            au_crops=prompt_sample.au_crops,
            region_features=prompt_sample.region_features,
        )
        evidence_detached = evidence_tokens.detach()
        layout = EvidenceTokenLayout.build(
            n_instruction_tokens=int(prompt_sample.prompt_ids.shape[1])
        )

        texts: List[str] = []
        comp_ids_list: List[torch.Tensor] = []
        partitions: List[SequenceTokenPartition] = []
        old_lps_list: List[torch.Tensor] = []
        ref_lps_list: List[torch.Tensor] = []
        cf_max_list: List[Optional[float]] = []

        for g_idx in range(max(1, int(group_size))):
            if seed_with_reference_anchor and g_idx == 0 and prompt_sample.reference_response_text:
                gen_text = prompt_sample.reference_response_text
                comp_ids, offsets = self._tokenize_completion(gen_text, device)
            else:
                gen_text, comp_ids, _, _ = self.policy_system.generate_with_token_causal_mask(
                    evidence_tokens=evidence_detached,
                    prompt_ids=prompt_sample.prompt_ids,
                    motion_supported_aus=prompt_sample.motion_supported_aus,
                    activated_aus=prompt_sample.activated_aus,
                    tokenizer=self.tokenizer,
                    max_new_tokens=self.max_new_tokens,
                    temperature=temperature,
                )
                offsets = None
                if self.tokenizer is not None:
                    _, offsets = self._tokenize_completion(gen_text, device)

            part = partition_sequence_tokens(
                layout=layout,
                response_text=gen_text,
                response_token_offsets=offsets,
                n_response_tokens=int(comp_ids.shape[1]),
            )
            old_lp = self.policy_system.evaluate_response_token_logprobs(
                evidence_tokens=evidence_detached,
                prompt_ids=prompt_sample.prompt_ids,
                completion_ids=comp_ids,
                partition=part,
                motion_supported_aus=prompt_sample.motion_supported_aus,
                activated_aus=prompt_sample.activated_aus,
            ).detach()

            with self._reference_context() as ref_sys:
                ref_ev, _, _, _ = ref_sys.encode_evidence_prefix(
                    flow_descriptors=prompt_sample.flow_descriptors,
                    au_crops=prompt_sample.au_crops,
                    region_features=prompt_sample.region_features,
                )
                ref_lp = ref_sys.evaluate_response_token_logprobs(
                    evidence_tokens=ref_ev.detach(),
                    prompt_ids=prompt_sample.prompt_ids,
                    completion_ids=comp_ids,
                    partition=part,
                    motion_supported_aus=prompt_sample.motion_supported_aus,
                    activated_aus=prompt_sample.activated_aus,
                ).detach()

            parsed = parse_qta_response(gen_text)
            path_aus = parsed.path_aus or list(prompt_sample.activated_aus)
            cf_max = self._measure_mllm_counterfactual_max(
                evidence_tokens=evidence_detached,
                prompt_ids=prompt_sample.prompt_ids,
                comp_ids=comp_ids,
                partition=part,
                motion_supported_aus=prompt_sample.motion_supported_aus,
                activated_aus=prompt_sample.activated_aus,
                path_aus=path_aus,
                emotion=parsed.predicted_emotion,
            )

            texts.append(gen_text)
            comp_ids_list.append(comp_ids)
            partitions.append(part)
            old_lps_list.append(old_lp)
            ref_lps_list.append(ref_lp)
            cf_max_list.append(cf_max)

        reward_eval = self.reward_engine.evaluate_group(
            responses=texts,
            gt_emotion=prompt_sample.gt_emotion,
            gt_aus=prompt_sample.gt_aus,
            motion_supported_aus=prompt_sample.motion_supported_aus,
            step=step,
            counterfactual_max_overrides=cf_max_list,
        )

        trajs: List[RolloutTrajectory] = []
        for idx, bd in enumerate(reward_eval.breakdowns):
            part = partitions[idx]
            resp_spans = part.token_layers[layout.prefix_length :]
            trajs.append(
                RolloutTrajectory(
                    prompt_id=prompt_sample.prompt_id,
                    response_text=texts[idx],
                    token_spans=resp_spans,
                    old_token_logprobs=old_lps_list[idx],
                    ref_token_logprobs=ref_lps_list[idx],
                    reward=bd,
                    gt_emotion=prompt_sample.gt_emotion,
                    prompt_ids=prompt_sample.prompt_ids,
                    completion_ids=comp_ids_list[idx],
                    evidence_tokens=evidence_detached,
                    partition=part,
                    motion_supported_aus=set(prompt_sample.motion_supported_aus),
                    activated_aus=set(prompt_sample.activated_aus),
                )
            )
        return GroupRolloutBatch(
            prompt_id=prompt_sample.prompt_id,
            trajectories=trajs,
            reward_eval=reward_eval,
        )

    def evaluate_live_logprobs(self, traj: RolloutTrajectory) -> torch.Tensor:
        if (
            traj.evidence_tokens is None
            or traj.prompt_ids is None
            or traj.completion_ids is None
            or traj.partition is None
        ):
            raise ValueError(
                "RolloutTrajectory lacks encoded tensors required for live MLLM logprob evaluation."
            )
        self.policy_system.train()
        return self.policy_system.evaluate_response_token_logprobs(
            evidence_tokens=traj.evidence_tokens,
            prompt_ids=traj.prompt_ids,
            completion_ids=traj.completion_ids,
            partition=traj.partition,
            motion_supported_aus=traj.motion_supported_aus,
            activated_aus=traj.activated_aus,
        )

    @torch.no_grad()
    def evaluate_frozen_logprobs(self, traj: RolloutTrajectory) -> torch.Tensor:
        if (
            traj.evidence_tokens is None
            or traj.prompt_ids is None
            or traj.completion_ids is None
            or traj.partition is None
        ):
            return traj.old_token_logprobs.detach()
        self.policy_system.eval()
        return self.policy_system.evaluate_response_token_logprobs(
            evidence_tokens=traj.evidence_tokens,
            prompt_ids=traj.prompt_ids,
            completion_ids=traj.completion_ids,
            partition=traj.partition,
            motion_supported_aus=traj.motion_supported_aus,
            activated_aus=traj.activated_aus,
        ).detach()


class RPGPOTrainer:

    def __init__(
        self,
        trainable_params: Sequence[nn.Parameter],
        logprob_evaluator: Callable[[RolloutTrajectory], torch.Tensor],
        cfg: Optional[RPGPOConfig] = None,
    ) -> None:
        self.cfg = cfg or RPGPOConfig()
        self.params = [p for p in trainable_params if p.requires_grad]
        self.logprob_evaluator = logprob_evaluator
        self.optimizer = torch.optim.AdamW(
            self.params, lr=self.cfg.learning_rate, weight_decay=0.0
        )

    def prepare_group_batch(self, batch: GroupRolloutBatch) -> GroupRolloutBatch:
        gamma_t, rho_b, adv = compute_stage_preference_advantages(
            trajectories=batch.trajectories,
            beta_pref=self.cfg.beta_pref,
            stage_wise_preference=self.cfg.stage_wise_preference,
        )
        batch.stage_returns = gamma_t
        batch.accumulated_log_ratios = rho_b
        batch.stage_advantages = adv
        return batch

    def step(self, groups: Sequence[GroupRolloutBatch]) -> Dict[str, float]:
        for grp in groups:
            self.prepare_group_batch(grp)

        agg: Dict[str, float] = {}
        total_evals = 0
        n_epochs = max(1, int(self.cfg.ppo_epochs))

        for _ in range(n_epochs):
            self.optimizer.zero_grad()
            valid_groups = 0
            for grp in groups:
                cur_lps = [self.logprob_evaluator(traj) for traj in grp.trajectories]
                loss, stats = compute_rpgpo_loss(cur_lps, grp, self.cfg)
                (loss / float(max(1, len(groups)))).backward()
                valid_groups += 1
                total_evals += 1
                for k, v in stats.items():
                    agg[k] = agg.get(k, 0.0) + float(v)

            if valid_groups > 0:
                torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.cfg.grad_clip)
                self.optimizer.step()

        return {k: round(v / max(1, total_evals), 5) for k, v in agg.items()}


__all__ = [
    "RLPromptSample",
    "RolloutTrajectory",
    "GroupRolloutBatch",
    "MERRLPolicyRolloutEngine",
    "compute_stage_preference_advantages",
    "compute_rpgpo_loss",
    "RPGPOTrainer",
]
