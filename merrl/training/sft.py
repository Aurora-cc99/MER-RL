from __future__ import annotations

from contextlib import contextmanager
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import MERRLConfig, SFTConfig
from ..evidence.expert_description import ExpertDescriptionModule
from ..evidence.expert_graph import ExpertGraph, ExpertGraphOutput
from ..evidence.projectors import DualChannelProjector, EvidenceTokenLayout
from ..hip.causal_mask import (
    NEG_INF,
    IncrementalHIPMaskTracker,
    SequenceTokenPartition,
    build_token_causal_mask,
    compute_differentiable_causal_loss,
    evaluate_counterfactual_drops,
)
from ..hip.layers import HIPChainArtifacts, HIPReasoner, SampleAdaptedDAG
from ..knowledge.au_anatomy import ALL_19_AUS
from ..knowledge.maumg import MAUMGGuide
from ..schemas import PhaseROIMotionRecord

LOGGER = logging.getLogger(__name__)


@contextmanager
def _inject_4d_self_attention_mask(
    backbone: nn.Module,
    mask_4d: torch.Tensor,
) -> Iterator[None]:
    handles: List[Any] = []
    applied = False

    def _pre_hook(_module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        nonlocal applied
        if "attention_mask" in kwargs:
            new_kwargs = dict(kwargs)
            cur_mask = kwargs.get("attention_mask")
            hidden_arg = kwargs.get("hidden_states", args[0] if args else None)
            if isinstance(cur_mask, torch.Tensor) and cur_mask.is_floating_point():
                target_dtype = cur_mask.dtype
            elif isinstance(hidden_arg, torch.Tensor) and hidden_arg.is_floating_point():
                target_dtype = hidden_arg.dtype
            elif mask_4d.is_floating_point():
                target_dtype = mask_4d.dtype
            else:
                target_dtype = torch.float32
            target_dev = (
                hidden_arg.device
                if isinstance(hidden_arg, torch.Tensor)
                else mask_4d.device
            )
            new_kwargs["attention_mask"] = mask_4d.to(
                device=target_dev,
                dtype=target_dtype,
            )
            applied = True
            return args, new_kwargs
        return None

    for name, mod in backbone.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("self_attn", "attn") and "vision" not in name.lower() and "visual" not in name.lower():
            try:
                handles.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
            except TypeError:
                pass
    checkpointed = [m for m in backbone.modules() if getattr(m, "gradient_checkpointing", False) is True]
    try:
        for module in checkpointed:
            module.gradient_checkpointing = False
        yield
        if not applied:
            raise RuntimeError("Backbone rejected the HIP mask and has no compatible self-attention hook")
    finally:
        for module in checkpointed:
            module.gradient_checkpointing = True
        for h in handles:
            h.remove()


@dataclass
class SFTBatchInputs:

    input_ids: torch.Tensor
    response_labels: torch.Tensor
    partition: SequenceTokenPartition
    motion_supported_aus: Set[str]
    activated_aus: Set[str]
    path_aus: List[str]
    target_au: torch.Tensor
    target_coarse: torch.Tensor
    target_fine: torch.Tensor
    fine_emotion_name: str
    flow_descriptors: torch.Tensor
    w_prior: torch.Tensor
    active_au_indices: List[int]
    au_crops: Optional[torch.Tensor] = None
    region_features: Optional[torch.Tensor] = None
    s_auth_scalar: float = 0.75


class MERRLSFTSystem(nn.Module):

    def __init__(
        self,
        config: MERRLConfig,
        maumg: MAUMGGuide,
        backbone_model: Optional[nn.Module] = None,
        llm_hidden_dim: int = 4096,
        vocab_size: int = 32768,
    ) -> None:
        super().__init__()
        self.config = config
        self.maumg = maumg
        self.backbone = backbone_model
        self._hip_reasoner = HIPReasoner(config, maumg)

        if backbone_model is not None and hasattr(backbone_model, "config"):
            cfg_obj = backbone_model.config
            text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
            llm_hidden_dim = int(getattr(text_cfg, "hidden_size", llm_hidden_dim))
            vocab_size = int(getattr(text_cfg, "vocab_size", vocab_size))
        self.llm_hidden_dim = int(llm_hidden_dim)
        self.vocab_size = int(vocab_size)

        self.expert_graph = ExpertGraph(
            config=config.evidence,
            co_occurrence_prior=maumg.co_occurrence_prior,
        )
        self.expert_desc = ExpertDescriptionModule(config=config.evidence)
        self.projector = DualChannelProjector(
            static_dim=config.evidence.feature_dim,
            dynamic_dim=config.evidence.dynamic_feature_dim,
            llm_hidden_dim=self.llm_hidden_dim,
        )
        self.dag_adapter = SampleAdaptedDAG(
            hidden_dim=self.llm_hidden_dim,
            dag_proj_dim=config.hip.dag_proj_dim,
        )
        self._tiny_vocab_head: Optional[nn.Module] = None
        self._tiny_embed: Optional[nn.Embedding] = None
        self._tiny_attn: Optional[nn.MultiheadAttention] = None
        if self.backbone is None:
            self._tiny_embed = nn.Embedding(self.vocab_size, self.llm_hidden_dim)
            self._tiny_attn = nn.MultiheadAttention(
                self.llm_hidden_dim, num_heads=4, batch_first=True
            )
            self._tiny_vocab_head = nn.Linear(
                self.llm_hidden_dim, self.vocab_size, bias=False
            )

    def place_heads(self, device: str | torch.device) -> MERRLSFTSystem:
        for module in self.children():
            if module is not self.backbone:
                module.to(device)
        return self

    def embed_text_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.backbone is not None:
            embed_fn = self.backbone.get_input_embeddings()
            return embed_fn(token_ids)
        assert self._tiny_embed is not None
        return self._tiny_embed(token_ids.clamp(0, self.vocab_size - 1))

    def encode_evidence_prefix(
        self,
        flow_descriptors: torch.Tensor,
        au_crops: Optional[torch.Tensor] = None,
        region_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ExpertGraphOutput, torch.Tensor, Dict[str, torch.Tensor]]:
        graph_out: ExpertGraphOutput = self.expert_graph(
            crops=au_crops,
            region_features=region_features,
        )
        y_dyn, flow_preds = self.expert_desc(flow_descriptors)
        evidence_tokens, p_static, _ = self.projector(graph_out.y_static, y_dyn)
        return evidence_tokens, graph_out, p_static, flow_preds

    def forward_mllm_with_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask_4d: torch.Tensor,
        return_hidden_states: bool = False,
    ) -> Any:
        bsz = inputs_embeds.shape[0]
        if attention_mask_4d.shape[0] == 1 and bsz > 1:
            attention_mask_4d = attention_mask_4d.expand(bsz, -1, -1, -1)
        elif bsz == 1 and attention_mask_4d.shape[0] > 1:
            inputs_embeds = inputs_embeds.expand(attention_mask_4d.shape[0], -1, -1)

        if self.backbone is not None:
            mask_cast = attention_mask_4d.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            extra_kw: Dict[str, Any] = (
                {"output_hidden_states": True} if return_hidden_states else {}
            )
            try:
                out = self.backbone(
                    inputs_embeds=inputs_embeds,
                    attention_mask=mask_cast,
                    use_cache=False,
                    **extra_kw,
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except (ValueError, RuntimeError, TypeError, IndexError):
                pad_2d = torch.ones(
                    inputs_embeds.shape[:2],
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
                with _inject_4d_self_attention_mask(self.backbone, mask_cast):
                    out = self.backbone(
                        inputs_embeds=inputs_embeds,
                        attention_mask=pad_2d,
                        use_cache=False,
                        **extra_kw,
                    )
            if not return_hidden_states:
                return out.logits
            hidden_tuple = getattr(out, "hidden_states", None)
            if not hidden_tuple:
                raise RuntimeError("The AU graph requires masked hidden states from the backbone")
            return out.logits, hidden_tuple[-1]

        assert self._tiny_attn is not None and self._tiny_vocab_head is not None
        num_heads = self._tiny_attn.num_heads
        attn_3d = (
            attention_mask_4d.squeeze(1)
            .to(inputs_embeds.dtype)
            .repeat_interleave(num_heads, dim=0)
        )
        h, _ = self._tiny_attn(
            inputs_embeds,
            inputs_embeds,
            inputs_embeds,
            attn_mask=attn_3d,
            need_weights=False,
        )
        last_hidden = h + inputs_embeds
        logits = self._tiny_vocab_head(last_hidden)
        if return_hidden_states:
            return logits, last_hidden
        return logits

    @staticmethod
    def compute_length_normalized_lm_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:].to(shift_logits.device)
        valid_mask = (shift_labels != -100).float()
        token_ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.clamp_min(0).reshape(-1),
            reduction="none",
        ).reshape(shift_labels.shape)
        per_sample_len = valid_mask.sum(dim=-1).clamp_min(1.0)
        per_sample_loss = (token_ce * valid_mask).sum(dim=-1) / per_sample_len
        return per_sample_loss.mean()

    def evaluate_response_token_logprobs(
        self,
        evidence_tokens: torch.Tensor,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        partition: SequenceTokenPartition,
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
        temperature: float = 1.0,
    ) -> torch.Tensor:
        device = evidence_tokens.device
        text_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        text_embeds = self.embed_text_tokens(text_ids)
        full_embeds = torch.cat([evidence_tokens.to(text_embeds.dtype), text_embeds], dim=1)

        if self.config.hip.enforce_token_causal_mask:
            m_causal = build_token_causal_mask(
                partition=partition,
                motion_supported_aus=motion_supported_aus,
                activated_aus=activated_aus,
                device=device,
                dtype=torch.float32,
            )
        else:
            t_len = full_embeds.shape[1]
            m_causal = torch.triu(
                torch.full((t_len, t_len), NEG_INF, device=device), diagonal=1
            ).view(1, 1, t_len, t_len)

        logits = self.forward_mllm_with_mask(full_embeds, m_causal)
        prefix_len = evidence_tokens.shape[1] + prompt_ids.shape[1]
        resp_len = completion_ids.shape[1]
        pred_logits = logits[0, prefix_len - 1 : prefix_len + resp_len - 1, :].float()
        if temperature > 1e-4:
            pred_logits = pred_logits / float(temperature)
        log_probs = F.log_softmax(pred_logits, dim=-1)
        target = completion_ids[0].to(log_probs.device).unsqueeze(-1)
        return log_probs.gather(-1, target).squeeze(-1).to(device)

    @torch.no_grad()
    def generate_with_token_causal_mask(
        self,
        evidence_tokens: torch.Tensor,
        prompt_ids: torch.Tensor,
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
        tokenizer: Optional[Any] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[str, torch.Tensor, List[int], torch.Tensor]:
        device = evidence_tokens.device
        layout = EvidenceTokenLayout.build(n_instruction_tokens=int(prompt_ids.shape[1]))
        tracker = IncrementalHIPMaskTracker(
            layout=layout,
            motion_supported_aus=motion_supported_aus,
            activated_aus=activated_aus,
        )

        prompt_embeds = self.embed_text_tokens(prompt_ids)
        cur_embeds = torch.cat([evidence_tokens.to(prompt_embeds.dtype), prompt_embeds], dim=1)
        prefix_total = cur_embeds.shape[1]

        cur_mask = torch.triu(
            torch.full((prefix_total, prefix_total), NEG_INF, device=device, dtype=torch.float32),
            diagonal=1,
        ).view(1, 1, prefix_total, prefix_total)

        gen_ids: List[int] = []
        gen_lps: List[float] = []
        gen_layers: List[int] = []

        if eos_token_id is None and tokenizer is not None:
            eos_token_id = getattr(tokenizer, "eos_token_id", None)

        for _ in range(max(1, int(max_new_tokens))):
            logits = self.forward_mllm_with_mask(cur_embeds, cur_mask)
            next_logits = logits[0, -1, :].float()
            if temperature > 1e-4:
                next_logits = next_logits / float(temperature)
                probs = torch.softmax(next_logits, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_tok = int(torch.argmax(next_logits).item())

            tok_lp = float(F.log_softmax(next_logits, dim=-1)[next_tok].item())
            piece = (
                tokenizer.decode([next_tok], skip_special_tokens=False)
                if tokenizer is not None and hasattr(tokenizer, "decode")
                else f" tok{next_tok}"
            )
            new_row = tracker.step_token(piece, device=device, dtype=torch.float32)
            if not self.config.hip.enforce_token_causal_mask:
                new_row.zero_()

            gen_ids.append(next_tok)
            gen_lps.append(tok_lp)
            gen_layers.append(tracker.token_layers[-1])

            t_prev = cur_mask.shape[-1]
            right_col = torch.full((1, 1, t_prev, 1), NEG_INF, device=device, dtype=torch.float32)
            top_padded = torch.cat([cur_mask, right_col], dim=-1)
            cur_mask = torch.cat([top_padded, new_row], dim=-2)

            next_id_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            next_emb = self.embed_text_tokens(next_id_tensor).to(cur_embeds.dtype)
            cur_embeds = torch.cat([cur_embeds, next_emb], dim=1)

            if eos_token_id is not None and next_tok == int(eos_token_id):
                break
            if "</answer>" in tracker.generated_text:
                break

        comp_ids = torch.tensor([gen_ids], dtype=torch.long, device=device)
        lp_tensor = torch.tensor(gen_lps, dtype=torch.float32, device=device)
        decoded = (
            tokenizer.decode(gen_ids[:-1] if gen_ids[-1] == eos_token_id else gen_ids, skip_special_tokens=False)
            if tokenizer is not None and hasattr(tokenizer, "decode")
            else tracker.generated_text
        )
        return decoded, comp_ids, gen_layers, lp_tensor

    def adapted_dag(
        self,
        masked_hidden: torch.Tensor,
        partition: SequenceTokenPartition,
        active_aus: Sequence[str],
        emotion: str,
        w_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not partition.emotion_answer_tokens:
            raise ValueError("Missing target emotion tokens in the answer")
        nodes = []
        for au in active_aus:
            state = masked_hidden[0, partition.layout.static_index_by_au[au]]
            dynamic = partition.layout.dynamic_indices_by_au.get(au, [])
            if dynamic:
                state = (state + masked_hidden[0, dynamic].mean(dim=0)) * 0.5
            nodes.append(state)
        nodes.append(masked_hidden[0, partition.emotion_answer_tokens].mean(dim=0))
        if w_prior is None:
            w_prior = torch.from_numpy(self.maumg.build_dag_prior_matrix(active_aus, emotion))
        weight = self.dag_adapter.u_q.weight
        return self.dag_adapter(torch.stack(nodes).to(weight), w_prior.to(weight))

    @torch.no_grad()
    def verify_generated_response(
        self,
        evidence_tokens: torch.Tensor,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        partition: SequenceTokenPartition,
        motion_records: Sequence[PhaseROIMotionRecord],
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
        route: str,
        path: Sequence[str],
        emotion: str,
    ) -> HIPChainArtifacts:
        if not partition.emotion_answer_tokens:
            raise ValueError("Cannot locate the emotion tokens in the generated answer")
        if len(path) > 3 or len(set(path)) != len(path) or not set(path).issubset(ALL_19_AUS):
            raise ValueError("A reported path must contain at most three distinct supported AU identifiers")
        device = evidence_tokens.device
        text_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        text_embeds = self.embed_text_tokens(text_ids)
        full_embeds = torch.cat([evidence_tokens.to(text_embeds.dtype), text_embeds], dim=1)
        padding = text_ids.new_zeros((1, evidence_tokens.shape[1]))
        full_ids = torch.cat([padding, text_ids], dim=1)
        mask = build_token_causal_mask(partition, motion_supported_aus, activated_aus, device=device)
        active = [a for a in ALL_19_AUS if a in activated_aus]
        adapted_w = None

        def score(masks, embeddings):
            nonlocal adapted_w
            logits, hidden = self.forward_mllm_with_mask(embeddings, masks, return_hidden_states=True)
            graph, _ = self.adapted_dag(hidden[:1], partition, active, route)
            adapted_w = graph.float().cpu().numpy()
            return logits

        _, deltas = evaluate_counterfactual_drops(
            forward_logits_fn=score, input_ids=full_ids, partition=partition,
            m_causal=mask, path_aus=path, maumg=self.maumg, emotion=emotion,
            intervention=self.config.hip.cfi_intervention, inputs_embeds=full_embeds,
            inactive_aus=set(ALL_19_AUS) - set(active),
        )
        return self._hip_reasoner.run_full(
            motion_records, counterfactual_drops={au: v.item() for au, v in deltas.items()},
            adapted_w=adapted_w, reported_path=path, reported_emotion=emotion,
        )

    def compute_sample_losses(
        self,
        item: SFTBatchInputs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        sft_cfg: SFTConfig = self.config.sft
        device = item.flow_descriptors.device

        evidence_tokens, graph_out, _, flow_preds = self.encode_evidence_prefix(
            flow_descriptors=item.flow_descriptors,
            au_crops=item.au_crops,
            region_features=item.region_features,
        )

        text_embeds = self.embed_text_tokens(item.input_ids)
        full_embeds = torch.cat([evidence_tokens.to(text_embeds.dtype), text_embeds], dim=1)

        prefix_pad_ids = torch.zeros(
            (1, evidence_tokens.shape[1]), dtype=torch.long, device=device
        )
        full_token_ids = torch.cat([prefix_pad_ids, item.input_ids], dim=1)

        if self.config.hip.enforce_token_causal_mask:
            m_causal = build_token_causal_mask(
                partition=item.partition,
                motion_supported_aus=item.motion_supported_aus,
                activated_aus=item.activated_aus,
                device=device,
                dtype=torch.float32,
            )
        else:
            t_len = full_embeds.shape[1]
            m_causal = torch.triu(
                torch.full((t_len, t_len), NEG_INF, device=device), diagonal=1
            ).view(1, 1, t_len, t_len)

        use_path = (
            sft_cfg.enable_causal_loss
            and bool(item.active_au_indices)
            and item.fine_emotion_name != "other"
        )
        if use_path:
            logits, masked_hidden = self.forward_mllm_with_mask(
                full_embeds, m_causal, return_hidden_states=True
            )
        else:
            logits = self.forward_mllm_with_mask(full_embeds, m_causal)

        zero = torch.zeros((), device=device, dtype=torch.float32)
        loss_lm = (
            self.compute_length_normalized_lm_loss(logits, item.response_labels).to(device)
            if sft_cfg.enable_lm_loss
            else zero
        )
        raw_au, raw_emo, aux_stats = ExpertGraph.compute_auxiliary_losses(
            graph_out, item.target_au, item.target_coarse, item.target_fine
        )
        loss_au = raw_au if sft_cfg.enable_au_loss else zero
        loss_emo = raw_emo if sft_cfg.enable_emo_loss else zero
        loss_flow = (
            self.expert_desc.compute_flow_loss(flow_preds, item.flow_descriptors)
            if sft_cfg.enable_flow_loss
            else zero
        )

        if use_path:
            active_au_names = [ALL_19_AUS[i] for i in item.active_au_indices]
            w_adapted, h_w = self.adapted_dag(
                masked_hidden, item.partition, active_au_names, item.fine_emotion_name, item.w_prior
            )

            with torch.no_grad():
                w_np = w_adapted.detach().cpu().float().numpy()
                effective_path = self._hip_reasoner._select_best_causal_path(
                    active_au_names, item.fine_emotion_name, w_np
                )

            dir_fit_tensors = {
                au: self.expert_desc.differentiable_au_direction_fit(flow_preds, au)
                for au in active_au_names
            }
            s_auth_t = self._hip_reasoner.compute_differentiable_path_authenticity(
                path_aus=effective_path,
                emotion=item.fine_emotion_name,
                w_adapted=w_adapted,
                active_aus=active_au_names,
                h_w=h_w,
                dir_fit_by_au=dir_fit_tensors,
            )
            inactive_set = set(ALL_19_AUS) - set(active_au_names)

            def _batched_forward(
                mask_batch: torch.Tensor,
                embeds_batch: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                emb = embeds_batch if embeds_batch is not None else full_embeds
                return self.forward_mllm_with_mask(emb, mask_batch)

            loss_causal, causal_stats = compute_differentiable_causal_loss(
                forward_logits_fn=_batched_forward,
                input_ids=full_token_ids,
                partition=item.partition,
                m_causal=m_causal,
                path_aus=effective_path,
                motion_supported_aus=item.motion_supported_aus,
                s_auth_tensor=s_auth_t,
                h_w_tensor=h_w,
                hip_cfg=self.config.hip,
                maumg=self.maumg,
                emotion=item.fine_emotion_name,
                inputs_embeds=full_embeds,
                inactive_aus=inactive_set,
            )
        else:
            loss_causal = zero
            causal_stats = {"loss_causal": 0.0}

        lam_s = float(sft_cfg.lambda_struct)
        total = loss_lm + loss_au + loss_emo + lam_s * (loss_flow + loss_causal)

        metrics = {
            **aux_stats,
            "loss_total": float(total.detach().item()),
            "loss_lm": float(loss_lm.detach().item()),
            "loss_au": float(loss_au.detach().item()),
            "loss_emo": float(loss_emo.detach().item()),
            "loss_flow": float(loss_flow.detach().item()),
            **causal_stats,
        }
        return total, metrics

    def save_evidence_heads(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "expert_graph": self.expert_graph.state_dict(),
                "expert_desc": self.expert_desc.state_dict(),
                "projector": self.projector.state_dict(),
                "dag_adapter": self.dag_adapter.state_dict(),
                **(
                    {
                        "tiny_embed": self._tiny_embed.state_dict(),
                        "tiny_attn": self._tiny_attn.state_dict(),
                        "tiny_vocab_head": self._tiny_vocab_head.state_dict(),
                    }
                    if self.backbone is None
                    and self._tiny_embed is not None
                    and self._tiny_attn is not None
                    and self._tiny_vocab_head is not None
                    else {}
                ),
            },
            directory / "evidence_and_hip_heads.pt",
        )

    def load_evidence_heads(self, checkpoint_dir: Path | str) -> None:
        pt_file = Path(checkpoint_dir) / "evidence_and_hip_heads.pt"
        if not pt_file.is_file():
            raise FileNotFoundError(f"Evidence heads checkpoint not found: {pt_file}")
        state = torch.load(str(pt_file), map_location="cpu", weights_only=True)
        self.expert_graph.load_state_dict(state["expert_graph"], strict=False)
        self.expert_desc.load_state_dict(state["expert_desc"], strict=False)
        self.projector.load_state_dict(state["projector"], strict=False)
        self.dag_adapter.load_state_dict(state["dag_adapter"], strict=False)
        if self.backbone is None:
            if "tiny_embed" in state and self._tiny_embed is not None:
                self._tiny_embed.load_state_dict(state["tiny_embed"], strict=False)
            if "tiny_attn" in state and self._tiny_attn is not None:
                self._tiny_attn.load_state_dict(state["tiny_attn"], strict=False)
            if "tiny_vocab_head" in state and self._tiny_vocab_head is not None:
                self._tiny_vocab_head.load_state_dict(state["tiny_vocab_head"], strict=False)


class TokenMaskedSFTTrainer:

    def __init__(self, system: MERRLSFTSystem, config: MERRLConfig) -> None:
        self.system = system
        self.config = config
        self.sft_cfg = config.sft
        trainable_params = [p for p in self.system.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.sft_cfg.learning_rate,
            betas=(self.sft_cfg.adam_beta1, self.sft_cfg.adam_beta2),
            weight_decay=self.sft_cfg.weight_decay,
        )

    def _lr_at_step(self, step: int, total_steps: int) -> float:
        warmup = max(1, int(round(total_steps * self.sft_cfg.warmup_ratio)))
        peak = float(self.sft_cfg.learning_rate)
        floor = float(self.sft_cfg.min_learning_rate)
        if step < warmup:
            return peak * float(step + 1) / float(warmup)
        progress = float(step + 1 - warmup) / float(max(1, total_steps - warmup))
        progress = min(1.0, max(0.0, progress))
        return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def train_epoch(
        self,
        batches: Sequence[SFTBatchInputs],
        global_step: int,
        total_steps: int,
    ) -> Tuple[int, Dict[str, float]]:
        self.system.train()
        accum = self._examples_per_update()
        self.optimizer.zero_grad()
        agg: Dict[str, float] = {}
        n_items = 0

        for idx, item in enumerate(batches):
            loss, stats = self.system.compute_sample_losses(item)
            in_update = min(accum, len(batches) - idx // accum * accum)
            (loss / in_update).backward()
            n_items += 1
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)

            if (idx + 1) % accum == 0 or (idx + 1) == len(batches):
                lr = self._lr_at_step(global_step, total_steps)
                self._set_lr(lr)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.system.parameters() if p.requires_grad],
                    max_norm=self.sft_cfg.grad_clip,
                )
                self.optimizer.step()
                self.optimizer.zero_grad()
                global_step += 1

        averaged = {k: round(v / max(1, n_items), 5) for k, v in agg.items()}
        return global_step, averaged

    @torch.no_grad()
    def evaluate(self, val_batches: Sequence[SFTBatchInputs]) -> Dict[str, float]:
        self.system.eval()
        agg: Dict[str, float] = {}
        for item in val_batches:
            _, stats = self.system.compute_sample_losses(item)
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        n = max(1, len(val_batches))
        return {k: round(v / n, 5) for k, v in agg.items()}

    def _examples_per_update(self) -> int:
        return max(1, int(self.sft_cfg.per_device_batch_size)) * max(1, int(self.sft_cfg.grad_accum_steps))

    def fit(
        self,
        train_batches: Sequence[SFTBatchInputs],
        val_batches: Optional[Sequence[SFTBatchInputs]] = None,
        checkpoint_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        epochs = max(1, int(self.sft_cfg.epochs))
        accum = self._examples_per_update()
        steps_per_epoch = max(1, math.ceil(len(train_batches) / accum))
        total_steps = epochs * steps_per_epoch

        best_val = float("inf")
        history: List[Dict[str, Any]] = []
        global_step = 0

        for ep in range(1, epochs + 1):
            global_step, train_stats = self.train_epoch(
                train_batches, global_step, total_steps
            )
            val_stats = self.evaluate(val_batches) if val_batches else dict(train_stats)
            val_loss = val_stats.get("loss_total", train_stats.get("loss_total", 0.0))
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                if checkpoint_dir is not None:
                    self.save_checkpoint(checkpoint_dir / "best_sft")
            history.append(
                {
                    "epoch": ep,
                    "train": train_stats,
                    "val": val_stats,
                    "best": improved,
                }
            )
            LOGGER.info(
                "SFT epoch %d/%d: train_loss=%.4f val_loss=%.4f%s",
                ep,
                epochs,
                train_stats.get("loss_total", 0.0),
                val_loss,
                " [best]" if improved else "",
            )

        return {"best_val_loss": best_val, "epochs": epochs, "history": history}

    def save_checkpoint(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.system.save_evidence_heads(directory)
        if self.system.backbone is not None and hasattr(self.system.backbone, "save_pretrained"):
            self.system.backbone.save_pretrained(str(directory / "lora_adapter"))
        return directory


__all__ = [
    "SFTBatchInputs",
    "MERRLSFTSystem",
    "TokenMaskedSFTTrainer",
]
