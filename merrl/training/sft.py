"""Token-Masked Supervised Fine-Tuning (SFT) & Autoregressive Masked Decoding for MER-RL.

Implements Section III-D (Eqs. 9-11), Supplementary Appendix A.4 (Algorithm 1),
and Supplementary Table B.3:
  - Freezes the MLLM backbone and trains Expert-Graph, Expert-Description, multimodal
    prefix projectors, DAG projections (U_Q, U_K), auxiliary heads, and rank-64 LoRA
    adapters (q/k/v/o and gate/up/down) under the token-level causal mask M_{causal}.
  - Supports universal 4D additive float mask injection across HuggingFace CausalLM and
    Vision2Seq / ImageTextToText VLM backbones (Qwen, Gemma, LLaVA, InternVL).
  - Implements Algorithm 1 Phase 1 (stop-gradient path & MHV selection on detached W)
    and Phase 2 (exact differentiable S_auth smooth in W and kappa^f + single batched
    counterfactual forward pass [1 + |A_P|, T, d]).
  - Provides token-masked autoregressive decoding (`generate_with_token_causal_mask`)
    enforcing Eq. (4) during both inference and RPGPO rollout sampling.
"""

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
    IncrementalHIPMaskTracker,
    SequenceTokenPartition,
    build_token_causal_mask,
    compute_differentiable_causal_loss,
)
from ..hip.layers import HIPReasoner, SampleAdaptedDAG
from ..knowledge.au_anatomy import ALL_19_AUS
from ..knowledge.maumg import MAUMGGuide

LOGGER = logging.getLogger(__name__)


@contextmanager
def _inject_4d_self_attention_mask(
    backbone: nn.Module,
    mask_4d: torch.Tensor,
) -> Iterator[None]:
    """Inject additive 4D float attention mask [B, 1, T, T] into decoder self-attention layers.

    Guarantees that VLM outer wrappers expecting 2D padding masks at the top level
    still receive exact 4D token-level causal/counterfactual masks inside every
    decoder self-attention module.
    """
    handles: List[Any] = []

    def _pre_hook(_module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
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
            return args, new_kwargs
        return None

    for name, mod in backbone.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("self_attn", "attn") and "vision" not in name.lower() and "visual" not in name.lower():
            try:
                handles.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
            except TypeError:
                pass
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@dataclass
class SFTBatchInputs:
    """Prepared multimodal mini-batch item for Token-Masked SFT."""

    input_ids: torch.Tensor              # [1, T_inst + T_resp]
    response_labels: torch.Tensor        # [1, T_prefix + T_resp], -100 on prefix tokens
    partition: SequenceTokenPartition
    motion_supported_aus: Set[str]
    activated_aus: Set[str]
    path_aus: List[str]
    target_au: torch.Tensor              # [1, 12] or [1, 19]
    target_coarse: torch.Tensor          # [1]
    target_fine: torch.Tensor            # [1]
    fine_emotion_name: str
    flow_descriptors: torch.Tensor       # [1, 58, 8]
    w_prior: torch.Tensor                # [|V|, |V|]
    active_au_indices: List[int]         # indices into 19-AU static tokens
    au_crops: Optional[torch.Tensor] = None         # [1, K_f, 19, 3, H, W]
    region_features: Optional[torch.Tensor] = None  # [1, K_f, 19, F]
    s_auth_scalar: float = 0.75


class MERRLSFTSystem(nn.Module):
    """Unified trainable module bundling Evidence Engine, Projectors, DAG, and LoRA MLLM."""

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
        # Lightweight standalone causal transformer when running CPU unit tests / --dry-run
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
        """Run Expert-Graph + Expert-Description + DualChannelProjector -> [B, 77, d]."""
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
        """Run MLLM forward pass under additive 4D token-level mask [B, 1, T, T].

        Returns `logits` [B, T, V] by default, or `(logits, last_hidden_state [B, T, d])`
        when `return_hidden_states=True`.
        """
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
            except (ValueError, RuntimeError, TypeError, IndexError):
                # Outer VLM wrapper requires 2D [B, T] padding mask; inject 4D mask into self-attn hooks
                pad_2d = torch.ones(
                    inputs_embeds.shape[:2],
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
                with _inject_4d_self_attention_mask(self.backbone, mask_cast):
                    try:
                        out = self.backbone(
                            inputs_embeds=inputs_embeds,
                            attention_mask=pad_2d,
                            use_cache=False,
                            **extra_kw,
                        )
                    except TypeError:
                        out = self.backbone(
                            inputs_embeds=inputs_embeds,
                            attention_mask=pad_2d,
                            use_cache=False,
                        )
            if not return_hidden_states:
                return out.logits
            hidden_tuple = getattr(out, "hidden_states", None)
            last_h = hidden_tuple[-1] if hidden_tuple else inputs_embeds
            return out.logits, last_h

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
        """Compute L_{LM} = -(1/|B|) sum_{n} (1/L_n) sum_{t=1}^{L_n} log pi_theta(y_{n,t}) (Eq. 9)."""
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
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
    ) -> torch.Tensor:
        """Evaluate token-by-token log pi_theta(y_t | y_{<t}, X; M_{causal}) [L_resp] (Eqs. 18 & 20)."""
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
                torch.full((t_len, t_len), -1e4, device=device), diagonal=1
            ).view(1, 1, t_len, t_len)

        logits = self.forward_mllm_with_mask(full_embeds, m_causal)
        prefix_len = evidence_tokens.shape[1] + prompt_ids.shape[1]
        resp_len = completion_ids.shape[1]
        # Token at full_embeds[:, prefix_len + k] is predicted by logits[:, prefix_len + k - 1]
        pred_logits = logits[0, prefix_len - 1 : prefix_len + resp_len - 1, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        gathered = log_probs.gather(-1, completion_ids[0].unsqueeze(-1)).squeeze(-1)
        return gathered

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
        """Autoregressively sample a response under online token-level causal mask M_{causal} (Eq. 4).

        Returns:
            (decoded_text, completion_ids [1, L], response_layer_spans [L], token_logprobs [L])
        """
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

        # Initialize prefix-to-prefix causal mask [1, 1, P, P]
        cur_mask = torch.triu(
            torch.full((prefix_total, prefix_total), -1e4, device=device, dtype=torch.float32),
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
            log_probs = F.log_softmax(next_logits, dim=-1)

            if temperature > 1e-4:
                scaled = next_logits / float(temperature)
                probs = torch.softmax(scaled, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_tok = int(torch.argmax(next_logits).item())

            tok_lp = float(log_probs[next_tok].item())
            piece = (
                tokenizer.decode([next_tok], skip_special_tokens=False)
                if tokenizer is not None and hasattr(tokenizer, "decode")
                else f" tok{next_tok}"
            )
            new_row = tracker.step_token(piece, device=device, dtype=torch.float32)  # [1, 1, 1, T+1]

            gen_ids.append(next_tok)
            gen_lps.append(tok_lp)
            gen_layers.append(tracker.token_layers[-1])

            # Expand cur_mask from [1, 1, T, T] to [1, 1, T+1, T+1]
            t_prev = cur_mask.shape[-1]
            right_col = torch.full((1, 1, t_prev, 1), -1e4, device=device, dtype=torch.float32)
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
            tokenizer.decode(gen_ids, skip_special_tokens=True)
            if tokenizer is not None and hasattr(tokenizer, "decode")
            else tracker.generated_text
        )
        return decoded, comp_ids, gen_layers, lp_tensor

    def compute_sample_losses(
        self,
        item: SFTBatchInputs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Evaluate L_{total} = L_{LM} + L_{AU} + L_{emo} + lambda_{struct}(L_{flow} + L_{causal})."""
        sft_cfg: SFTConfig = self.config.sft
        device = item.flow_descriptors.device

        # 1. Dual-channel evidence encoding
        evidence_tokens, graph_out, p_static, flow_preds = self.encode_evidence_prefix(
            flow_descriptors=item.flow_descriptors,
            au_crops=item.au_crops,
            region_features=item.region_features,
        )

        # 2. Concatenate [static_19, dynamic_58, instruction_embeds, response_embeds]
        text_embeds = self.embed_text_tokens(item.input_ids)
        full_embeds = torch.cat([evidence_tokens.to(text_embeds.dtype), text_embeds], dim=1)

        prefix_pad_ids = torch.zeros(
            (1, evidence_tokens.shape[1]), dtype=torch.long, device=device
        )
        full_token_ids = torch.cat([prefix_pad_ids, item.input_ids], dim=1)

        # 3. Token-level causal mask M_{causal} (Eq. 4)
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
                torch.full((t_len, t_len), -1e4, device=device), diagonal=1
            ).view(1, 1, t_len, t_len)

        logits, masked_hidden = self.forward_mllm_with_mask(
            full_embeds, m_causal, return_hidden_states=True
        )

        # 4. Component losses with ablation switches (Fig. 5a-e)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        loss_lm = (
            self.compute_length_normalized_lm_loss(logits, item.response_labels)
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

        # 5. Algorithm 1: Phase 1 stop-gradient selection + Phase 2 differentiable S_auth & batched CFI
        if sft_cfg.enable_causal_loss and item.active_au_indices:
            active_au_names = [ALL_19_AUS[i] for i in item.active_au_indices]
            # Masked hidden states f_u for each AU node (fusing static token iota(u) and dynamic
            # ROI tokens I_{dyn}(u) under M_{causal}) + emotion node f_{e_route} (Eq. 5)
            au_node_list: List[torch.Tensor] = []
            for a_idx, au_name in zip(item.active_au_indices, active_au_names):
                h_static_u = masked_hidden[0, a_idx, :]
                dyn_cols = item.partition.layout.dynamic_indices_by_au.get(au_name, [])
                if dyn_cols:
                    h_dyn_u = masked_hidden[0, dyn_cols, :].mean(dim=0)
                    f_u = 0.5 * (h_static_u + h_dyn_u)
                else:
                    f_u = h_static_u
                au_node_list.append(f_u)
            au_node_states = torch.stack(au_node_list, dim=0)  # [|A_hat|, d]

            emo_cols = [
                c for c in item.partition.emotion_answer_tokens if c < masked_hidden.shape[1]
            ]
            if emo_cols:
                emo_node_state = masked_hidden[0, emo_cols, :].mean(dim=0, keepdim=True)
            else:
                emo_node_state = au_node_states.mean(dim=0, keepdim=True)
            node_states = torch.cat([au_node_states, emo_node_state], dim=0)
            w_adapted, h_w = self.dag_adapter(node_states, item.w_prior)

            # Algorithm 1 Phase 1: discrete path selection under stop-gradient
            with torch.no_grad():
                w_np = w_adapted.detach().cpu().float().numpy()
                selected_path = self._hip_reasoner._select_best_causal_path(
                    active_au_names, item.fine_emotion_name, w_np
                )
                effective_path = selected_path if selected_path else list(item.path_aus)

            # Algorithm 1 Phase 2: smooth S_auth in W and kappa^f (Eq. A.9)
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
            "loss_total": float(total.detach().item()),
            "loss_lm": float(loss_lm.detach().item()),
            "loss_au": float(loss_au.detach().item()),
            "loss_emo": float(loss_emo.detach().item()),
            "loss_flow": float(loss_flow.detach().item()),
            **aux_stats,
            **causal_stats,
        }
        return total, metrics

    def load_evidence_heads(self, checkpoint_dir: Path | str) -> None:
        """Restore trained Expert-Graph, Expert-Description, Projectors, and DAG heads."""
        pt_file = Path(checkpoint_dir) / "evidence_and_hip_heads.pt"
        if not pt_file.is_file():
            raise FileNotFoundError(f"Evidence heads checkpoint not found: {pt_file}")
        state = torch.load(str(pt_file), map_location="cpu")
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
    """Trains MERRLSFTSystem with cosine LR schedule, warmup, and lowest-val-loss checkpointing."""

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
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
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
        accum = max(1, int(self.sft_cfg.grad_accum_steps))
        self.optimizer.zero_grad()
        agg: Dict[str, float] = {}
        n_items = 0

        for idx, item in enumerate(batches):
            loss, stats = self.system.compute_sample_losses(item)
            (loss / float(accum)).backward()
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

    def fit(
        self,
        train_batches: Sequence[SFTBatchInputs],
        val_batches: Optional[Sequence[SFTBatchInputs]] = None,
        checkpoint_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        epochs = max(1, int(self.sft_cfg.epochs))
        accum = max(1, int(self.sft_cfg.grad_accum_steps))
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
        torch.save(
            {
                "expert_graph": self.system.expert_graph.state_dict(),
                "expert_desc": self.system.expert_desc.state_dict(),
                "projector": self.system.projector.state_dict(),
                "dag_adapter": self.system.dag_adapter.state_dict(),
                **(
                    {
                        "tiny_embed": self.system._tiny_embed.state_dict(),
                        "tiny_attn": self.system._tiny_attn.state_dict(),
                        "tiny_vocab_head": self.system._tiny_vocab_head.state_dict(),
                    }
                    if self.system.backbone is None
                    and self.system._tiny_embed is not None
                    and self.system._tiny_attn is not None
                    and self.system._tiny_vocab_head is not None
                    else {}
                ),
            },
            directory / "evidence_and_hip_heads.pt",
        )
        if self.system.backbone is not None and hasattr(self.system.backbone, "save_pretrained"):
            self.system.backbone.save_pretrained(str(directory / "lora_adapter"))
        return directory


__all__ = [
    "SFTBatchInputs",
    "MERRLSFTSystem",
    "TokenMaskedSFTTrainer",
]
