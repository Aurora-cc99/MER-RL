"""Token-Level Causal Mask M_{causal} and Counterfactual Mask M^{(a)}_{cfi} (Algorithm 1).

Implements Section III-C2 (Eq. 4), Section III-C4 (Eq. 6), Section III-D (Eq. 11),
and Supplementary Appendix A.4 (Eq. A.11, Algorithm 1, and Table A.3 controls):

  1. M_{causal}[t, t'] = 0 if t' <= t and t' in N(t) = X_{ell(t)} U Y_{ell(t)-1} U Y_{ell(t)},
                         -inf otherwise (Eq. 4), applied during BOTH training and inference.
  2. M^{(a)}_{cfi}[t, t'] = -inf if ell(t) >= 3 and t' in T(a) = {iota(a)} U I_{dyn}(a) U I_{CoT}(a),
                            0 otherwise (Eq. A.11).
  3. Algorithm 1 differentiable causal-consistency loss:
       L_{causal} = (1/4) ( [tau_{auth} - S_{auth}]_+ + [tau_{cfi} - Delta^max_P]_+ + h(W)^2 + eta_P ).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import HIPConfig
from ..evidence.projectors import EvidenceTokenLayout
from ..knowledge.au_anatomy import ALL_19_AUS, AU_ANATOMY, canonical_au_code
from ..knowledge.maumg import MAUMGGuide
from ..schemas import locate_response_layer_char_spans

NEG_INF = -1e4  # Safe additive attention mask value compatible with bf16/fp16/fp32


@dataclass
class SequenceTokenPartition:
    """Token-level HIP layer assignments ell(t) in {0..6} and AU token spans."""

    layout: EvidenceTokenLayout
    token_layers: List[int]  # length T_total; values in 0..6
    layer_spans: Dict[int, List[int]] = field(default_factory=dict)
    cot_au_tokens: Dict[str, List[int]] = field(default_factory=dict)
    emotion_answer_tokens: List[int] = field(default_factory=list)

    @property
    def total_length(self) -> int:
        return len(self.token_layers)


def _find_au_char_intervals(response_text: str, au: str) -> List[Tuple[int, int]]:
    code = canonical_au_code(au) or au
    num = code[2:]
    anat = AU_ANATOMY.get(code, "")
    patterns = [
        rf"\b{code}[LR]?\b",
        rf'"au"\s*:\s*{num}\b',
        rf'"AU"\s*:\s*{num}\b',
    ]
    if anat:
        patterns.append(re.escape(anat))
    intervals: List[Tuple[int, int]] = []
    for pat in patterns:
        for m in re.finditer(pat, response_text, flags=re.IGNORECASE):
            intervals.append(m.span())
    return intervals


def _find_answer_emotion_char_span(response_text: str) -> Optional[Tuple[int, int]]:
    ans_pos = response_text.find("<answer>")
    search_from = ans_pos if ans_pos != -1 else 0
    sub = response_text[search_from:]
    m = re.search(r'"emotion"\s*:\s*"([a-zA-Z_]+)"', sub)
    if m:
        return (search_from + m.start(1), search_from + m.end(1))
    return None


def partition_sequence_tokens(
    layout: EvidenceTokenLayout,
    response_text: str,
    response_token_offsets: Optional[Sequence[Tuple[int, int]]] = None,
    n_response_tokens: Optional[int] = None,
) -> SequenceTokenPartition:
    """Assign each token in [prefix (ell=0) + response (ell in 1..6)] its layer and AU spans."""
    prefix_len = layout.prefix_length
    char_spans = locate_response_layer_char_spans(response_text)
    text_len = max(1, len(response_text))

    if response_token_offsets is not None:
        offsets = list(response_token_offsets)
    else:
        n_resp = int(n_response_tokens if n_response_tokens is not None else max(6, len(response_text.split())))
        step = text_len / max(1, n_resp)
        offsets = [(int(round(i * step)), int(round((i + 1) * step))) for i in range(n_resp)]

    token_layers: List[int] = [0] * prefix_len
    layer_spans: Dict[int, List[int]] = {l: [] for l in range(7)}
    layer_spans[0] = list(range(prefix_len))

    for r_idx, (c_lo, c_hi) in enumerate(offsets):
        abs_idx = prefix_len + r_idx
        mid = 0.5 * (c_lo + c_hi)
        assigned = 6
        for layer_id in (1, 2, 3, 4, 5, 6):
            span = char_spans.get(layer_id)
            if span and span[0] <= mid < span[1]:
                assigned = layer_id
                break
        token_layers.append(assigned)
        layer_spans[assigned].append(abs_idx)

    # Identify I_{CoT}(a) inside response tokens for each AU
    cot_au_tokens: Dict[str, List[int]] = {}
    for au in ALL_19_AUS:
        char_ivs = _find_au_char_intervals(response_text, au)
        if not char_ivs:
            cot_au_tokens[au] = []
            continue
        matched_toks: List[int] = []
        for r_idx, (c_lo, c_hi) in enumerate(offsets):
            abs_idx = prefix_len + r_idx
            # Only response tokens inside <think> (layers 1..5) belong to I_{CoT}(a)
            if token_layers[abs_idx] in (1, 2, 3, 4, 5):
                if any(c_lo < hi and c_hi > lo for lo, hi in char_ivs):
                    matched_toks.append(abs_idx)
        cot_au_tokens[au] = matched_toks

    # Identify emotion token span inside <answer> for p_theta(e_hat | M) (Eq. 6)
    emo_span = _find_answer_emotion_char_span(response_text)
    emo_tokens: List[int] = []
    if emo_span is not None:
        elo, ehi = emo_span
        for r_idx, (c_lo, c_hi) in enumerate(offsets):
            if c_lo < ehi and c_hi > elo:
                emo_tokens.append(prefix_len + r_idx)
    if not emo_tokens and layer_spans[6]:
        emo_tokens = list(layer_spans[6][:2])

    return SequenceTokenPartition(
        layout=layout,
        token_layers=token_layers,
        layer_spans=layer_spans,
        cot_au_tokens=cot_au_tokens,
        emotion_answer_tokens=emo_tokens,
    )


def build_token_causal_mask(
    partition: SequenceTokenPartition,
    motion_supported_aus: Set[str],
    activated_aus: Set[str],
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build additive 4D attention mask M_{causal} [1, 1, T, T] implementing Eq. (4).

    M_{causal}[t, t'] = 0      if t' <= t and t' in X_{ell(t)} U Y_{ell(t)-1} U Y_{ell(t)},
                        -1e4   otherwise.
    """
    t_total = partition.total_length
    mask = torch.full((t_total, t_total), NEG_INF, dtype=dtype, device=device)

    visible_prefix_by_layer: Dict[int, Set[int]] = {
        l: set(
            partition.layout.visible_prefix_indices_for_layer(
                l, motion_supported_aus, activated_aus
            )
        )
        for l in range(7)
    }
    response_by_layer: Dict[int, Set[int]] = {
        l: set(partition.layer_spans.get(l, [])) for l in range(1, 7)
    }

    for t in range(t_total):
        ell = partition.token_layers[t]
        allowed: Set[int] = set(visible_prefix_by_layer[ell])
        if ell >= 1:
            allowed.update(response_by_layer[ell])
        if ell >= 2:
            allowed.update(response_by_layer[ell - 1])
        # Always allow self-attention on token t itself so softmax row is never all -inf
        allowed.add(t)
        valid_ancestors = [tp for tp in allowed if tp <= t]
        mask[t, valid_ancestors] = 0.0

    return mask.unsqueeze(0).unsqueeze(0)


def select_intervention_target_au(
    au: str,
    intervention: str,
    maumg: MAUMGGuide,
    emotion: str,
    rng: Optional[np.random.Generator] = None,
) -> str:
    """Select target AU under Table A.3 counterfactual control modes."""
    mode = (intervention or "anchor_zeroing").strip().lower()
    code = canonical_au_code(au) or au
    if mode in ("anchor_zeroing", "anchor_conditional_replacement"):
        return code
    all_list = list(ALL_19_AUS)
    idx = all_list.index(code) if code in all_list else 0
    if mode == "adjacent_au_zeroing":
        return all_list[(idx + 1) % len(all_list)]
    if mode == "random_au_zeroing":
        gen = rng or np.random.default_rng(20260824)
        pool = [a for a in all_list if a != code]
        return str(gen.choice(pool))
    if mode in ("noise_ctx_au_zeroing", "noise_contextual_au_zeroing"):
        _, ctx, noise = maumg.partition(emotion)
        pool = sorted(noise | ctx) or all_list
        return pool[idx % len(pool)]
    return code


def build_counterfactual_mask(
    partition: SequenceTokenPartition,
    au: str,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    mask_prefix_evidence: bool = True,
) -> torch.Tensor:
    """Build additive 4D counterfactual mask M^{(a)}_{cfi} [1, 1, T, T] (Eq. A.11).

    Blocks all tokens with ell(t) >= 3 (C, CF&MHV, MC, Answer) from attending to
    T(a) = {iota(a)} U I_{dyn}(a) U I_{CoT}(a). When `mask_prefix_evidence=False`
    (used by Table A.3 `anchor_conditional_replacement`), prefix evidence tokens remain
    unmasked because their embeddings are replaced in-distribution while I_{CoT}(a) is masked.
    """
    t_total = partition.total_length
    m_cfi = torch.zeros((t_total, t_total), dtype=dtype, device=device)
    code = canonical_au_code(au) or au

    t_a: Set[int] = set()
    if mask_prefix_evidence:
        t_a.update(partition.layout.evidence_tokens_of_au(code))
    t_a.update(partition.cot_au_tokens.get(code, []))
    if not t_a:
        return m_cfi.unsqueeze(0).unsqueeze(0)

    target_cols = sorted(t_a)
    for t in range(t_total):
        if partition.token_layers[t] >= 3:
            cols = [c for c in target_cols if c < t]
            if cols:
                m_cfi[t, cols] = NEG_INF

    return m_cfi.unsqueeze(0).unsqueeze(0)


class IncrementalHIPMaskTracker:
    """Tracks generated text online during autoregressive decoding to enforce M_{causal} (Eq. 4)."""

    def __init__(
        self,
        layout: EvidenceTokenLayout,
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
    ) -> None:
        self.layout = layout
        self.motion_supported_aus = set(motion_supported_aus)
        self.activated_aus = set(activated_aus)
        self.generated_text = ""
        self.token_layers: List[int] = [0] * layout.prefix_length

    def current_layer_from_text(self, text: str) -> int:
        if "<answer>" in text:
            return 6
        if '"meta_cognition"' in text:
            return 5
        if '"counterfactual"' in text:
            return 4
        if '"causal"' in text:
            return 3
        if '"mapping"' in text:
            return 2
        return 1

    def step_token(
        self,
        new_token_piece: str,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Advance by one generated token and return its 1D causal attention row [1, 1, 1, T_cur]."""
        self.generated_text += new_token_piece
        cur_layer = self.current_layer_from_text(self.generated_text)
        self.token_layers.append(cur_layer)

        t_cur = len(self.token_layers)
        row = torch.full((t_cur,), NEG_INF, dtype=dtype, device=device)
        vis_prefix = self.layout.visible_prefix_indices_for_layer(
            cur_layer, self.motion_supported_aus, self.activated_aus
        )
        row[vis_prefix] = 0.0
        for pos in range(self.layout.prefix_length, t_cur):
            if self.token_layers[pos] in (cur_layer, max(1, cur_layer - 1)):
                row[pos] = 0.0
        row[t_cur - 1] = 0.0
        return row.view(1, 1, 1, t_cur)


def _emotion_span_prob(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    emotion_positions: Sequence[int],
) -> torch.Tensor:
    """Compute length-normalized probability p_theta(e_hat | M) over emotion token positions (Eq. 6)."""
    valid_pos = [int(p) for p in emotion_positions if 1 <= int(p) < input_ids.shape[1]]
    if not valid_pos:
        valid_pos = [max(1, input_ids.shape[1] - 1)]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lps: List[torch.Tensor] = []
    for pos in valid_pos:
        target_tok = input_ids[:, pos]  # predicted by position pos - 1
        lp = log_probs[:, pos - 1, :].gather(-1, target_tok.unsqueeze(-1)).squeeze(-1)
        token_lps.append(lp)
    mean_lp = torch.stack(token_lps, dim=-1).mean(dim=-1)
    return torch.exp(mean_lp)


def evaluate_counterfactual_drops(
    forward_logits_fn: Callable[..., torch.Tensor],
    input_ids: torch.Tensor,
    partition: SequenceTokenPartition,
    m_causal: torch.Tensor,
    path_aus: Sequence[str],
    maumg: Optional[MAUMGGuide] = None,
    emotion: str = "",
    intervention: str = "anchor_zeroing",
    inputs_embeds: Optional[torch.Tensor] = None,
    inactive_aus: Optional[Set[str]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Evaluate p_0 and counterfactual drops Delta_a = [p_0 - p_{-a}]_+ for all path AUs (Eq. 6).

    When `inputs_embeds` [1, T, d] is provided and `forward_logits_fn` accepts
    `(embeds_batch, mask_batch)`, evaluates p_0 and ALL |A_P| counterfactual masks in a
    SINGLE batched forward pass `[1 + |A_P|, T, d]` (Supplementary Appendix A.4 line 272).
    """
    guide = maumg or MAUMGGuide()
    mode = (intervention or "anchor_zeroing").strip().lower()
    aus_list = list(path_aus)

    if not aus_list:
        if inputs_embeds is not None:
            try:
                logits_base = forward_logits_fn(m_causal, inputs_embeds)
            except TypeError:
                logits_base = forward_logits_fn(m_causal)
        else:
            logits_base = forward_logits_fn(m_causal)
        p_0 = _emotion_span_prob(logits_base, input_ids, partition.emotion_answer_tokens)
        return p_0, {}

    is_replacement = mode == "anchor_conditional_replacement"
    mask_list: List[torch.Tensor] = [m_causal]
    embed_list: List[torch.Tensor] = (
        [inputs_embeds] if inputs_embeds is not None else []
    )

    # Pre-compute in-distribution inactive baseline embeddings for anchor_conditional_replacement
    inactive_pool = sorted(
        (inactive_aus if inactive_aus else set(ALL_19_AUS)) - set(aus_list)
    )
    for au in aus_list:
        target_au = select_intervention_target_au(au, mode, guide, emotion)
        m_cfi = build_counterfactual_mask(
            partition,
            target_au,
            device=m_causal.device,
            dtype=m_causal.dtype,
            mask_prefix_evidence=(not is_replacement or inputs_embeds is None),
        )
        mask_list.append((m_causal + m_cfi).clamp(min=NEG_INF))

        if inputs_embeds is not None:
            mod_emb = inputs_embeds.clone()
            if is_replacement:
                code = canonical_au_code(target_au) or target_au
                # Replace static & dynamic prefix tokens with fold/sample inactive conditional mean
                static_idx = partition.layout.static_index_by_au.get(code)
                if static_idx is not None and inactive_pool:
                    ref_s_indices = [
                        partition.layout.static_index_by_au[ia]
                        for ia in inactive_pool
                        if ia in partition.layout.static_index_by_au
                    ]
                    if ref_s_indices:
                        mod_emb[:, static_idx, :] = inputs_embeds[:, ref_s_indices, :].mean(dim=1)
                dyn_indices = partition.layout.dynamic_indices_by_au.get(code, [])
                if dyn_indices:
                    dyn_lo = partition.layout.n_static
                    dyn_hi = dyn_lo + partition.layout.n_dynamic
                    all_dyn_mean = inputs_embeds[:, dyn_lo:dyn_hi, :].mean(dim=1, keepdim=True)
                    mod_emb[:, dyn_indices, :] = all_dyn_mean.expand(-1, len(dyn_indices), -1)
            embed_list.append(mod_emb)

    batched_masks = torch.cat(mask_list, dim=0)  # [1 + |A_P|, 1, T, T]
    batched_ids = input_ids.expand(len(mask_list), -1)

    if inputs_embeds is not None:
        batched_embeds = torch.cat(embed_list, dim=0)  # [1 + |A_P|, T, d]
        try:
            batched_logits = forward_logits_fn(batched_masks, batched_embeds)
            all_probs = _emotion_span_prob(
                batched_logits, batched_ids, partition.emotion_answer_tokens
            )
            p_0 = all_probs[0:1]
            deltas = {
                au: F.relu(p_0 - all_probs[idx + 1 : idx + 2])
                for idx, au in enumerate(aus_list)
            }
            return p_0, deltas
        except TypeError:
            pass

    # Fallback sequential evaluation when custom single-sample callback is provided
    logits_base = forward_logits_fn(mask_list[0])
    p_0 = _emotion_span_prob(logits_base, input_ids, partition.emotion_answer_tokens)
    deltas = {}
    for idx, au in enumerate(aus_list):
        logits_cf = forward_logits_fn(mask_list[idx + 1])
        p_cf = _emotion_span_prob(logits_cf, input_ids, partition.emotion_answer_tokens)
        deltas[au] = F.relu(p_0 - p_cf)
    return p_0, deltas


def compute_differentiable_causal_loss(
    forward_logits_fn: Callable[..., torch.Tensor],
    input_ids: torch.Tensor,
    partition: SequenceTokenPartition,
    m_causal: torch.Tensor,
    path_aus: Sequence[str],
    motion_supported_aus: Set[str],
    s_auth_tensor: torch.Tensor,
    h_w_tensor: torch.Tensor,
    hip_cfg: Optional[HIPConfig] = None,
    maumg: Optional[MAUMGGuide] = None,
    emotion: str = "",
    inputs_embeds: Optional[torch.Tensor] = None,
    inactive_aus: Optional[Set[str]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Algorithm 1 (Supplementary Appendix A.4) & Main Eq. (11):

    L_{causal} = (1/4) * ( [tau_{auth} - S_{auth}]_+ + [tau_{cfi} - Delta^max_P]_+ + h(W)^2 + eta_P ).
    """
    cfg = hip_cfg or HIPConfig()

    _, deltas = evaluate_counterfactual_drops(
        forward_logits_fn=forward_logits_fn,
        input_ids=input_ids,
        partition=partition,
        m_causal=m_causal,
        path_aus=path_aus,
        maumg=maumg,
        emotion=emotion,
        intervention=cfg.cfi_intervention,
        inputs_embeds=inputs_embeds,
        inactive_aus=inactive_aus,
    )
    if deltas:
        delta_stack = torch.stack([d.mean() for d in deltas.values()])
        delta_max = delta_stack.max()
    else:
        delta_max = torch.zeros((), device=m_causal.device, dtype=torch.float32)

    if path_aus:
        outside = len([a for a in path_aus if (canonical_au_code(a) or a) not in motion_supported_aus])
        eta_p_val = float(outside) / float(len(path_aus))
    else:
        eta_p_val = 0.0
    eta_p = torch.tensor(eta_p_val, device=m_causal.device, dtype=torch.float32)

    hinge_auth = F.relu(float(cfg.tau_auth) - s_auth_tensor.float().mean())
    hinge_cfi = F.relu(float(cfg.tau_cfi) - delta_max.float())
    h_sq = (h_w_tensor.float().mean()) ** 2

    loss_causal = 0.25 * (hinge_auth + hinge_cfi + h_sq + eta_p)
    stats = {
        "loss_causal": float(loss_causal.detach().item()),
        "s_auth": float(s_auth_tensor.detach().mean().item()),
        "delta_max": float(delta_max.detach().item()),
        "h_w_sq": float(h_sq.detach().item()),
        "eta_p": eta_p_val,
    }
    return loss_causal, stats


__all__ = [
    "NEG_INF",
    "SequenceTokenPartition",
    "partition_sequence_tokens",
    "build_token_causal_mask",
    "select_intervention_target_au",
    "build_counterfactual_mask",
    "IncrementalHIPMaskTracker",
    "evaluate_counterfactual_drops",
    "compute_differentiable_causal_loss",
]
