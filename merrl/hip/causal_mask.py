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
from ..schemas import HIP_LAYER_KEYS

NEG_INF = float("-inf")
_LAYER_MARKERS = [(f'"{key}"', i) for i, (key, _) in enumerate(HIP_LAYER_KEYS, 1)]
_LAYER_MARKERS.append(("<answer>", 6))


@dataclass
class SequenceTokenPartition:

    layout: EvidenceTokenLayout
    token_layers: List[int]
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
    patterns = [rf"\bAU\s*[LR]?{num}[LR]?\b"]
    if anat:
        patterns.append(re.escape(anat))
    intervals: List[Tuple[int, int]] = []
    for pat in patterns:
        for m in re.finditer(pat, response_text, flags=re.IGNORECASE):
            intervals.append(m.span())
    for match in re.finditer(rf'"au"\s*:\s*"?({num})\b', response_text, re.I):
        intervals.append(match.span(1))
    for arr in re.finditer(
        r'"(?:\w*_AUs(?:_active)?|activated|suppressed)"\s*:\s*\[([^\[\]{}]*)\]',
        response_text, re.I,
    ):
        for match in re.finditer(rf"\b{num}\b", arr[1]):
            intervals.append((arr.start(1) + match.start(), arr.start(1) + match.end()))
    return intervals


def _find_answer_emotion_char_span(response_text: str) -> Optional[Tuple[int, int]]:
    ans_pos = response_text.find("<answer>")
    if ans_pos == -1:
        return None
    search_from = ans_pos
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
    prefix_len = layout.prefix_length
    boundaries = []
    for marker, layer in _LAYER_MARKERS:
        pos = response_text.find(marker)
        if pos >= 0:
            boundaries.append((pos + len(marker), layer))
    text_len = max(1, len(response_text))

    if response_token_offsets is not None:
        offsets = list(response_token_offsets)
        if n_response_tokens is not None and len(offsets) != n_response_tokens:
            raise ValueError("Token offsets must match the completion length")
    else:
        n_resp = int(n_response_tokens if n_response_tokens is not None else max(6, len(response_text.split())))
        step = text_len / max(1, n_resp)
        offsets = [(int(round(i * step)), int(round((i + 1) * step))) for i in range(n_resp)]

    token_layers: List[int] = [0] * prefix_len
    layer_spans: Dict[int, List[int]] = {l: [] for l in range(7)}
    layer_spans[0] = list(range(prefix_len))

    assigned = 1
    for r_idx, (_, c_hi) in enumerate(offsets):
        abs_idx = prefix_len + r_idx
        for end, stage in boundaries:
            if c_hi >= end:
                assigned = max(assigned, stage)
        token_layers.append(assigned)
        layer_spans[assigned].append(abs_idx)

    cot_au_tokens: Dict[str, List[int]] = {}
    for au in ALL_19_AUS:
        char_ivs = _find_au_char_intervals(response_text, au)
        if not char_ivs:
            cot_au_tokens[au] = []
            continue
        matched_toks: List[int] = []
        for r_idx, (c_lo, c_hi) in enumerate(offsets):
            abs_idx = prefix_len + r_idx
            if token_layers[abs_idx] in (1, 2, 3, 4, 5):
                if any(c_lo < hi and c_hi > lo for lo, hi in char_ivs):
                    matched_toks.append(abs_idx)
        cot_au_tokens[au] = matched_toks

    emo_span = _find_answer_emotion_char_span(response_text)
    emo_tokens: List[int] = []
    if emo_span is not None:
        elo, ehi = emo_span
        for r_idx, (c_lo, c_hi) in enumerate(offsets):
            if c_lo < ehi and c_hi > elo:
                emo_tokens.append(prefix_len + r_idx)

    return SequenceTokenPartition(
        layout=layout,
        token_layers=token_layers,
        layer_spans=layer_spans,
        cot_au_tokens=cot_au_tokens,
        emotion_answer_tokens=emo_tokens,
    )


def partition_generated_tokens(
    layout: EvidenceTokenLayout,
    response_text: str,
    completion_ids: torch.Tensor,
    tokenizer: Any,
) -> SequenceTokenPartition:
    ids = completion_ids.reshape(-1).tolist()
    if tokenizer is None:
        return partition_sequence_tokens(layout, response_text, n_response_tokens=len(ids))
    offsets = []
    if callable(tokenizer):
        try:
            enc = tokenizer(response_text, add_special_tokens=False, return_offsets_mapping=True)
            if list(enc["input_ids"]) == ids:
                offsets = enc["offset_mapping"]
        except (TypeError, KeyError, ValueError, NotImplementedError):
            pass
    if len(offsets) != len(ids):
        offsets = []
        lo = 0
        for end in range(1, len(ids) + 1):
            prefix = tokenizer.decode(ids[:end], skip_special_tokens=False)
            hi = min(len(response_text), max(lo, len(prefix.rstrip("\ufffd"))))
            offsets.append((lo, hi))
            lo = hi
    return partition_sequence_tokens(layout, response_text, offsets, len(ids))


def build_token_causal_mask(
    partition: SequenceTokenPartition,
    motion_supported_aus: Set[str],
    activated_aus: Set[str],
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    t_total = partition.total_length
    stages = torch.tensor(partition.token_layers, device=device)
    visible = torch.zeros((7, t_total), dtype=torch.bool, device=device)
    for layer in range(7):
        visible[layer, partition.layout.visible_prefix_indices_for_layer(
            layer, motion_supported_aus, activated_aus
        )] = True
        if layer:
            visible[layer, partition.layer_spans[layer]] = True
        if layer >= 2:
            visible[layer, partition.layer_spans[layer - 1]] = True
    allowed = visible.index_select(0, stages).tril_()
    mask = torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, NEG_INF)

    return mask.unsqueeze(0).unsqueeze(0)


def select_intervention_target_au(
    au: str,
    intervention: str,
    maumg: MAUMGGuide,
    emotion: str,
    rng: Optional[np.random.Generator] = None,
) -> str:
    mode = (intervention or "token_mask").strip().lower()
    code = canonical_au_code(au) or au
    if mode in ("token_mask", "anchor_zeroing", "anchor_conditional_replacement"):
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
    raise ValueError(f"Unknown AU intervention: {intervention}")


def build_counterfactual_mask(
    partition: SequenceTokenPartition,
    au: str,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    mask_prefix_evidence: bool = True,
) -> torch.Tensor:
    t_total = partition.total_length
    m_cfi = torch.zeros((t_total, t_total), dtype=dtype, device=device)
    code = canonical_au_code(au) or au

    t_a: Set[int] = set()
    if mask_prefix_evidence:
        t_a.update(partition.layout.evidence_tokens_of_au(code))
    t_a.update(partition.cot_au_tokens.get(code, []))
    if not t_a:
        return m_cfi.unsqueeze(0).unsqueeze(0)

    rows = torch.tensor([i for i, layer in enumerate(partition.token_layers) if layer >= 3],
                        device=device, dtype=torch.long)
    m_cfi[rows[:, None], sorted(t_a)] = NEG_INF

    return m_cfi.unsqueeze(0).unsqueeze(0)


class IncrementalHIPMaskTracker:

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
        return max((layer for marker, layer in _LAYER_MARKERS if marker in text), default=1)

    def step_token(
        self,
        new_token_piece: str,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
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
    valid_pos = [int(p) for p in emotion_positions if 1 <= int(p) < input_ids.shape[1]]
    if not valid_pos:
        return logits.new_zeros(input_ids.shape[0], dtype=torch.float32)
    pred = logits[:, [p - 1 for p in valid_pos]].float()
    target = input_ids[:, valid_pos].to(logits.device)
    lp = F.log_softmax(pred, dim=-1).gather(-1, target.unsqueeze(-1))
    return lp.squeeze(-1).mean(dim=-1).exp()


def evaluate_counterfactual_drops(
    forward_logits_fn: Callable[..., torch.Tensor],
    input_ids: torch.Tensor,
    partition: SequenceTokenPartition,
    m_causal: torch.Tensor,
    path_aus: Sequence[str],
    maumg: Optional[MAUMGGuide] = None,
    emotion: str = "",
    intervention: str = "token_mask",
    inputs_embeds: Optional[torch.Tensor] = None,
    inactive_aus: Optional[Set[str]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    guide = maumg or MAUMGGuide()
    mode = (intervention or "token_mask").strip().lower()
    aus_list = list(dict.fromkeys(path_aus))

    if not partition.emotion_answer_tokens:
        zero = m_causal.new_zeros((1,), dtype=torch.float32)
        return zero, {au: zero for au in aus_list}

    is_replacement = mode == "anchor_conditional_replacement"
    if is_replacement and inputs_embeds is None:
        raise ValueError("Conditional replacement requires evidence embeddings")
    mask_list: List[torch.Tensor] = [m_causal]
    embed_list: List[torch.Tensor] = (
        [inputs_embeds] if inputs_embeds is not None else []
    )

    inactive_pool = sorted(
        (inactive_aus if inactive_aus is not None else set(ALL_19_AUS)) - set(aus_list)
    )
    for au in aus_list:
        target_au = select_intervention_target_au(au, mode, guide, emotion)
        m_cfi = build_counterfactual_mask(
            partition,
            target_au,
            device=m_causal.device,
            dtype=m_causal.dtype,
            mask_prefix_evidence=not is_replacement,
        )
        mask_list.append(m_causal + m_cfi)

        if inputs_embeds is not None:
            mod_emb = inputs_embeds.clone() if is_replacement else inputs_embeds
            if is_replacement:
                code = canonical_au_code(target_au) or target_au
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

    if inputs_embeds is not None:
        batched_masks = torch.cat(mask_list, dim=0)
        batched_ids = input_ids.expand(len(mask_list), -1)
        batched_embeds = torch.cat(embed_list) if is_replacement else inputs_embeds.expand(len(mask_list), -1, -1)
        logits = forward_logits_fn(batched_masks, batched_embeds)
        probs = _emotion_span_prob(logits, batched_ids, partition.emotion_answer_tokens)
    else:
        probs = torch.cat([
            _emotion_span_prob(forward_logits_fn(mask), input_ids, partition.emotion_answer_tokens)
            for mask in mask_list
        ])
    p_0 = probs[:1]
    return p_0, {au: F.relu(p_0 - probs[i:i+1]) for i, au in enumerate(aus_list, 1)}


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
    cfg = hip_cfg or HIPConfig()
    path_aus = list(dict.fromkeys(canonical_au_code(a) or a for a in path_aus))
    if not path_aus or emotion == "other":
        zero = s_auth_tensor.new_zeros((), dtype=torch.float32)
        return zero, dict.fromkeys(("loss_causal", "s_auth", "delta_max", "h_w_sq", "eta_p"), 0.0)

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
    delta_max = torch.stack([d.mean() for d in deltas.values()]).max().to(s_auth_tensor.device)
    supported = {canonical_au_code(a) or a for a in motion_supported_aus}
    eta_p_val = len(set(path_aus) - supported) / len(path_aus)

    hinge_auth = F.relu(float(cfg.tau_auth) - s_auth_tensor.float().mean())
    hinge_cfi = F.relu(float(cfg.tau_cfi) - delta_max.float())
    h_sq = (h_w_tensor.float().mean()) ** 2

    loss_causal = 0.25 * (hinge_auth + hinge_cfi + h_sq + eta_p_val)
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
    "partition_generated_tokens",
    "build_token_causal_mask",
    "select_intervention_target_au",
    "build_counterfactual_mask",
    "IncrementalHIPMaskTracker",
    "evaluate_counterfactual_drops",
    "compute_differentiable_causal_loss",
]
