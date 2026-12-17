from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

import torch
import torch.nn as nn

from ..knowledge.au_anatomy import ALL_19_AUS, N_ROI, canonical_au_code, linked_rois_of


@dataclass
class EvidenceTokenLayout:

    n_static: int = len(ALL_19_AUS)
    n_dynamic: int = 2 * N_ROI
    n_instruction: int = 0
    static_index_by_au: Dict[str, int] = field(default_factory=dict)
    dynamic_indices_by_au: Dict[str, List[int]] = field(default_factory=dict)

    @property
    def prefix_length(self) -> int:
        return self.n_static + self.n_dynamic + self.n_instruction

    @property
    def instruction_range(self) -> Tuple[int, int]:
        start = self.n_static + self.n_dynamic
        return start, start + self.n_instruction

    @classmethod
    def build(cls, n_instruction_tokens: int) -> "EvidenceTokenLayout":
        static_map = {au: idx for idx, au in enumerate(ALL_19_AUS)}
        offset_dyn = len(ALL_19_AUS)
        dyn_map: Dict[str, List[int]] = {}
        for au in ALL_19_AUS:
            rois = linked_rois_of(au, include_secondary=True)
            indices: List[int] = []
            for phase_idx in (0, 1):
                for roi in rois:
                    tok_pos = offset_dyn + phase_idx * N_ROI + (roi - 1)
                    indices.append(tok_pos)
            dyn_map[au] = sorted(set(indices))
        return cls(
            n_static=len(ALL_19_AUS),
            n_dynamic=2 * N_ROI,
            n_instruction=max(0, int(n_instruction_tokens)),
            static_index_by_au=static_map,
            dynamic_indices_by_au=dyn_map,
        )

    def evidence_tokens_of_au(self, au: str) -> List[int]:
        code = canonical_au_code(au) or au
        out: List[int] = []
        if code in self.static_index_by_au:
            out.append(self.static_index_by_au[code])
        out.extend(self.dynamic_indices_by_au.get(code, []))
        return sorted(set(out))

    def visible_prefix_indices_for_layer(
        self,
        layer_id: int,
        motion_supported_aus: Set[str],
        activated_aus: Set[str],
    ) -> List[int]:
        inst_lo, inst_hi = self.instruction_range
        inst_indices = list(range(inst_lo, inst_hi))

        if layer_id <= 1:
            return list(range(self.prefix_length))

        allowed_aus = (
            {canonical_au_code(a) or a for a in motion_supported_aus}
            if layer_id == 2
            else {canonical_au_code(a) or a for a in activated_aus}
        )
        allowed_evidence: Set[int] = set()
        for au in allowed_aus:
            allowed_evidence.update(self.evidence_tokens_of_au(au))
        return sorted(allowed_evidence) + inst_indices


class DualChannelProjector(nn.Module):

    def __init__(
        self,
        static_dim: int = 256,
        dynamic_dim: int = 128,
        llm_hidden_dim: int = 4096,
    ) -> None:
        super().__init__()
        self.llm_hidden_dim = int(llm_hidden_dim)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
            nn.LayerNorm(llm_hidden_dim),
        )
        self.dynamic_proj = nn.Sequential(
            nn.Linear(dynamic_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
            nn.LayerNorm(llm_hidden_dim),
        )

    def forward(
        self,
        y_static: torch.Tensor,
        y_dynamic: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_static = self.static_proj(y_static)
        p_dynamic = self.dynamic_proj(y_dynamic)
        combined = torch.cat([p_static, p_dynamic], dim=1)
        return combined, p_static, p_dynamic


__all__ = ["EvidenceTokenLayout", "DualChannelProjector"]
