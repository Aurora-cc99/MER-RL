"""Expert-Graph: Channel-disentangled AU region encoder, dynamic+prior GCN, and causal TCN.

Implements Section III-B, Section III-D (Eq. 10), and Supplementary Appendix A.2 (Eqs. A.2-A.4):
  1. Landmark-aligned FACS region cropping across K_f keyframes -> shared CNN encoder H_k in R^{N_AU x F}
  2. Multi-Head Self-Attention + diagonal FACS mask routing D_c(i, j) = I[i = j = c] (Eq. A.2)
  3. Dynamic edge weights a_{k, ij} fused with fold-estimated co-occurrence prior F^{pop}:
       B_k = F^{pop} + gamma_fuse * A_tilde_k + I,
       Z_k^{j+1} = GeLU(D_B^{-1/2} B_k D_B^{-1/2} Z_k^j W_g^j)  (Eq. A.3)
  4. Causal 1-D temporal convolution (kernel S = 3, zero-padded for k' <= 0) and softmax frame
     routing nu_k -> Y^{static} in R^{N_AU x F} (Eq. A.4)
  5. Auxiliary linear heads for AU activations y_hat^{AU} and coarse/fine emotion distributions
     y_hat^c, y_hat^f supplying L_exp = L_AU + L_emo (Eq. 10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import EvidenceConfig
from ..knowledge.au_anatomy import ALL_19_AUS, CORE_12_AUS, linked_rois_of
from ..schemas import ALL_FINE_EMOTIONS, COARSE_EMOTIONS


CORE_12_INDICES: Tuple[int, ...] = tuple(ALL_19_AUS.index(au) for au in CORE_12_AUS)


@dataclass
class ExpertGraphOutput:
    """Outputs of Expert-Graph forward pass."""

    y_static: torch.Tensor               # [B, N_AU, F]
    au_logits: torch.Tensor              # [B, 12] (12 core evaluated AUs)
    au_probs: torch.Tensor               # [B, 12]
    au_logits_all: torch.Tensor          # [B, 19] (full N_AU = 19 binary predictions)
    au_probs_all: torch.Tensor           # [B, 19]
    coarse_logits: torch.Tensor          # [B, 3]
    fine_logits: torch.Tensor            # [B, 9]
    frame_weights: torch.Tensor          # [B, K_f]
    disentangled_channels: torch.Tensor  # [B, K_f, N_AU, F]


class SharedRegionCNN(nn.Module):
    """Lightweight shared CNN mapping [B * K_f * N_AU, 3, H, W] FACS crops into R^F."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        # crops: [B, K_f, N_AU, 3, H, W]
        b, k_f, n_au, c, h, w = crops.shape
        flat = crops.reshape(b * k_f * n_au, c, h, w)
        feat = self.backbone(flat).flatten(1)
        out = self.proj(feat)
        return out.reshape(b, k_f, n_au, -1)


class ExpertGraph(nn.Module):
    """Expert-Graph module producing static disentangled AU tokens Y^{static}."""

    def __init__(
        self,
        config: Optional[EvidenceConfig] = None,
        co_occurrence_prior: Optional[np.ndarray] = None,
        n_coarse_classes: int = len(COARSE_EMOTIONS),
        n_fine_classes: int = len(ALL_FINE_EMOTIONS),
    ) -> None:
        super().__init__()
        self.cfg = config or EvidenceConfig()
        self.n_au = int(self.cfg.n_au)
        self.n_core_au = int(self.cfg.n_core_au)
        self.feat_dim = int(self.cfg.feature_dim)
        self.gcn_layers = int(self.cfg.gcn_layers)
        self.kernel_s = int(self.cfg.temporal_kernel_s)
        self.gamma_fuse = float(self.cfg.gamma_fuse)

        self.region_cnn = SharedRegionCNN(out_dim=self.feat_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=self.feat_dim,
            num_heads=int(self.cfg.mha_heads),
            dropout=0.05,
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(self.feat_dim)

        # Diagonal FACS mask routing buffers D_c(i, j) = I[i = j = c] (Eq. A.2)
        diag_masks = torch.zeros(self.n_au, self.n_au, self.n_au, dtype=torch.float32)
        for c_idx in range(self.n_au):
            diag_masks[c_idx, c_idx, c_idx] = 1.0
        self.register_buffer("diag_masks", diag_masks)

        # Dynamic edge MLP: a_{k, ij} = sigma(W_2 GeLU(W_1 [y_i; y_j] + b_1) + b_2) (Eq. A.3)
        self.edge_w1 = nn.Linear(2 * self.feat_dim, self.feat_dim // 2)
        self.edge_w2 = nn.Linear(self.feat_dim // 2, 1)

        # Fold-estimated co-occurrence prior F^{pop}
        if co_occurrence_prior is not None:
            prior_tensor = torch.as_tensor(co_occurrence_prior, dtype=torch.float32)
        else:
            prior_tensor = torch.zeros(self.n_au, self.n_au, dtype=torch.float32)
        if prior_tensor.shape != (self.n_au, self.n_au):
            resized = torch.zeros(self.n_au, self.n_au, dtype=torch.float32)
            m = min(self.n_au, prior_tensor.shape[0], prior_tensor.shape[1])
            resized[:m, :m] = prior_tensor[:m, :m]
            prior_tensor = resized
        self.register_buffer("f_pop", prior_tensor.clamp_min(0.0))

        # L_g spatial GCN projection weights W_g^j
        self.gcn_weights = nn.ModuleList(
            [nn.Linear(self.feat_dim, self.feat_dim, bias=False) for _ in range(self.gcn_layers)]
        )

        # Causal 1-D temporal convolution weights W_s, s = 0 .. S-1 (Eq. A.4)
        self.temporal_weights = nn.ModuleList(
            [nn.Linear(self.feat_dim, self.feat_dim, bias=True) for _ in range(self.kernel_s)]
        )

        # Softmax frame routing nu_k (Eq. A.4)
        self.route_fc = nn.Linear(self.feat_dim, self.feat_dim // 2)
        self.route_vec = nn.Linear(self.feat_dim // 2, 1, bias=False)

        # Auxiliary linear heads on vec(Y^{static}) (Eq. 10 & Appendix A.2)
        flat_dim = self.n_au * self.feat_dim
        self.au_head_all = nn.Linear(flat_dim, self.n_au)
        self.register_buffer(
            "core_12_idx", torch.tensor(CORE_12_INDICES, dtype=torch.long)
        )
        self.coarse_head = nn.Linear(flat_dim, n_coarse_classes)
        self.fine_head = nn.Linear(flat_dim, n_fine_classes)

    def update_co_occurrence_prior(self, prior: np.ndarray) -> None:
        tensor = torch.as_tensor(prior, dtype=self.f_pop.dtype, device=self.f_pop.device)
        if tensor.shape == self.f_pop.shape:
            self.f_pop.copy_(tensor.clamp_min(0.0))

    def _compute_dynamic_adjacency(self, y_att: torch.Tensor) -> torch.Tensor:
        """Compute symmetric normalized adjacency A_tilde_k from Y_k^{att} [N, N_AU, F]."""
        bsz, n_au, f_dim = y_att.shape
        yi = y_att.unsqueeze(2).expand(bsz, n_au, n_au, f_dim)
        yj = y_att.unsqueeze(1).expand(bsz, n_au, n_au, f_dim)
        pair = torch.cat([yi, yj], dim=-1)
        raw_a = torch.sigmoid(self.edge_w2(F.gelu(self.edge_w1(pair)))).squeeze(-1)
        # Zero self-loops and symmetrize
        eye = torch.eye(n_au, device=y_att.device, dtype=y_att.dtype).unsqueeze(0)
        sym_a = 0.5 * (raw_a + raw_a.transpose(-1, -2)) * (1.0 - eye)
        deg = sym_a.sum(dim=-1).clamp_min(1e-6)
        inv_sqrt = deg.pow(-0.5)
        a_tilde = inv_sqrt.unsqueeze(-1) * sym_a * inv_sqrt.unsqueeze(-2)
        return a_tilde

    def forward(
        self,
        crops: Optional[torch.Tensor] = None,
        region_features: Optional[torch.Tensor] = None,
    ) -> ExpertGraphOutput:
        """Encode keyframe AU crops [B, K_f, N_AU, 3, H, W] or pre-extracted H [B, K_f, N_AU, F]."""
        if region_features is not None:
            h_seq = region_features
        elif crops is not None:
            h_seq = self.region_cnn(crops)
        else:
            raise ValueError("ExpertGraph requires either `crops` or `region_features`.")

        b, k_f, n_au, f_dim = h_seq.shape
        if n_au != self.n_au:
            raise ValueError(f"Expected {self.n_au} AU nodes, got {n_au}")

        # 1. MHA + residual + diagonal FACS mask routing (Eq. A.2)
        flat_h = h_seq.reshape(b * k_f, n_au, f_dim)
        att_out, _ = self.mha(flat_h, flat_h, flat_h, need_weights=False)
        y_att = self.layer_norm(att_out + flat_h)  # [B*K_f, N_AU, F]

        # Diagonal routing Y^c_k = D_c Y_k^{att} -> sum_c Y^c_k isolates per-AU channels
        # diag_masks: [N_AU, N_AU, N_AU], y_att: [B*K_f, N_AU, F]
        routed_per_channel = torch.einsum("cij,njf->ncif", self.diag_masks.to(y_att.dtype), y_att)
        # Aggregate diagonal-isolated nodes back into node matrix [B*K_f, N_AU, F]
        z_cur = routed_per_channel.sum(dim=1)

        # 2. Dynamic + prior spatial GCN propagation (Eq. A.3)
        a_tilde = self._compute_dynamic_adjacency(z_cur)
        eye = torch.eye(n_au, device=z_cur.device, dtype=z_cur.dtype).unsqueeze(0)
        b_mat = self.f_pop.to(z_cur.dtype).unsqueeze(0) + self.gamma_fuse * a_tilde + eye
        b_mat = b_mat.clamp_min(0.0)
        deg_b = b_mat.sum(dim=-1).clamp_min(1e-6)
        d_inv_sqrt = deg_b.pow(-0.5)
        norm_b = d_inv_sqrt.unsqueeze(-1) * b_mat * d_inv_sqrt.unsqueeze(-2)

        for gcn_linear in self.gcn_weights:
            z_cur = F.gelu(gcn_linear(torch.bmm(norm_b, z_cur)))

        z_out = z_cur.reshape(b, k_f, n_au, f_dim)
        y_att_seq = y_att.reshape(b, k_f, n_au, f_dim)

        # 3. Causal 1-D temporal convolution (kernel size S = 3, zero-padded for k' <= 0) (Eq. A.4)
        q_frames: List[torch.Tensor] = []
        for k_idx in range(k_f):
            acc = torch.zeros(b, n_au, f_dim, device=z_out.device, dtype=z_out.dtype)
            for s_offset in range(self.kernel_s):
                src_idx = k_idx - s_offset
                if src_idx >= 0:
                    acc = acc + self.temporal_weights[s_offset](z_out[:, src_idx])
            q_frames.append(acc)
        q_seq = torch.stack(q_frames, dim=1)  # [B, K_f, N_AU, F]

        # 4. Softmax frame routing nu_k -> Y^{static} (Eq. A.4)
        pooled_au = q_seq.mean(dim=2)  # Pool_AU(Q_k): [B, K_f, F]
        route_scores = self.route_vec(torch.tanh(self.route_fc(pooled_au))).squeeze(-1)  # [B, K_f]
        nu = torch.softmax(route_scores, dim=-1)  # [B, K_f]
        y_static = torch.sum(nu.unsqueeze(-1).unsqueeze(-1) * (q_seq + y_att_seq), dim=1)  # [B, N_AU, F]

        # 5. Auxiliary classification heads (Eq. 10 & Appendix A.2)
        flat_static = y_static.reshape(b, n_au * f_dim)
        au_logits_all = self.au_head_all(flat_static)
        au_probs_all = torch.sigmoid(au_logits_all)
        au_logits = au_logits_all.index_select(dim=-1, index=self.core_12_idx)
        au_probs = au_probs_all.index_select(dim=-1, index=self.core_12_idx)
        coarse_logits = self.coarse_head(flat_static)
        fine_logits = self.fine_head(flat_static)

        return ExpertGraphOutput(
            y_static=y_static,
            au_logits=au_logits,
            au_probs=au_probs,
            au_logits_all=au_logits_all,
            au_probs_all=au_probs_all,
            coarse_logits=coarse_logits,
            fine_logits=fine_logits,
            frame_weights=nu,
            disentangled_channels=y_att_seq,
        )

    @staticmethod
    def compute_auxiliary_losses(
        output: ExpertGraphOutput,
        target_au: torch.Tensor,
        target_coarse: torch.Tensor,
        target_fine: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Compute L_AU (BCE over 12-core or full 19-AU targets) and L_emo (Eq. 10)."""
        pred_au_logits = (
            output.au_logits_all
            if target_au.shape[-1] == output.au_logits_all.shape[-1]
            else output.au_logits
        )
        loss_au = F.binary_cross_entropy_with_logits(
            pred_au_logits.float(), target_au.float()
        )
        loss_coarse = F.cross_entropy(output.coarse_logits.float(), target_coarse.long())
        loss_fine = F.cross_entropy(output.fine_logits.float(), target_fine.long())
        loss_emo = loss_coarse + loss_fine
        metrics = {
            "loss_au": float(loss_au.detach().item()),
            "loss_emo_coarse": float(loss_coarse.detach().item()),
            "loss_emo_fine": float(loss_fine.detach().item()),
            "loss_emo": float(loss_emo.detach().item()),
        }
        return loss_au, loss_emo, metrics


def crop_au_regions_from_keyframes(
    frames_rgb: Sequence[np.ndarray],
    roi_boxes_per_frame: Sequence[Dict[int, Tuple[int, int, int, int]]],
    crop_size: int = 64,
) -> torch.Tensor:
    """Crop landmark-aligned FACS AU patches across K_f keyframes into [1, K_f, N_AU, 3, H, W]."""
    import cv2

    k_f = len(frames_rgb)
    n_au = len(ALL_19_AUS)
    out = np.zeros((1, k_f, n_au, 3, crop_size, crop_size), dtype=np.float32)

    for k_idx, frame in enumerate(frames_rgb):
        h_img, w_img = frame.shape[:2]
        boxes = roi_boxes_per_frame[k_idx] if k_idx < len(roi_boxes_per_frame) else {}
        for a_idx, au in enumerate(ALL_19_AUS):
            rois = linked_rois_of(au, include_secondary=False) or linked_rois_of(au, True)
            coords = [boxes[r] for r in rois if r in boxes and boxes[r][2] > boxes[r][0]]
            if coords:
                x1 = max(0, min(c[0] for c in coords))
                y1 = max(0, min(c[1] for c in coords))
                x2 = min(w_img, max(c[2] for c in coords))
                y2 = min(h_img, max(c[3] for c in coords))
            else:
                x1, y1, x2, y2 = 0, 0, w_img, h_img
            patch = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
            if patch.size == 0:
                continue
            resized = cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
            normed = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
            out[0, k_idx, a_idx] = np.transpose(normed, (2, 0, 1))
    return torch.from_numpy(out)


__all__ = [
    "ExpertGraphOutput",
    "SharedRegionCNN",
    "ExpertGraph",
    "crop_au_regions_from_keyframes",
]
