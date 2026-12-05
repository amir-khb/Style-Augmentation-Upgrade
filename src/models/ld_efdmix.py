"""
Label-Decoupled Exact Feature Distribution Mixing (LD-EFDMix).

Extends EFDMix (Zhang et al., CVPR 2022) for multi-label classification by
combining per-label LLAM attention decomposition with EFDMix's sort-matching.

Key design: dual-attention top-K sort-matching
──────────────────────────────────────────────────
Vanilla EFDMix sorts all H*W spatial locations per channel.  Naively wrapping
this in the LD framework would sort the FULL feature map, dominated by
label-irrelevant (near-zero attention) pixels—making the "per-label"
decomposition only cosmetic.

LD-EFDMix fixes this with per-label attention gating on BOTH sides:
    1.  LLAM produces attention maps for source (A_src) AND partner (A_par)
    2.  For each shared label l:
            - Select top-K locations from A_src[:,l] -> extract source (B,C,K)
            - Select top-K locations from A_par[:,l] -> extract partner (B,C,K)
            - Sort-match these two K-length distributions per channel
            - Scatter source's mixed values back to source's top-K locations
    3.  Recompose via attention-weighted sum

Using the partner's own attention map ensures the partner contributes its
genuine per-label feature distribution, not features sampled at locations
that are irrelevant to the partner's spatial layout of that label.

Reference:
    Zhang, Y., Li, M., Li, R., Jia, K., & Zhang, L. (2022).
    Exact Feature Distribution Matching for Arbitrary Style Transfer and
    Domain Generalization. CVPR 2022.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F_func
import numpy as np

from .llam import LLAM
from .ld_mixstyle import build_label_matched_perm
from ..datasets.base_dataset import NUM_LABELS

_EPS = 1e-6


# ── Global EFDMix (for warmup phase) ────────────────────────────────────────

def _global_efdmix(F: torch.Tensor, F_partner: torch.Tensor,
                   lam: torch.Tensor) -> torch.Tensor:
    """Standard (global) EFDMix: sort-match full spatial feature map."""
    B, C, H, W = F.shape
    N = H * W
    F_flat = F.view(B, C, N)
    P_flat = F_partner.view(B, C, N)
    lam3 = lam.view(B, 1, 1) if lam.dim() == 1 else lam.unsqueeze(-1)

    s_sorted, s_idx = F_flat.sort(dim=-1)
    p_sorted, _     = P_flat.sort(dim=-1)
    mixed_sorted = lam3 * s_sorted + (1.0 - lam3) * p_sorted

    out = torch.zeros_like(F_flat)
    out.scatter_(dim=-1, index=s_idx, src=mixed_sorted)
    return out.view(B, C, H, W)


# ── LD-EFDMix Module ────────────────────────────────────────────────────────

class LDEFDMix(nn.Module):
    """
    Label-Decoupled EFDMix with dual-attention top-K sort-matching.

    Args:
        in_channels       : feature channels C
        num_labels        : L
        alpha             : Beta distribution parameter for lam
        mix_prob          : stochastic gate probability
        temperature       : LLAM spatial-softmax sharpening
        use_llam          : True -> learned LLAM, False -> global (ablation)
        label_matched     : require shared-label cross-domain pairing
        per_label_lambda  : independent lam_l per label
        uniform_attention : uniform 1/(H*W) attention (ablation)
        topk_ratio        : fraction of spatial locations per label for
                            sort-matching (default 0.5 -> K = N/2)
    """

    def __init__(self, in_channels: int, num_labels: int = NUM_LABELS,
                 alpha: float = 0.4,
                 mix_prob: float = 0.5,
                 temperature: float = 2.0,
                 use_llam: bool = True,
                 label_matched: bool = True,
                 per_label_lambda: bool = True,
                 uniform_attention: bool = False,
                 topk_ratio: float = 0.5):
        super().__init__()
        self.num_labels        = num_labels
        self.alpha             = alpha
        self.mix_prob          = mix_prob
        self.use_llam          = use_llam and not uniform_attention
        self.label_matched     = label_matched
        self.per_label_lambda  = per_label_lambda
        self.uniform_attention = uniform_attention
        self.topk_ratio        = topk_ratio

        if self.use_llam:
            self.llam = LLAM(in_channels, num_labels, temperature=temperature)
        else:
            self.llam = None

        self.global_mode = False
        self.mix_weight  = 1.0

    def set_global_mode(self, flag: bool):  self.global_mode = flag
    def set_mix_weight(self, w: float):     self.mix_weight = max(0.0, min(1.0, w))

    def forward(self, feat: torch.Tensor, y: torch.Tensor,
                domain_ids: torch.Tensor = None,
                perm: torch.Tensor = None,
                return_diversity_loss: bool = False):
        no_mix = (feat, feat.new_zeros(1)) if return_diversity_loss else feat

        if not self.training:
            return no_mix
        if self.mix_prob < 1.0 and torch.rand(1).item() > self.mix_prob:
            return no_mix

        B, C, H, W = feat.shape
        N = H * W
        device = feat.device
        K = max(1, int(N * self.topk_ratio))

        if perm is None:
            perm = torch.randperm(B, device=device)

        # -- lam sampling --
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        if self.per_label_lambda and not self.global_mode:
            lam = dist.sample((B, self.num_labels)).to(device)   # (B, L)
        else:
            lam = dist.sample((B,)).to(device)                   # (B,)

        # -- Global mode (warmup) --
        if self.global_mode or (not self.use_llam and not self.uniform_attention):
            lam_s = lam if lam.dim() == 1 else lam.mean(dim=1)
            aug = _global_efdmix(feat, feat[perm], lam_s)
            return (aug, feat.new_zeros(1)) if return_diversity_loss else aug

        # -- Label-matched cross-domain pairing --
        if self.label_matched and domain_ids is not None:
            perm_m, valid = build_label_matched_perm(y, domain_ids)
            perm_m = perm_m.to(device)
            valid  = valid.to(device)
        else:
            perm_m = perm
            valid  = torch.ones(B, dtype=torch.bool, device=device)

        feat_par = feat[perm_m]
        y_par    = y[perm_m]

        # -- LLAM attention maps for BOTH source and partner --
        div_loss = feat.new_zeros(1)
        if self.uniform_attention:
            A_src = torch.ones(B, self.num_labels, H, W, device=device) / N
            A_src = A_src * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
            A_par = torch.ones(B, self.num_labels, H, W, device=device) / N
            A_par = A_par * (y_par > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        else:
            if return_diversity_loss:
                A_src, div_loss = self.llam(feat, y, return_diversity_loss=True)
            else:
                A_src = self.llam(feat, y)
            # Partner attention: detach partner features (no gradient to partner)
            A_par = self.llam(feat_par.detach(), y_par)

        shared_mask = ((y > 0.5) & (y_par > 0.5)).float()
        shared_mask = shared_mask * valid.float().unsqueeze(1)

        # -- Per-label dual-attention top-K sort-matching --
        # Optimization: instead of cloning F_flat per label (L × B×C×N allocs),
        # start from feat and scatter-add weighted deltas at top-K only.
        # Algebraically: Σ_l (a_l/Z)*F_mixed_l = feat + Σ_l (a_l/Z)*(delta@topK)
        F_flat     = feat.view(B, C, N)
        P_flat     = feat_par.view(B, C, N)
        A_src_flat = A_src.view(B, self.num_labels, N)
        A_par_flat = A_par.view(B, self.num_labels, N)

        Z_flat = A_src_flat.sum(dim=1, keepdim=True) + _EPS     # (B, 1, N)
        F_aug_flat = F_flat.clone()                              # ONE clone total

        for l in range(self.num_labels):
            _, topk_src = A_src_flat[:, l].topk(K, dim=-1)
            topk_src_exp = topk_src.unsqueeze(1).expand(B, C, K)
            F_sel = torch.gather(F_flat, dim=-1, index=topk_src_exp)

            _, topk_par = A_par_flat[:, l].topk(K, dim=-1)
            topk_par_exp = topk_par.unsqueeze(1).expand(B, C, K)
            P_sel = torch.gather(P_flat, dim=-1, index=topk_par_exp)

            s_sorted, s_idx = F_sel.sort(dim=-1)
            p_sorted, _     = P_sel.sort(dim=-1)

            if self.per_label_lambda:
                lam_l = lam[:, l].view(B, 1, 1)
            else:
                lam_l = lam.view(B, 1, 1)

            sm_l = shared_mask[:, l].view(B, 1, 1)
            lam_eff = lam_l * sm_l + (1.0 - sm_l)

            mixed_sorted = lam_eff * s_sorted + (1.0 - lam_eff) * p_sorted

            F_mixed_sel = torch.zeros_like(F_sel)
            F_mixed_sel.scatter_(dim=-1, index=s_idx, src=mixed_sorted)

            # Delta at top-K, weighted by normalized attention
            delta = F_mixed_sel - F_sel                          # (B, C, K)
            a_topK = torch.gather(A_src_flat[:, l:l+1], dim=-1,
                                  index=topk_src.unsqueeze(1))   # (B, 1, K)
            Z_topK = torch.gather(Z_flat, dim=-1,
                                  index=topk_src.unsqueeze(1))   # (B, 1, K)
            F_aug_flat.scatter_add_(dim=-1, index=topk_src_exp,
                                    src=(a_topK / Z_topK) * delta)

        F_aug = F_aug_flat.view(B, C, H, W)

        # -- Blend with global EFDMix during transition --
        if self.mix_weight < 1.0:
            lam_g = lam.mean(dim=1) if lam.dim() > 1 else lam
            F_glob = _global_efdmix(feat, feat_par, lam_g)
            F_aug = self.mix_weight * F_aug + (1.0 - self.mix_weight) * F_glob

        return (F_aug, div_loss) if return_diversity_loss else F_aug
