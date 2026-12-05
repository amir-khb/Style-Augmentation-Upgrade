"""
Label-Decoupled Correlated Style Uncertainty (LD-CSU).

Extends CSU (Zhang et al., WACV 2024) for multi-label classification by
combining per-label LLAM attention decomposition with CSU's correlated
Gaussian style perturbation.  Where vanilla CSU perturbs global per-channel
(μ, σ) statistics with correlated noise, LD-CSU first decomposes the feature
map into label-specific regions via LLAM and perturbs each label's statistics
independently—avoiding multi-label style entanglement.

Core mechanism (per label l):
    1.  LLAM produces per-label spatial attention maps  A_l  (B, 1, H, W)
    2.  Per-label statistics are computed via attention-weighted pooling:
            μ_l, σ_l  from  (feat, A_l)
    3.  Correlated Gaussian perturbation (CSU) applied per label:
            ε_diag_l    = randn(B, C) · σ_l
            ε_common_l  = randn(B, 1) · mean(σ_l)
            μ̃_l  = μ_l + β · (ε_diag_l + ε_common_l)
            σ̃_l  = clamp(σ_l + β · |ε_diag_l|, min=ε)
    4.  Recompose via attention-weighted per-label AdaIN:
            F_aug = Σ_l (A_l / Z) · [ σ̃_l · (feat - μ_l) / σ_l + μ̃_l ]

Key design decisions vs LD-MixStyle and vs vanilla CSU:
  ● No partner needed  →  CSU is self-augmentation (no pairing, no bank),
    so it avoids pairing failure when few cross-domain partners exist.
  ● Correlated noise preserves inter-channel structure per label, which
    is critical for RS sensors where spectral bands co-vary.
  ● Per-label decomposition  →  avoids style entanglement across labels.
  ● Warmup schedule: global CSU → per-label LD-CSU transition.

Reference:
    Zhang, Z., Wang, B., Jha, D., Demir, U., & Bagci, U. (2024).
    Domain Generalization with Correlated Style Uncertainty. WACV 2024.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F_func
import numpy as np

from .llam import LLAM
from ..datasets.base_dataset import NUM_LABELS

_EPS = 1e-6


# ── Per-label statistics computation (shared with ld_mixstyle) ───────────────

def _compute_per_label_stats(feat: torch.Tensor, A: torch.Tensor):
    """
    Attention-weighted per-label channel-wise mean and std.
    feat : (B, C, H, W)
    A    : (B, L, H, W)
    Returns: mu (B, L, C), std (B, L, C)
    """
    B, C, H, W = feat.shape
    L = A.shape[1]
    A_flat    = A.view(B, L, -1)                                      # (B,L,N)
    w_sum     = A_flat.sum(dim=2, keepdim=True) + _EPS                # (B,L,1)
    feat_flat = feat.view(B, C, -1)                                   # (B,C,N)

    mu = torch.einsum('bln,bcn->blc', A_flat, feat_flat) / w_sum     # (B,L,C)

    feat_sq = feat_flat.pow(2)                                        # (B,C,N)
    E_x2    = torch.einsum('bln,bcn->blc', A_flat, feat_sq) / w_sum  # (B,L,C)
    var     = (E_x2 - mu.pow(2)).clamp(min=0.0)

    std = (var + _EPS).sqrt()
    return mu, std


def _adain_per_label(feat, A, mu_new, std_new, mu_src, std_src):
    """Attention-weighted per-label AdaIN recomposition."""
    B, C, H, W = feat.shape
    Z      = A.sum(dim=1, keepdim=True) + _EPS
    A_norm = A / Z
    F_aug  = (_EPS / Z) * feat
    for l in range(A.shape[1]):
        w_l = A_norm[:, l:l+1]
        ms, ss = mu_src[:, l].view(B, C, 1, 1), std_src[:, l].view(B, C, 1, 1)
        mn, sn = mu_new[:, l].view(B, C, 1, 1), std_new[:, l].view(B, C, 1, 1)
        f_l = sn * (feat - ms) / (ss + _EPS) + mn
        F_aug = F_aug + w_l * f_l
    return F_aug


# ── Global CSU perturbation ──────────────────────────────────────────────────

def _global_csu_perturb(feat: torch.Tensor, beta: float,
                        mix_prob: float) -> torch.Tensor:
    """
    Standard (global) CSU perturbation for warmup phase.
    Identical to CSUModel._perturb.
    """
    if torch.rand(1).item() > mix_prob:
        return feat

    B, C, H, W = feat.shape
    mu  = feat.mean(dim=[2, 3])                                  # (B, C)
    std = (feat.var(dim=[2, 3]) + _EPS).sqrt()                   # (B, C)

    eps_diag   = torch.randn_like(mu) * std                      # (B, C)
    eps_common = torch.randn(B, 1, device=feat.device) * \
                 std.mean(dim=1, keepdim=True)                    # (B, 1)

    mu_tilde  = mu  + beta * (eps_diag + eps_common)
    std_tilde = (std + beta * eps_diag.abs()).clamp(min=_EPS)

    mu_orig  = mu.view(B, C, 1, 1)
    std_orig = std.view(B, C, 1, 1)
    mu_t     = mu_tilde.view(B, C, 1, 1)
    std_t    = std_tilde.view(B, C, 1, 1)

    return std_t * (feat - mu_orig) / (std_orig + _EPS) + mu_t


# ── LD-CSU Module ────────────────────────────────────────────────────────────

class LDCSU(nn.Module):
    """
    Label-Decoupled Correlated Style Uncertainty module.

    Insert after ResNet layer1 (256-ch) and/or layer2 (512-ch).
    No-op during eval.  No cross-image pairing required.

    Args:
        in_channels       : feature channels at this layer
        num_labels        : L (number of semantic labels)
        beta              : perturbation strength (controls noise magnitude)
        mix_prob          : stochastic gate probability
        temperature       : LLAM spatial-softmax sharpening
        use_llam          : use learned attention (True) or uniform (False)
        uniform_attention : use uniform 1/(H*W) attention (ablation)
    """

    def __init__(self, in_channels: int, num_labels: int = NUM_LABELS,
                 beta: float = 0.3,
                 mix_prob: float = 0.5,
                 temperature: float = 2.0,
                 use_llam: bool = True,
                 uniform_attention: bool = False):
        super().__init__()
        self.num_labels        = num_labels
        self.beta              = beta
        self.mix_prob          = mix_prob
        self.use_llam          = use_llam and not uniform_attention
        self.uniform_attention = uniform_attention

        if self.use_llam:
            self.llam = LLAM(in_channels, num_labels, temperature=temperature)
        else:
            self.llam = None

        self.global_mode = False
        self.mix_weight  = 1.0   # 0→global only, 1→per-label only

    def set_global_mode(self, flag: bool):  self.global_mode = flag
    def set_mix_weight(self, w: float):     self.mix_weight = max(0.0, min(1.0, w))

    def forward(self, feat: torch.Tensor, y: torch.Tensor,
                domain_ids: torch.Tensor = None,
                perm: torch.Tensor = None,
                return_diversity_loss: bool = False):
        """
        Args:
            feat       : (B, C, H', W')
            y          : (B, L) multi-label targets in {0, 1}
            domain_ids : (B,) — accepted for API compatibility but unused
            perm       : (B,) — accepted for API compatibility but unused
            return_diversity_loss: if True, also return LLAM diversity loss
        """
        no_mix_return = (feat, feat.new_zeros(1)) if return_diversity_loss else feat

        if not self.training:
            return no_mix_return

        if self.mix_prob < 1.0 and torch.rand(1).item() > self.mix_prob:
            return no_mix_return

        B, C, H, W = feat.shape
        device = feat.device

        # ── Global mode (warmup) ─────────────────────────────────────────────
        if self.global_mode or (not self.use_llam and not self.uniform_attention):
            aug = _global_csu_perturb(feat, self.beta, 1.0)
            return (aug, feat.new_zeros(1)) if return_diversity_loss else aug

        # ── Per-label mode: compute LLAM attention maps ──────────────────────
        div_loss = feat.new_zeros(1)
        if self.uniform_attention:
            A = torch.ones(B, self.num_labels, H, W, device=device) / (H * W)
            A = A * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        else:
            if return_diversity_loss:
                A, div_loss = self.llam(feat, y, return_diversity_loss=True)
            else:
                A = self.llam(feat, y)

        # ── Per-label statistics ─────────────────────────────────────────────
        mu_src, std_src = _compute_per_label_stats(feat, A)    # (B, L, C) each

        # ── Per-label CSU perturbation ───────────────────────────────────────
        # For each label l, independently sample correlated noise from the
        # per-label statistics.  Labels with y==0 keep identity (mask below).

        label_mask = (y > 0.5).float()                         # (B, L)

        # Sample noise for all labels at once: (B, L, C)
        eps_diag = torch.randn(B, self.num_labels, C, device=device) * std_src

        # Shared off-diagonal coupling term per label: (B, L, 1)
        std_mean = std_src.mean(dim=-1, keepdim=True)          # (B, L, 1)
        eps_common = torch.randn(B, self.num_labels, 1,
                                 device=device) * std_mean     # (B, L, 1)

        # Perturbed statistics
        mu_new  = mu_src  + self.beta * (eps_diag + eps_common)
        std_new = (std_src + self.beta * eps_diag.abs()).clamp(min=_EPS)

        # Zero out perturbation for absent labels → identity AdaIN
        # When label_mask==0: mu_new=mu_src, std_new=std_src → no change
        lm3 = label_mask.unsqueeze(-1)                         # (B, L, 1)
        mu_new  = lm3 * mu_new  + (1.0 - lm3) * mu_src
        std_new = lm3 * std_new + (1.0 - lm3) * std_src

        # ── Recompose via attention-weighted per-label AdaIN ─────────────────
        F_per = _adain_per_label(feat, A, mu_new, std_new, mu_src, std_src)

        # ── Optional blend with global CSU (during transition) ───────────────
        if self.mix_weight < 1.0:
            F_glob = _global_csu_perturb(feat, self.beta, 1.0)
            F_per  = self.mix_weight * F_per + (1.0 - self.mix_weight) * F_glob

        return (F_per, div_loss) if return_diversity_loss else F_per
