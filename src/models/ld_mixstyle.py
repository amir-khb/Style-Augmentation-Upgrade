"""
Label-Decoupled Style Mixing (LD-MixStyle) module.

Core design:
  mix_prob          — stochastic gate: apply mixing p=0.5 of passes (original
                      MixStyle default). Clean passes prevent over-regularisation.
  diversity_loss    — LLAM attention diversity regularisation returned when
                      return_diversity_loss=True (auxiliary training signal).
  temperature       — spatial-softmax sharpening (τ=2 → sharper, more focused maps).

Style Memory Bank:
  When use_style_bank=True, a fixed-size FIFO bank stores per-label style
  statistics (μ, σ) AND the domain ID of the source image from previous
  batches.  Pairing draws from the bank rather than only the current batch,
  providing:
    (a) much richer style diversity per batch (especially on small datasets),
    (b) weaker correlation between the source image and its style partner.
  The bank is stored per-label and updated every training step.
  Enabled by default when warmup is complete.

  When sampling, cross-domain filtering is applied: for each (sample, label)
  pair, only bank entries whose domain differs from the source sample's domain
  are eligible.  If no such entry exists for any label of a given sample,
  that sample's shared_mask is zeroed — producing an identity AdaIN (no style
  change) for that sample.

Fallback (batch pairing):
  When the bank is not yet ready, build_label_matched_perm is called internally
  to find cross-domain, shared-label partners within the current batch.  The
  function also returns a per-sample `valid` mask; samples for which no valid
  partner exists (different domain AND at least one shared label) are skipped
  via the same shared_mask zeroing mechanism.

Modes (used by the baselines and ablations in models.py):
    use_llam         : True  → per-label LLAM (LD-MixStyle)
                       False → global MixStyle
    label_matched    : True  → shared-label cross-domain pairing (default)
                       False → random pairing
    per_label_lambda : True  → independent λ_l per label (default)
                       False → shared scalar λ
    uniform_attention: True  → uniform 1/(H'W') attention
    use_style_bank   : False → batch pairing only (ablation a6_no_bank)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F_func
import numpy as np

from .llam import LLAM
from ..datasets.base_dataset import NUM_LABELS


_EPS = 1e-6


# ── Style Memory Bank ─────────────────────────────────────────────────────────

class StyleBank(nn.Module):
    """
    FIFO bank of per-label style statistics (μ, σ, domain_id) across batches.

    Stores `bank_size` (μ, σ) pairs per label (L labels), each tagged with
    the domain ID of the image they came from.  At sampling time, only entries
    whose domain differs from the source sample's domain are eligible, enforcing
    the cross-domain constraint.  If no cross-domain entry exists for a label,
    that (sample, label) slot is marked invalid and zeroed out of shared_mask.

    Args:
        num_labels : L
        channels   : C (number of feature channels at this layer)
        bank_size  : number of style vectors stored per label (default 128)
    """

    def __init__(self, num_labels: int, channels: int, bank_size: int = 128):
        super().__init__()
        self.num_labels = num_labels
        self.channels   = channels
        self.bank_size  = bank_size

        # Style statistics: (L, bank_size, C)
        self.register_buffer('mu_bank',  torch.zeros(num_labels, bank_size, channels))
        self.register_buffer('std_bank', torch.ones(num_labels,  bank_size, channels))
        # Domain tag per slot: -1 means empty.  (L, bank_size)
        self.register_buffer('dom_bank', torch.full((num_labels, bank_size), -1,
                                                    dtype=torch.long))
        self.register_buffer('ptr',    torch.zeros(num_labels, dtype=torch.long))
        self.register_buffer('filled', torch.zeros(num_labels, dtype=torch.bool))

    @torch.no_grad()
    def update(self, mu: torch.Tensor, std: torch.Tensor,
               label_mask: torch.Tensor, domain_ids: torch.Tensor):
        """
        Insert batch statistics into the bank.

        Args:
            mu         : (B, L, C) attention-weighted per-label means
            std        : (B, L, C) attention-weighted per-label stds
            label_mask : (B, L) binary mask of present labels
            domain_ids : (B,)   integer domain ID for each sample
        """
        for l in range(self.num_labels):
            present = label_mask[:, l].nonzero(as_tuple=False).squeeze(1)
            if present.numel() == 0:
                continue
            for b_idx in present:
                p = int(self.ptr[l].item())
                self.mu_bank[l, p]  = mu[b_idx, l].detach()
                self.std_bank[l, p] = std[b_idx, l].detach()
                self.dom_bank[l, p] = domain_ids[b_idx].detach()
                self.ptr[l] = (p + 1) % self.bank_size
                if p + 1 >= self.bank_size:
                    self.filled[l] = True

    def sample(self, B: int, device: torch.device,
               source_domain_ids: torch.Tensor = None):
        """
        Sample per-sample per-label style partners from the bank, enforcing
        cross-domain selection when source_domain_ids is provided.

        Args:
            B                 : batch size
            device            : target device
            source_domain_ids : (B,) int domain ID of each source sample.
                                When provided, only bank entries from a
                                different domain are eligible for each sample.

        Returns:
            mu_samp   : (B, L, C)
            std_samp  : (B, L, C)
            valid_mask: (B, L) bool — True where a valid (cross-domain) bank
                        entry was found; False means no mixing for that slot.
        """
        mu_samp    = torch.zeros(B, self.num_labels, self.channels, device=device)
        std_samp   = torch.ones(B,  self.num_labels, self.channels, device=device)
        valid_mask = torch.zeros(B, self.num_labels, dtype=torch.bool, device=device)

        for l in range(self.num_labels):
            avail = int(self.bank_size if self.filled[l] else self.ptr[l])
            if avail == 0:
                continue

            dom_l = self.dom_bank[l, :avail].to(device)  # (avail,)

            for b in range(B):
                if source_domain_ids is not None:
                    # Only entries from a domain different from this sample's.
                    eligible = (dom_l != source_domain_ids[b]).nonzero(
                        as_tuple=False).squeeze(1)
                    if eligible.numel() == 0:
                        # No cross-domain entry for this label → skip.
                        continue
                    idx = eligible[torch.randint(eligible.numel(), (1,),
                                                 device=device).item()]
                else:
                    idx = torch.randint(avail, (1,), device=device).item()

                mu_samp[b, l]    = self.mu_bank[l, idx]
                std_samp[b, l]   = self.std_bank[l, idx]
                valid_mask[b, l] = True

        return mu_samp, std_samp, valid_mask


# ── Statistics computation ────────────────────────────────────────────────────

def _compute_per_label_stats(feat: torch.Tensor, A: torch.Tensor):
    """
    Attention-weighted per-label channel-wise mean and std.
    feat : (B, C, H, W)
    A    : (B, L, H, W)
    Returns: mu (B,L,C), std (B,L,C)
    """
    B, C, H, W = feat.shape
    L = A.shape[1]
    A_flat    = A.view(B, L, -1)                                      # (B,L,N)
    w_sum     = A_flat.sum(dim=2, keepdim=True) + _EPS                # (B,L,1)
    feat_flat = feat.view(B, C, -1)                                   # (B,C,N)

    # Mean: einsum avoids (B,L,C,N) intermediate
    mu = torch.einsum('bln,bcn->blc', A_flat, feat_flat) / w_sum     # (B,L,C)

    # Variance via E[X^2] - E[X]^2 — avoids per-label diff tensors
    feat_sq = feat_flat.pow(2)                                        # (B,C,N)
    E_x2    = torch.einsum('bln,bcn->blc', A_flat, feat_sq) / w_sum  # (B,L,C)
    var     = (E_x2 - mu.pow(2)).clamp(min=0.0)

    std = (var + _EPS).sqrt()
    return mu, std


def _adain_per_label(feat, A, mu_mix, std_mix, mu_src, std_src):
    """Memory-efficient label-by-label AdaIN recomposition."""
    B, C, H, W = feat.shape
    Z      = A.sum(dim=1, keepdim=True) + _EPS
    A_norm = A / Z                                          # (B, L, H, W) — computed once
    F_aug  = ((_EPS / Z) * feat)
    for l in range(A.shape[1]):
        w_l    = A_norm[:, l:l+1]                           # (B, 1, H, W)
        ms, ss = mu_src[:, l].view(B,C,1,1), std_src[:, l].view(B,C,1,1)
        mm, sm = mu_mix[:, l].view(B,C,1,1), std_mix[:, l].view(B,C,1,1)
        f_l    = sm * (feat - ms) / (ss + _EPS) + mm
        F_aug  = F_aug + w_l * f_l
    return F_aug


# ── LDMixStyle ────────────────────────────────────────────────────────────────

class LDMixStyle(nn.Module):
    """
    Label-Decoupled Style Mixing module.
    Insert after ResNet layer1 (256-ch) and layer2 (512-ch).
    No-op during eval.
    """

    def __init__(self, in_channels: int, num_labels: int = NUM_LABELS,
                 alpha: float = 0.4,
                 mix_prob: float = 0.5,
                 temperature: float = 2.0,
                 use_llam: bool = True,
                 label_matched: bool = True,
                 per_label_lambda: bool = True,
                 uniform_attention: bool = False,
                 use_style_bank: bool = True,
                 bank_size: int = 128,
                 method: str = "LD"):
        super().__init__()
        self.alpha             = alpha
        self.num_labels        = num_labels
        self.mix_prob          = mix_prob
        self.use_llam          = use_llam and not uniform_attention
        self.label_matched     = label_matched
        self.per_label_lambda  = per_label_lambda
        self.uniform_attention = uniform_attention
        self.use_style_bank    = use_style_bank
        self.method            = method

        if self.use_llam:
            self.llam = LLAM(in_channels, num_labels, temperature=temperature)
        else:
            self.llam = None

        if use_style_bank:
            self.style_bank = StyleBank(num_labels, in_channels, bank_size)
        else:
            self.style_bank = None

        self.global_mode = False
        self.mix_weight  = 1.0

    def set_global_mode(self, flag: bool):  self.global_mode = flag
    def set_mix_weight(self, w: float):     self.mix_weight = max(0.0, min(1.0, w))

    def _global_mixstyle(self, feat, perm, lam):
        B, C, H, W = feat.shape
        mu  = feat.mean(dim=[2,3], keepdim=True)
        std = (feat.var(dim=[2,3], keepdim=True) + _EPS).sqrt()
        lam4 = lam.view(B, 1, 1, 1)
        mu_mix  = lam4 * mu  + (1-lam4) * mu[perm]
        std_mix = lam4 * std + (1-lam4) * std[perm]
        return std_mix * (feat - mu) / (std + _EPS) + mu_mix

    def forward(self, feat: torch.Tensor, y: torch.Tensor,
                domain_ids: torch.Tensor = None,
                perm: torch.Tensor = None,
                return_diversity_loss: bool = False):
        """
        Args:
            feat       : (B, C, H', W')
            y          : (B, L) multi-label targets in {0, 1}
            domain_ids : (B,) integer domain ID per sample.  Required for
                         cross-domain enforcement.  When None the domain
                         constraint is not applied (e.g. single-domain runs).
            perm       : (B,) partner permutation.  Only used in global_mode
                         or when label_matched=False with no domain_ids.
                         Ignored on the normal per-label path where the
                         permutation is built internally via
                         build_label_matched_perm.
            return_diversity_loss: if True, also return LLAM diversity loss
        """
        no_mix_return = (feat, feat.new_zeros(1)) if return_diversity_loss else feat

        if not self.training:
            return no_mix_return

        if self.mix_prob < 1.0 and torch.rand(1).item() > self.mix_prob:
            return no_mix_return

        B, C, H, W = feat.shape
        device = feat.device

        if perm is None:
            perm = torch.randperm(B, device=device)
        
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        if self.per_label_lambda and not self.global_mode:
            lam = dist.sample((B, self.num_labels)).to(device)   # (B, L)
        else:
            lam = dist.sample((B,)).to(device)                   # (B,)

        # ── Global mode (warm-up, or the global MixStyle baseline) ──────────────────────────────
        if self.global_mode or (not self.use_llam and not self.uniform_attention):
            lam = lam if lam.dim() == 1 else lam.mean(dim=1)
            aug  = self._global_mixstyle(feat, perm, lam)

            return (aug, feat.new_zeros(1)) if return_diversity_loss else aug

        # ── Per-label mode: compute LLAM attention maps ───────────────────────
        div_loss = feat.new_zeros(1)
        if self.uniform_attention:
            A = torch.ones(B, self.num_labels, H, W, device=device) / (H * W)
            A = A * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        else:
            if return_diversity_loss:
                A, div_loss = self.llam(feat, y, return_diversity_loss=True)
            else:
                A = self.llam(feat, y)

        # Source per-label statistics
        mu_src, std_src = _compute_per_label_stats(feat, A)

        label_mask = (y > 0.5).float()   # (B, L)

        use_bank = (self.use_style_bank
                    and self.style_bank is not None
                    and self.style_bank.filled.any())

        if use_bank:
            # ── Style-bank path ───────────────────────────────────────────────
            # sample() returns a per-(sample, label) validity mask that is True
            # only when a cross-domain bank entry was found for that slot.
            # Where valid_mask is False the slot gets shared_mask=0 →
            # lam_g_full=1 → mu_mix=mu_src → identity AdaIN → no style change.
            mu_par, std_par, valid_mask = self.style_bank.sample(
                B, device, source_domain_ids=domain_ids)

            # Intersect: source label must be present AND a valid cross-domain
            # bank entry must exist for it.
            shared_mask = label_mask * valid_mask.float()
            
            # next: try to get the missing labels from batch too
            
            # Identify missing labels: label is present but bank had no valid cross-domain entry
            missing_mask = (label_mask > 0.5) & (~valid_mask)
            
            # Try to get the missing labels from the current batch
            if missing_mask.any():
                # Get the indices of the missing (batch_idx, label_idx) pairs
                missing_b, missing_l = missing_mask.nonzero(as_tuple=True)
                
                for b, l in zip(missing_b, missing_l):
                    if domain_ids is not None:
                        # Find samples in current batch from a DIFFERENT domain that ALSO have label 'l'
                        candidates = ((domain_ids != domain_ids[b]) & (label_mask[:, l] > 0.5)).nonzero(as_tuple=True)[0]
                    else:
                        # Fallback if domain_ids are not used: just find any OTHER sample with label 'l'
                        candidates = ((torch.arange(B, device=device) != b) & (label_mask[:, l] > 0.5)).nonzero(as_tuple=True)[0]
                        
                    if candidates.numel() > 0:
                        # Randomly pick one of the valid batch candidates
                        idx = candidates[torch.randint(candidates.numel(), (1,), device=device).item()]
                        
                        # Apply the candidate's batch statistics for this specific label
                        # (mu_src and std_src naturally contain the current batch's stats)
                        mu_par[b, l] = mu_src[idx, l]
                        std_par[b, l] = std_src[idx, l]
                        
                        # Mark this label as successfully paired so mixing applies
                        shared_mask[b, l] = 1.0

        else:
            # ── Batch-pairing fallback ────────────────────────────────────────
            if self.label_matched and domain_ids is not None:
                # Build a cross-domain, shared-label permutation internally.
                # batch_valid[i] is True only when a partner was found that
                # (a) belongs to a different domain AND (b) shares ≥1 label.
                # Samples without such a partner are excluded from mixing by
                # zeroing their rows in shared_mask below.
                perm_matched, batch_valid = build_label_matched_perm(y, domain_ids)
                perm_matched = perm_matched.to(device)
                batch_valid  = batch_valid.to(device)
            else:
                # No domain info or label-matching disabled: use supplied/random
                # permutation, treat all samples as valid.
                perm_matched = perm
                batch_valid  = torch.ones(B, dtype=torch.bool, device=device)

            feat_partner = feat[perm_matched]
            y_partner    = y[perm_matched]

            if self.uniform_attention:
                A_partner = (torch.ones(B, self.num_labels, H, W, device=device) / (H * W))
                A_partner = (A_partner * (y_partner > 0.5).float().unsqueeze(-1).unsqueeze(-1))
            else:
                A_partner = self.llam(feat_partner.detach(), y_partner)

            mu_par, std_par = _compute_per_label_stats(feat_partner, A_partner)

            # Labels shared between source and partner, restricted to samples
            # that actually received a valid cross-domain partner.
            shared_mask = ((y > 0.5) & (y_partner > 0.5)).float()
            shared_mask = shared_mask * batch_valid.float().unsqueeze(1)
            
        # Update the style bank with the current batch's statistics.
        if self.use_style_bank and self.style_bank is not None:
            # When domain_ids is None, store -1 as a sentinel; those entries
            # will never be eligible as cross-domain partners (since real domain
            # IDs are non-negative), so they contribute no false positives.
            doms = (domain_ids if domain_ids is not None
                    else torch.full((B,), -1, dtype=torch.long, device=device))
            self.style_bank.update(
                mu_src.detach(), std_src.detach(),
                label_mask.detach(), doms.detach())

        # ── AdaIN mixing ──────────────────────────────────────────────────────
        # shared_mask == 0  →  lam_g_full == 1  →  mu_mix == mu_src,
        # std_mix == std_src  →  AdaIN is identity  →  no style change.
        lam_exp    = lam if self.per_label_lambda else \
                     lam.unsqueeze(1).expand(B, self.num_labels)
        lam_g      = lam_exp * shared_mask
        lam_g_full = lam_g + (1.0 - shared_mask)

        lam3    = lam_g_full.unsqueeze(-1)
        mu_mix  = lam3 * mu_src  + (1-lam3) * mu_par
        std_mix = lam3 * std_src + (1-lam3) * std_par

        F_per = _adain_per_label(feat, A, mu_mix, std_mix, mu_src, std_src)

        if self.mix_weight < 1.0:
            slam   = lam_exp.mean(dim=1)
            F_glob = self._global_mixstyle(feat, perm, slam)
            F_aug  = self.mix_weight * F_per + (1 - self.mix_weight) * F_glob
        else:
            F_aug  = F_per

        return (F_aug, div_loss) if return_diversity_loss else F_aug


# ── Permutation builder ───────────────────────────────────────────────────────

# Optional seeded generator for the partner choice below. None (default) = fresh unseeded generator per call, as in the
# paper's runs; a study that needs paired seeds sets this to np.random.default_rng(seed) (see gradcam_perturb.py).
_PAIRING_RNG = None


def build_label_matched_perm(y: torch.Tensor,
                              domain_ids: torch.Tensor):
    """
    Cross-domain, shared-label permutation.

    For each sample i finds a partner j satisfying:
      (a) domain_ids[j] != domain_ids[i]   (different domain)
      (b) y[j] and y[i] share at least one positive label

    If no such j exists, valid[i] is False and perm[i] = i (self-pair).
    The caller gates mixing via shared_mask, so self-pairs produce no change.

    Returns:
        perm  : (B,) LongTensor
        valid : (B,) BoolTensor — True iff a valid partner was found
    """
    B      = y.shape[0]
    y_bin  = (y > 0.5).cpu().numpy()
    d_ids  = domain_ids.cpu().numpy()
    perm   = np.arange(B)
    valid  = np.zeros(B, dtype=bool)
    rng    = _PAIRING_RNG if _PAIRING_RNG is not None else np.random.default_rng()

    for i in range(B):
        cross   = np.where(d_ids != d_ids[i])[0]
        if len(cross) == 0:
            # All samples in the batch share the same domain — cannot mix.
            continue
        matched = [j for j in cross if np.any(y_bin[i] & y_bin[j])]
        if matched:
            perm[i]  = rng.choice(matched)
            valid[i] = True
        # else: cross-domain candidates exist but none share a label.
        # valid[i] stays False → no mixing for this sample.

    return (torch.tensor(perm,  dtype=torch.long),
            torch.tensor(valid, dtype=torch.bool))