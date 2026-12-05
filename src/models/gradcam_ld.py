"""
GradCAM-Guided Label-Decoupled Style Augmentation (LD-*-GC).

Replaces the LLAM attention module with GradCAM-derived spatial attention:
instead of asking a weak 2-layer 1x1 convolution to discover where each label
is, we use the classifier's OWN gradient-based class activation maps.

Three model classes:
    LDMixStyleGCModel  — per-label AdaIN mixing       (ld_mixstyle_gc)
    LDEFDMixGCModel    — per-label sort-matching       (ld_efdmix_gc)
    LDCSUGCModel       — per-label correlated noise    (ld_csu_gc)
plus the LD-EFDMix-GC ablations of Table VIII (LDEFDMixGC_A2 ... _A8, end of file).

Design
------
1. A GradCAMBank stores per-sample, per-label spatial attention maps.
2. The bank is populated by running a GradCAM extraction pass over the training
   set at configurable intervals (default: every 5 epochs after warmup).
3. During training, per-label attention maps are looked up from the bank
   instead of computed by LLAM.
4. During warmup or when the bank is empty, global augmentation is used.

Advantages over LLAM:
  - Uses semantically meaningful localization from the classifier itself
  - No chicken-and-egg problem (attention quality improves as classifier improves)
  - No extra learnable parameters for localization
  - Attention maps are refreshed periodically as the classifier gets better

The models expect sample_indices in the forward call for bank lookup:
    forward(x, y, domain_ids, sample_indices)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from typing import Dict, Optional, Tuple

from .ld_mixstyle import build_label_matched_perm
from ..datasets.base_dataset import NUM_LABELS, FLIP_BASE

_EPS = 1e-6


# ═══════════════════════════════════════════════════════════════════════════════
# GradCAM Bank
# ═══════════════════════════════════════════════════════════════════════════════

class GradCAMBank:
    """
    CPU-side store of per-sample, per-label GradCAM spatial attention maps.

    Keys:    (domain_id: int, sample_local_idx: int)
    Values:  float16 ndarray (L, H, W), normalized sum-to-1 per label
    Valid:   bool ndarray (L,) — which labels have a usable entry
    """

    def __init__(self):
        self._maps:  Dict[Tuple[int, int], np.ndarray] = {}
        self._valid: Dict[Tuple[int, int], np.ndarray] = {}
        self._ready = False
        self._spatial_hw: Optional[Tuple[int, int]] = None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def spatial_hw(self) -> Optional[Tuple[int, int]]:
        return self._spatial_hw

    def clear(self):
        """Clear all entries (before a refresh)."""
        self._maps.clear()
        self._valid.clear()
        self._ready = False

    def update(self, key: Tuple[int, int],
               gcam_map: np.ndarray,    # (L, H, W) float32
               valid_mask: np.ndarray   # (L,) bool
               ) -> None:
        if valid_mask.any():
            self._maps[key]  = gcam_map.astype(np.float16)
            self._valid[key] = valid_mask
            if self._spatial_hw is None:
                self._spatial_hw = (gcam_map.shape[1], gcam_map.shape[2])

    def get(self, key: Tuple[int, int]
            ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if key not in self._maps:
            return None
        return self._maps[key], self._valid[key]

    def finalize(self) -> None:
        n = len(self._maps)
        n_pairs = int(sum(v.sum() for v in self._valid.values()))
        self._ready = True
        print(f"  [GradCAMBank] Ready: {n} samples, "
              f"{n_pairs} valid (sample, label) pairs.")

    def __len__(self) -> int:
        return len(self._maps)


# ═══════════════════════════════════════════════════════════════════════════════
# GradCAM extraction
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_gradcam_batch(model, head, imgs, labels, device, target_layer_idx=2):
    """
    Compute per-label GradCAM at the output of a specified ResNet layer.

    Args:
        model  : the model object (must have conv1, bn1, relu, maxpool,
                 layer1, layer2, layer3, layer4, avgpool)
        head   : the classification head
        imgs   : (B, 3, H, W)
        labels : (B, L) binary
        device : compute device
        target_layer_idx : which layer to compute GradCAM at (1=layer1, 2=layer2)

    Returns:
        gcam_maps  : (B, L, Ht, Wt) float32, normalized per (b, l), CPU
        valid_mask : (B, L) bool, CPU
    """
    B, L = imgs.shape[0], labels.shape[1]

    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(imgs.to(device)))))
        x = model.layer1(x)
        if target_layer_idx >= 2:
            x = model.layer2(x)

    feat_d = x  # detached features at target layer

    with torch.enable_grad():
        feat = feat_d.detach().requires_grad_(True)

        # Continue forward from here
        xr = feat
        if target_layer_idx < 2:
            xr = model.layer2(xr)
        xr = model.layer3(xr)
        xr = model.layer4(xr)
        xr = torch.flatten(model.avgpool(xr), 1)
        logits = head(xr)

        # Valid mask: present AND correctly predicted
        with torch.no_grad():
            probs = torch.sigmoid(logits.detach())
            pred  = probs > 0.5
            gt    = labels.to(device) > 0.5
            valid = (pred == gt) & gt   # (B, L) bool

        # Collect per-label gradients
        Bt, Ct, Ht, Wt = feat.shape
        gcam = torch.zeros(B, L, Ht, Wt, device=device)

        for l in range(L):
            if (labels[:, l] > 0.5).any():
                g = torch.autograd.grad(
                    logits[:, l].sum(), feat,
                    retain_graph=True, create_graph=False
                )[0].detach()                              # (B, C, H, W)
                alpha = g.mean(dim=[2, 3], keepdim=True)   # (B, C, 1, 1)
                cam   = F.relu((alpha * feat.detach()).sum(dim=1))  # (B, H, W)
                gcam[:, l] = cam

        del logits, xr, feat

    # Normalize to probability distribution per (b, l)
    gcam_flat = gcam.view(B, L, -1)
    gcam_flat = gcam_flat - gcam_flat.min(dim=-1, keepdim=True)[0]
    gcam_sum  = gcam_flat.sum(dim=-1, keepdim=True) + _EPS
    gcam_norm = (gcam_flat / gcam_sum).view(B, L, Ht, Wt)

    return gcam_norm.detach().cpu().float(), valid.cpu()


def _decode_flips(sample_indices):
    """sample_indices = idx + FLIP_BASE * (2*h + v)  ->  (idx, h, v).

    Datasets only encode flips when flip recording is on (base_dataset.enable_flip_recording); for plain indices the
    code is 0, so this returns (idx, False, False) and everything downstream behaves as if no flip happened.
    """
    si = sample_indices.long()
    code = si // FLIP_BASE
    return si % FLIP_BASE, (code // 2) % 2 == 1, code % 2 == 1


def _apply_flips(A, h, v):
    """Flip each (B, L, H, W) map along W where h and along H where v. An involution (apply twice = identity)."""
    h = h.to(A.device).view(-1, 1, 1, 1)
    v = v.to(A.device).view(-1, 1, 1, 1)
    A = torch.where(h, A.flip(-1), A)
    return torch.where(v, A.flip(-2), A)


def build_gradcam_bank(model, head, loader, device, target_layer_idx=2, aligned=False):
    """
    Run a full GradCAM extraction pass and return a populated GradCAMBank.

    The model and head are put in eval mode during extraction, then
    restored to train mode.

    aligned=True (flip-aligned bank): the loader's train transform flips images at random, so a map computed from a
    flipped image is un-flipped before it is stored (canonical orientation, keyed by the plain sample index);
    _GCModelBase._get_attention flips it back to each training view at look-up. Needs the train datasets to report
    their flips (flip recording, train.py); with plain indices it is a no-op.
    """
    was_training = model.training
    model.eval()
    head.eval()

    bank = GradCAMBank()
    n_batches = 0

    for batch in loader:
        imgs, labels, domain_ids, sample_indices = batch
        if aligned:
            sample_indices, flip_h, flip_v = _decode_flips(sample_indices)
        gcam_maps, valid_mask = _compute_gradcam_batch(
            model, head, imgs, labels, device, target_layer_idx
        )
        if aligned:
            gcam_maps = _apply_flips(gcam_maps, flip_h, flip_v)   # back to canonical orientation
        gcam_np  = gcam_maps.numpy()
        valid_np = valid_mask.numpy()
        dom_np   = domain_ids.cpu().numpy()
        idx_np   = sample_indices.cpu().numpy()

        for b in range(imgs.shape[0]):
            key = (int(dom_np[b]), int(idx_np[b]))
            bank.update(key, gcam_np[b], valid_np[b])

        n_batches += 1
        if n_batches % 50 == 0:
            print(f"    [GradCAM] Processed {n_batches} batches, "
                  f"{len(bank)} entries...")

    bank.finalize()

    if was_training:
        model.train()
        head.train()

    return bank


# ═══════════════════════════════════════════════════════════════════════════════
# Attention lookup helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _lookup_attention(bank: GradCAMBank, domain_ids, sample_indices,
                      labels, target_H, target_W, device, num_labels):
    """
    Look up cached GradCAM attention maps for a batch.

    Returns:
        A:     (B, L, target_H, target_W) attention maps
        valid: (B, L) bool — where bank had a valid entry
    """
    B = domain_ids.shape[0]
    A     = torch.ones(B, num_labels, target_H, target_W,
                       device=device) / (target_H * target_W)
    valid = torch.zeros(B, num_labels, dtype=torch.bool, device=device)

    for b in range(B):
        key   = (int(domain_ids[b].item()), int(sample_indices[b].item()))
        entry = bank.get(key)
        if entry is None:
            continue
        gcam_np, valid_np = entry
        gcam_t = torch.from_numpy(gcam_np.astype(np.float32)).to(device)
        # Resize if needed
        bH, bW = gcam_t.shape[1], gcam_t.shape[2]
        if bH != target_H or bW != target_W:
            gcam_t = F.interpolate(
                gcam_t.unsqueeze(0),
                size=(target_H, target_W), mode='bilinear',
                align_corners=False
            ).squeeze(0)
            # Renormalize after resize
            gf = gcam_t.view(num_labels, -1)
            gcam_t = (gf / (gf.sum(dim=-1, keepdim=True) + _EPS)).view(
                num_labels, target_H, target_W)
        A[b] = gcam_t
        valid[b] = torch.from_numpy(valid_np.astype(bool)).to(device)

    # Zero out absent labels
    label_present = (labels > 0.5).float().unsqueeze(-1).unsqueeze(-1)
    A = A * label_present

    return A, valid


# ═══════════════════════════════════════════════════════════════════════════════
# Per-label mixing primitives (attention-agnostic, shared by all 3 GC models)
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_per_label_stats(feat, A):
    """Attention-weighted per-label (mu, std). feat: (B,C,H,W), A: (B,L,H,W)."""
    B, C, H, W = feat.shape
    L = A.shape[1]
    A_flat    = A.view(B, L, -1)
    w_sum     = A_flat.sum(dim=2, keepdim=True) + _EPS
    feat_flat = feat.view(B, C, -1)
    mu      = torch.einsum('bln,bcn->blc', A_flat, feat_flat) / w_sum
    feat_sq = feat_flat.pow(2)
    E_x2    = torch.einsum('bln,bcn->blc', A_flat, feat_sq) / w_sum
    var     = (E_x2 - mu.pow(2)).clamp(min=0.0)
    return mu, (var + _EPS).sqrt()


def _adain_per_label(feat, A, mu_mix, std_mix, mu_src, std_src):
    """Attention-weighted per-label AdaIN recomposition."""
    B, C, H, W = feat.shape
    Z      = A.sum(dim=1, keepdim=True) + _EPS
    A_norm = A / Z
    F_aug  = (_EPS / Z) * feat
    for l in range(A.shape[1]):
        w_l    = A_norm[:, l:l+1]
        ms, ss = mu_src[:, l].view(B,C,1,1), std_src[:, l].view(B,C,1,1)
        mm, sm = mu_mix[:, l].view(B,C,1,1), std_mix[:, l].view(B,C,1,1)
        f_l    = sm * (feat - ms) / (ss + _EPS) + mm
        F_aug  = F_aug + w_l * f_l
    return F_aug


# ═══════════════════════════════════════════════════════════════════════════════
# Global (warmup) fallbacks
# ═══════════════════════════════════════════════════════════════════════════════

def _global_mixstyle(feat, feat_par, lam):
    B, C, H, W = feat.shape
    mu  = feat.mean(dim=[2,3], keepdim=True)
    std = (feat.var(dim=[2,3], keepdim=True) + _EPS).sqrt()
    mu_p  = feat_par.mean(dim=[2,3], keepdim=True)
    std_p = (feat_par.var(dim=[2,3], keepdim=True) + _EPS).sqrt()
    lam4 = lam.view(B, 1, 1, 1)
    mu_m  = lam4 * mu  + (1-lam4) * mu_p
    std_m = lam4 * std + (1-lam4) * std_p
    return std_m * (feat - mu) / (std + _EPS) + mu_m


def _global_efdmix(feat, feat_par, lam):
    B, C, H, W = feat.shape
    N = H * W
    F_flat = feat.view(B, C, N)
    P_flat = feat_par.view(B, C, N)
    lam3   = lam.view(B, 1, 1)
    s_sorted, s_idx = F_flat.sort(dim=-1)
    p_sorted, _     = P_flat.sort(dim=-1)
    mixed = lam3 * s_sorted + (1.0 - lam3) * p_sorted
    out   = torch.zeros_like(F_flat)
    out.scatter_(dim=-1, index=s_idx, src=mixed)
    return out.view(B, C, H, W)


def _global_csu(feat, beta):
    B, C, H, W = feat.shape
    mu  = feat.mean(dim=[2,3])
    std = (feat.var(dim=[2,3]) + _EPS).sqrt()
    eps_d = torch.randn_like(mu) * std
    eps_c = torch.randn(B, 1, device=feat.device) * std.mean(dim=1, keepdim=True)
    mu_t  = mu  + beta * (eps_d + eps_c)
    std_t = (std + beta * eps_d.abs()).clamp(min=_EPS)
    mu_o, std_o = mu.view(B,C,1,1), std.view(B,C,1,1)
    return std_t.view(B,C,1,1) * (feat - mu_o) / (std_o + _EPS) + mu_t.view(B,C,1,1)


# ═══════════════════════════════════════════════════════════════════════════════
# Shared model utilities
# ═══════════════════════════════════════════════════════════════════════════════

def _nlabels(cfg):
    return cfg.get('num_labels', NUM_LABELS)


def _parse_layers(val):
    if isinstance(val, (tuple, list)):
        return tuple(val)
    return tuple(map(int, str(val).split(',')))


class _MLCHead(nn.Module):
    def __init__(self, in_features, num_labels):
        super().__init__()
        self.fc = nn.Linear(in_features, num_labels)
    def forward(self, x):
        return self.fc(x)


class _GCModelBase(nn.Module):
    """
    Shared infrastructure for all GradCAM-guided LD models.
    Subclasses implement _per_label_augment().

    Flip-aligned bank (default ON; cfg gc_flip_aligned: false restores the old behaviour): the bank is built from
    the training loader, whose transform flips images at random. Without alignment a cached map was kept in the
    orientation of the flip drawn at refresh time and used for whatever flip the sample has later (matching 1 time
    in 4). With alignment, maps are stored un-flipped and re-flipped to the current view (see build_gradcam_bank,
    _get_attention). train.py reads this class attribute to switch flip recording on for the train datasets.
    """
    flip_aligned_bank = True

    def __init__(self, cfg):
        super().__init__()
        self.flip_aligned_bank = bool(cfg.get('gc_flip_aligned', type(self).flip_aligned_bank))
        self.div_loss_weight = cfg.get('div_loss_weight', 0.0)  # no LLAM → no div loss
        self.warmup_epochs   = cfg.get('warmup_epochs', 15)
        self.gc_refresh_interval = cfg.get('gc_refresh_interval', 5)
        self.mix_prob        = cfg.get('mix_prob', 0.5)
        self._nlabels        = _nlabels(cfg)

        # Build plain ResNet-50 backbone
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 \
                  if cfg.get('pretrained', True) else None
        base = tv_models.resnet50(weights=weights)
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool

        self.insert_layers = set(_parse_layers(
            cfg.get('resnet_insert_layers', '1,2')))
        # GradCAM is computed at the deepest layer
        self._gc_target_layer = 4

        self.head = _MLCHead(2048, self._nlabels)

        # GradCAM bank (populated by refresh_gradcam)
        self.gradcam_bank = GradCAMBank()
        self._current_epoch = 0
        self._gc_ready = False    # True once first bank is built
        self._last_refresh = -1   # epoch of last refresh

    def update_schedule(self, epoch):
        self._current_epoch = epoch

    def refresh_gradcam(self, loader, device):
        """
        Rebuild the GradCAM bank from scratch.  Called by train.py.
        """
        print(f"  [GC] Refreshing GradCAM bank (epoch {self._current_epoch})...")
        self.gradcam_bank.clear()
        self.gradcam_bank = build_gradcam_bank(
            self, self.head, loader, device, self._gc_target_layer,
            aligned=self.flip_aligned_bank
        )
        self._gc_ready = True
        self._last_refresh = self._current_epoch

    def should_refresh(self, epoch):
        """Check if a GradCAM refresh is due this epoch."""
        W = self.warmup_epochs
        if epoch < W:
            return False  # still in warmup
        if not self._gc_ready and epoch >= W:
            return True   # first refresh after warmup
        if self._gc_ready and self.gc_refresh_interval > 0:
            return (epoch - self._last_refresh) >= self.gc_refresh_interval
        return False

    def _get_attention(self, feat, y, domain_ids, sample_indices):
        """
        Get per-label attention maps.  If bank is ready, look up cached
        GradCAM maps; otherwise return uniform (will be unused in global mode).
        """
        B, C, H, W = feat.shape
        if self._gc_ready and self.gradcam_bank.ready and sample_indices is not None:
            if self.flip_aligned_bank:
                sample_indices, flip_h, flip_v = _decode_flips(sample_indices)
            A, valid = _lookup_attention(
                self.gradcam_bank, domain_ids, sample_indices,
                y, H, W, feat.device, self._nlabels
            )
            if self.flip_aligned_bank:
                A = _apply_flips(A, flip_h, flip_v)    # canonical orientation -> this sample's training view
            return A, valid
        else:
            # Fallback: uniform (for warmup / missing bank)
            A = torch.ones(B, self._nlabels, H, W,
                           device=feat.device) / (H * W)
            A = A * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
            valid = torch.ones(B, self._nlabels,
                               dtype=torch.bool, device=feat.device)
            return A, valid

    def _per_label_augment(self, feat, A_src, y, domain_ids, sample_indices,
                           perm):
        """Subclasses implement per-label augmentation logic."""
        raise NotImplementedError

    def _global_augment(self, feat, perm):
        """Subclasses implement global (warmup) augmentation."""
        raise NotImplementedError

    def _apply_aug_at_layer(self, feat, y, domain_ids, sample_indices, perm):
        """Apply augmentation at an insertion point."""
        if not self.training or y is None:
            return feat

        if self.mix_prob < 1.0 and torch.rand(1).item() > self.mix_prob:
            return feat

        # Warmup or bank not ready → global augmentation
        in_warmup = self._current_epoch < self.warmup_epochs
        if in_warmup or not self._gc_ready:
            return self._global_augment(feat, perm)

        # Per-label augmentation with GradCAM attention
        return self._per_label_augment(feat, y, domain_ids, sample_indices, perm)

    def forward(self, x, y=None, domain_ids=None, sample_indices=None):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        B = x.shape[0]
        device = x.device
        perm = torch.randperm(B, device=device) if self.training else None

        x = self.layer1(x)
        if 1 in self.insert_layers:
            x = self._apply_aug_at_layer(x, y, domain_ids, sample_indices, perm)

        x = self.layer2(x)
        if 2 in self.insert_layers:
            x = self._apply_aug_at_layer(x, y, domain_ids, sample_indices, perm)

        x = self.layer3(x)
        if 3 in self.insert_layers:
            x = self._apply_aug_at_layer(x, y, domain_ids, sample_indices, perm)

        x = self.layer4(x)
        if 4 in self.insert_layers:
            x = self._apply_aug_at_layer(x, y, domain_ids, sample_indices, perm)

        x = torch.flatten(self.avgpool(x), 1)
        logits = self.head(x)

        # GC models have no LLAM → no diversity loss by default.
        # Return tuple for API consistency with LD models.
        if self.training and y is not None and self.div_loss_weight > 0:
            return logits, logits.new_zeros(1)
        return logits

    def get_features(self, x):
        self.eval()
        with torch.no_grad():
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer4(self.layer3(x))
            return torch.flatten(self.avgpool(x), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# LD-MixStyle-GC
# ═══════════════════════════════════════════════════════════════════════════════

class LDMixStyleGCModel(_GCModelBase):
    """
    LD-MixStyle with GradCAM attention (no LLAM).

    Per-label AdaIN mixing using cached GradCAM maps for spatial decomposition.
    Uses batch-level label-matched pairing (no style bank — GradCAM provides
    sufficient localization quality to not need the bank's diversity).
    """
    METHOD = "ld_mixstyle_gc"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.alpha = cfg.get('alpha', 0.4)

    def _global_augment(self, feat, perm):
        B = feat.shape[0]
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B,)).to(feat.device)
        return _global_mixstyle(feat, feat[perm], lam)

    def _per_label_augment(self, feat, y, domain_ids, sample_indices, perm):
        B, C, H, W = feat.shape
        device = feat.device

        A_src, _ = self._get_attention(feat, y, domain_ids, sample_indices)

        # Label-matched cross-domain pairing
        if domain_ids is not None:
            perm_m, valid = build_label_matched_perm(y, domain_ids)
            perm_m = perm_m.to(device)
            valid  = valid.to(device)
        else:
            perm_m = perm
            valid  = torch.ones(B, dtype=torch.bool, device=device)

        feat_par = feat[perm_m]
        y_par    = y[perm_m]
        dom_par  = domain_ids[perm_m] if domain_ids is not None else None
        si_par   = sample_indices[perm_m] if sample_indices is not None else None

        # Partner attention from PARTNER's GradCAM maps
        A_par, _ = self._get_attention(feat_par, y_par, dom_par, si_par)

        mu_src, std_src = _compute_per_label_stats(feat, A_src)
        mu_par, std_par = _compute_per_label_stats(feat_par, A_par)

        shared_mask = ((y > 0.5) & (y_par > 0.5)).float()
        shared_mask = shared_mask * valid.float().unsqueeze(1)

        # Per-label lambda
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B, self._nlabels)).to(device)

        lam_g      = lam * shared_mask
        lam_g_full = lam_g + (1.0 - shared_mask)
        lam3       = lam_g_full.unsqueeze(-1)

        mu_mix  = lam3 * mu_src  + (1-lam3) * mu_par
        std_mix = lam3 * std_src + (1-lam3) * std_par

        return _adain_per_label(feat, A_src, mu_mix, std_mix, mu_src, std_src)


# ═══════════════════════════════════════════════════════════════════════════════
# LD-EFDMix-GC
# ═══════════════════════════════════════════════════════════════════════════════

class LDEFDMixGCModel(_GCModelBase):
    """
    LD-EFDMix with GradCAM attention (no LLAM).

    Per-label dual-attention top-K sort-matching using cached GradCAM maps.
    Source features are gathered at source's GradCAM top-K locations;
    partner features at partner's GradCAM top-K locations.
    """
    METHOD = "ld_efdmix_gc"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.alpha     = cfg.get('alpha', 0.4)
        self.topk_ratio = cfg.get('topk_ratio', 0.5)

    def _global_augment(self, feat, perm):
        B = feat.shape[0]
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B,)).to(feat.device)
        return _global_efdmix(feat, feat[perm], lam)

    def _per_label_augment(self, feat, y, domain_ids, sample_indices, perm):
        B, C, H, W = feat.shape
        N = H * W
        K = max(1, int(N * self.topk_ratio))
        device = feat.device

        A_src, _ = self._get_attention(feat, y, domain_ids, sample_indices)

        # Label-matched pairing
        if domain_ids is not None:
            perm_m, valid = build_label_matched_perm(y, domain_ids)
            perm_m = perm_m.to(device)
            valid  = valid.to(device)
        else:
            perm_m = perm
            valid  = torch.ones(B, dtype=torch.bool, device=device)

        feat_par = feat[perm_m]
        y_par    = y[perm_m]
        dom_par  = domain_ids[perm_m] if domain_ids is not None else None
        si_par   = sample_indices[perm_m] if sample_indices is not None else None

        # Partner's GradCAM attention
        A_par, _ = self._get_attention(feat_par, y_par, dom_par, si_par)

        shared_mask = ((y > 0.5) & (y_par > 0.5)).float()
        shared_mask = shared_mask * valid.float().unsqueeze(1)

        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B, self._nlabels)).to(device)

        F_flat     = feat.view(B, C, N)
        P_flat     = feat_par.view(B, C, N)
        A_src_flat = A_src.view(B, self._nlabels, N)
        A_par_flat = A_par.view(B, self._nlabels, N)

        Z_flat = A_src_flat.sum(dim=1, keepdim=True) + _EPS
        F_aug_flat = F_flat.clone()                              # ONE clone

        for l in range(self._nlabels):
            _, topk_s = A_src_flat[:, l].topk(K, dim=-1)
            topk_s_exp = topk_s.unsqueeze(1).expand(B, C, K)
            F_sel = torch.gather(F_flat, dim=-1, index=topk_s_exp)

            _, topk_p = A_par_flat[:, l].topk(K, dim=-1)
            topk_p_exp = topk_p.unsqueeze(1).expand(B, C, K)
            P_sel = torch.gather(P_flat, dim=-1, index=topk_p_exp)

            s_sorted, s_idx = F_sel.sort(dim=-1)
            p_sorted, _     = P_sel.sort(dim=-1)

            lam_l = lam[:, l].view(B, 1, 1)
            sm_l  = shared_mask[:, l].view(B, 1, 1)
            lam_eff = lam_l * sm_l + (1.0 - sm_l)

            mixed_sorted = lam_eff * s_sorted + (1.0 - lam_eff) * p_sorted

            F_mixed_sel = torch.zeros_like(F_sel)
            F_mixed_sel.scatter_(dim=-1, index=s_idx, src=mixed_sorted)

            delta = F_mixed_sel - F_sel
            a_topK = torch.gather(A_src_flat[:, l:l+1], dim=-1,
                                  index=topk_s.unsqueeze(1))
            Z_topK = torch.gather(Z_flat, dim=-1,
                                  index=topk_s.unsqueeze(1))
            F_aug_flat.scatter_add_(dim=-1, index=topk_s_exp,
                                    src=(a_topK / Z_topK) * delta)

        return F_aug_flat.view(B, C, H, W)


# ═══════════════════════════════════════════════════════════════════════════════
# LD-CSU-GC
# ═══════════════════════════════════════════════════════════════════════════════

class LDCSUGCModel(_GCModelBase):
    """
    LD-CSU with GradCAM attention (no LLAM).

    Per-label correlated Gaussian perturbation using cached GradCAM maps
    for attention-weighted statistics.  No partner needed.
    """
    METHOD = "ld_csu_gc"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.beta = cfg.get('csu_beta', 0.3)

    def _global_augment(self, feat, perm):
        return _global_csu(feat, self.beta)

    def _per_label_augment(self, feat, y, domain_ids, sample_indices, perm):
        B, C, H, W = feat.shape
        device = feat.device

        A_src, _ = self._get_attention(feat, y, domain_ids, sample_indices)

        mu_src, std_src = _compute_per_label_stats(feat, A_src)

        label_mask = (y > 0.5).float()

        # Per-label correlated perturbation
        eps_diag   = torch.randn(B, self._nlabels, C, device=device) * std_src
        std_mean   = std_src.mean(dim=-1, keepdim=True)
        eps_common = torch.randn(B, self._nlabels, 1, device=device) * std_mean

        mu_new  = mu_src  + self.beta * (eps_diag + eps_common)
        std_new = (std_src + self.beta * eps_diag.abs()).clamp(min=_EPS)

        # Zero out perturbation for absent labels
        lm3 = label_mask.unsqueeze(-1)
        mu_new  = lm3 * mu_new  + (1.0 - lm3) * mu_src
        std_new = lm3 * std_new + (1.0 - lm3) * std_src

        return _adain_per_label(feat, A_src, mu_new, std_new, mu_src, std_src)


# ═══════════════════════════════════════════════════════════════════════════════
# ABLATIONS of LD-EFDMix-GC (Table VIII)
#
# Naming:  ld_efdmix_gc_{ablation_tag}
#   a2_no_matched    — random pairing instead of label-matched pairing
#   a3_shared_lambda — single λ for all labels
#   a4_no_warmup     — per-label from epoch 0
#   a5_uniform       — uniform 1/(H×W) attention instead of Grad-CAM
#   a7_no_refresh    — build the bank once, never refresh
#   a8_no_topk       — top-K ratio ρ = 1
# ═══════════════════════════════════════════════════════════════════════════════

# ── helpers to override _get_attention / _per_label_augment selectively ──────

class _UniformAttentionMixin:
    """Forces uniform attention regardless of bank state."""
    def _get_attention(self, feat, y, domain_ids, sample_indices):
        B, C, H, W = feat.shape
        A = torch.ones(B, self._nlabels, H, W,
                       device=feat.device) / (H * W)
        A = A * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        valid = torch.ones(B, self._nlabels,
                           dtype=torch.bool, device=feat.device)
        return A, valid


class _NoRefreshMixin:
    """Build bank once at warmup boundary, never refresh again."""
    def should_refresh(self, epoch):
        if self._gc_ready:
            return False
        return epoch >= self.warmup_epochs


# ── EFDMix-GC ablations ─────────────────────────────────────────────────────

class LDEFDMixGC_A2(LDEFDMixGCModel):
    """EFDMix-GC with random pairing."""
    METHOD = "ld_efdmix_gc_a2_no_matched"
    def _per_label_augment(self, feat, y, domain_ids, sample_indices, perm):
        B, C, H, W = feat.shape; N = H * W; device = feat.device
        K = max(1, int(N * self.topk_ratio))
        A_src, _ = self._get_attention(feat, y, domain_ids, sample_indices)
        perm_m = perm if perm is not None else torch.randperm(B, device=device)
        valid = torch.ones(B, dtype=torch.bool, device=device)
        feat_par = feat[perm_m]; y_par = y[perm_m]
        dom_par = domain_ids[perm_m] if domain_ids is not None else None
        si_par  = sample_indices[perm_m] if sample_indices is not None else None
        A_par, _ = self._get_attention(feat_par, y_par, dom_par, si_par)
        shared_mask = ((y > 0.5) & (y_par > 0.5)).float()
        shared_mask = shared_mask * valid.float().unsqueeze(1)
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B, self._nlabels)).to(device)
        F_flat = feat.view(B, C, N); P_flat = feat_par.view(B, C, N)
        A_src_flat = A_src.view(B, self._nlabels, N)
        A_par_flat = A_par.view(B, self._nlabels, N)
        Z_flat = A_src_flat.sum(dim=1, keepdim=True) + _EPS
        F_aug_flat = F_flat.clone()
        for l in range(self._nlabels):
            _, topk_s = A_src_flat[:, l].topk(K, dim=-1)
            topk_s_exp = topk_s.unsqueeze(1).expand(B, C, K)
            F_sel = torch.gather(F_flat, dim=-1, index=topk_s_exp)
            _, topk_p = A_par_flat[:, l].topk(K, dim=-1)
            topk_p_exp = topk_p.unsqueeze(1).expand(B, C, K)
            P_sel = torch.gather(P_flat, dim=-1, index=topk_p_exp)
            s_sorted, s_idx = F_sel.sort(dim=-1); p_sorted, _ = P_sel.sort(dim=-1)
            lam_l = lam[:, l].view(B, 1, 1)
            sm_l = shared_mask[:, l].view(B, 1, 1)
            lam_eff = lam_l * sm_l + (1.0 - sm_l)
            mixed = lam_eff * s_sorted + (1.0 - lam_eff) * p_sorted
            F_ms = torch.zeros_like(F_sel); F_ms.scatter_(dim=-1, index=s_idx, src=mixed)
            delta = F_ms - F_sel
            a_tK = torch.gather(A_src_flat[:, l:l+1], dim=-1, index=topk_s.unsqueeze(1))
            Z_tK = torch.gather(Z_flat, dim=-1, index=topk_s.unsqueeze(1))
            F_aug_flat.scatter_add_(dim=-1, index=topk_s_exp, src=(a_tK / Z_tK) * delta)
        return F_aug_flat.view(B, C, H, W)


class LDEFDMixGC_A3(LDEFDMixGCModel):
    """EFDMix-GC with shared lambda."""
    METHOD = "ld_efdmix_gc_a3_shared_lambda"
    def _per_label_augment(self, feat, y, domain_ids, sample_indices, perm):
        B, C, H, W = feat.shape; N = H * W; device = feat.device
        K = max(1, int(N * self.topk_ratio))
        A_src, _ = self._get_attention(feat, y, domain_ids, sample_indices)
        if domain_ids is not None:
            perm_m, valid = build_label_matched_perm(y, domain_ids)
            perm_m = perm_m.to(device); valid = valid.to(device)
        else:
            perm_m = perm; valid = torch.ones(B, dtype=torch.bool, device=device)
        feat_par = feat[perm_m]; y_par = y[perm_m]
        dom_par = domain_ids[perm_m] if domain_ids is not None else None
        si_par  = sample_indices[perm_m] if sample_indices is not None else None
        A_par, _ = self._get_attention(feat_par, y_par, dom_par, si_par)
        shared_mask = ((y > 0.5) & (y_par > 0.5)).float()
        shared_mask = shared_mask * valid.float().unsqueeze(1)
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam_scalar = dist.sample((B,)).to(device)  # shared
        lam = lam_scalar.unsqueeze(1).expand(B, self._nlabels)
        F_flat = feat.view(B, C, N); P_flat = feat_par.view(B, C, N)
        A_src_flat = A_src.view(B, self._nlabels, N)
        A_par_flat = A_par.view(B, self._nlabels, N)
        Z_flat = A_src_flat.sum(dim=1, keepdim=True) + _EPS
        F_aug_flat = F_flat.clone()
        for l in range(self._nlabels):
            _, topk_s = A_src_flat[:, l].topk(K, dim=-1)
            topk_s_exp = topk_s.unsqueeze(1).expand(B, C, K)
            F_sel = torch.gather(F_flat, dim=-1, index=topk_s_exp)
            _, topk_p = A_par_flat[:, l].topk(K, dim=-1)
            topk_p_exp = topk_p.unsqueeze(1).expand(B, C, K)
            P_sel = torch.gather(P_flat, dim=-1, index=topk_p_exp)
            s_sorted, s_idx = F_sel.sort(dim=-1); p_sorted, _ = P_sel.sort(dim=-1)
            lam_l = lam[:, l].view(B, 1, 1)
            sm_l = shared_mask[:, l].view(B, 1, 1)
            lam_eff = lam_l * sm_l + (1.0 - sm_l)
            mixed = lam_eff * s_sorted + (1.0 - lam_eff) * p_sorted
            F_ms = torch.zeros_like(F_sel); F_ms.scatter_(dim=-1, index=s_idx, src=mixed)
            delta = F_ms - F_sel
            a_tK = torch.gather(A_src_flat[:, l:l+1], dim=-1, index=topk_s.unsqueeze(1))
            Z_tK = torch.gather(Z_flat, dim=-1, index=topk_s.unsqueeze(1))
            F_aug_flat.scatter_add_(dim=-1, index=topk_s_exp, src=(a_tK / Z_tK) * delta)
        return F_aug_flat.view(B, C, H, W)


class LDEFDMixGC_A4(LDEFDMixGCModel):
    METHOD = "ld_efdmix_gc_a4_no_warmup"
    def __init__(self, cfg):
        cfg = dict(cfg); cfg['warmup_epochs'] = 0; super().__init__(cfg)


class LDEFDMixGC_A5(_UniformAttentionMixin, LDEFDMixGCModel):
    METHOD = "ld_efdmix_gc_a5_uniform"


class LDEFDMixGC_A7(_NoRefreshMixin, LDEFDMixGCModel):
    METHOD = "ld_efdmix_gc_a7_no_refresh"

class LDEFDMixGC_A8(LDEFDMixGCModel):
    METHOD = "ld_efdmix_gc_a8_no_topk"
    def __init__(self, cfg):
        cfg = dict(cfg); cfg['topk_ratio'] = 1.0; super().__init__(cfg)
