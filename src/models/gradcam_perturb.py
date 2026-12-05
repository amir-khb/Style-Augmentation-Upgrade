"""
Attention-quality study for LD-EFDMix-GC: how much does the quality of the cached Grad-CAM maps matter?

`ld_efdmix_gc_perturb` is LD-EFDMix-GC (gradcam_ld.LDEFDMixGCModel, unchanged) whose Grad-CAM bank is built by the
function below instead of gradcam_ld.build_gradcam_bank. Everything downstream of the bank (look-up, top-K selection,
EFDMix mixing, warm-up, refresh schedule, partner pairing) is the LD-EFDMix-GC code, so the ONLY thing an arm of the study
changes is what is stored in the bank:

    attn_perturb        none | noise | permute | shift | blur | xsample | uniform      (default none)
    attn_perturb_level  noise: eps in [0,1] (fraction of the map that is white noise)
                        shift: displacement in map cells (28x28 map; one cell = 8 px)
                        blur : Gaussian sigma in map cells
    gc_flip_aligned     True -> maps are stored in canonical orientation and re-flipped to the training view at
                        look-up (needs gc_flip_aligned in train.py, which makes the dataset report its flips)
    gc_cam_stage        2 (default, as in LD-EFDMix-GC: layer2 output, 28x28) | 4 (final stage: layer4 output, 7x7)
    gc_log_agreement    True (default) -> per refresh, top-K overlap / rank correlation with the unperturbed map
    seed_pairing        True -> seed the in-batch partner choice (otherwise unseeded, so runs are not reproducible)

With attn_perturb: none the bank holds the same maps as LD-EFDMix-GC.

Perturbations act on the per-(sample, label) maps of PRESENT labels only (absent labels are zeroed at look-up anyway),
once per bank refresh, so a "bad bank" is fixed for a whole refresh interval, as it would be for a weak CAM method.
All maps stay non-negative and sum to 1 per (sample, label); the correctness mask ("valid") is left untouched.
"""
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import ld_mixstyle as _ldm
from .gradcam_ld import (GradCAMBank, LDEFDMixGCModel, _compute_gradcam_batch, _lookup_attention, _EPS)
from ..datasets.base_dataset import FLIP_BASE

PERTURBATIONS = ('none', 'noise', 'permute', 'shift', 'blur', 'xsample', 'uniform')


# ═══════════════════════════════════════════════════════════════════════════════
# Perturbations (pure tensor functions; unit-tested in tests/attn_perturb_tests.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _gaussian_blur(x, sigma):
    """x: (P, 1, H, W); separable Gaussian, reflect padding."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2.0 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x, (r, r, 0, 0), mode='reflect')
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, r, r), mode='reflect')
    return F.conv2d(x, k.view(1, 1, -1, 1))


def perturb_maps(A: torch.Tensor, present: torch.Tensor, kind: str, level: float,
                 gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    A       (B, L, H, W) non-negative maps, each (b, l) summing to 1 (or 0)
    present (B, L) bool — only these rows are modified
    Returns a new tensor of the same shape; rows of absent labels are returned unchanged.
    """
    if kind in (None, 'none'):
        return A
    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown attn_perturb '{kind}' (choose from {PERTURBATIONS})")
    B, L, H, W = A.shape
    N = H * W
    flat = A.reshape(B, L, N).float()

    if kind == 'uniform':
        out = torch.full_like(flat, 1.0 / N)

    elif kind == 'noise':
        if not 0.0 <= level <= 1.0:
            raise ValueError("noise level must be in [0, 1]")
        peak = flat.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        noise = torch.rand(B, L, N, generator=gen)
        out = (1.0 - level) * (flat / peak) + level * noise

    elif kind == 'permute':             # same values, random positions: localisation destroyed, marginal kept
        order = torch.rand(B, L, N, generator=gen).argsort(dim=-1)
        out = flat.gather(-1, order)

    elif kind == 'shift':               # whole map displaced by `level` cells in a random direction (circular)
        theta = torch.rand(B, L, generator=gen) * (2.0 * math.pi)
        dy = torch.round(level * torch.sin(theta)).long()
        dx = torch.round(level * torch.cos(theta)).long()
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        src_y = (yy.view(1, 1, H, W) - dy.view(B, L, 1, 1)) % H
        src_x = (xx.view(1, 1, H, W) - dx.view(B, L, 1, 1)) % W
        out = flat.gather(-1, (src_y * W + src_x).view(B, L, N))

    elif kind == 'blur':
        out = _gaussian_blur(flat.reshape(B * L, 1, H, W), float(level)).reshape(B, L, N)

    elif kind == 'xsample':             # right label, wrong image: map of the same label from another sample
        out = flat.clone()
        for l in range(L):
            rows = torch.nonzero(present[:, l]).flatten()
            n = rows.numel()
            if n < 2:
                continue
            k = int(torch.randint(1, n, (1,), generator=gen))
            out[rows, l] = flat[rows[(torch.arange(n) + k) % n], l]

    tot = out.sum(dim=-1, keepdim=True)
    out = out / tot.clamp_min(1e-12)
    out = torch.where(present.unsqueeze(-1), out, flat)
    return out.view(B, L, H, W)


# ═══════════════════════════════════════════════════════════════════════════════
# Map-quality statistics (how far is a perturbed map from the unperturbed Grad-CAM?)
# ═══════════════════════════════════════════════════════════════════════════════

def map_agreement(A_ref: torch.Tensor, A_new: torch.Tensor, sel: torch.Tensor, topk_ratio: float) -> Optional[Dict]:
    """
    Per selected (sample, label): fraction of the reference top-K locations that are also in the new top-K
    (K = topk_ratio * H*W, the locations LD-EFDMix-GC actually mixes) and the Spearman rank correlation.
    Returns sums so batches can be pooled: {'n', 'overlap_sum', 'spearman_sum', 'chance'}.
    """
    P = int(sel.sum())
    if P == 0:
        return None
    B, L, H, W = A_ref.shape
    N = H * W
    K = max(1, int(N * topk_ratio))
    r = A_ref.reshape(B, L, N)[sel].float()
    n = A_new.reshape(B, L, N)[sel].float()
    mr = torch.zeros(P, N).scatter_(1, r.topk(K, dim=-1).indices, 1.0)
    mn = torch.zeros(P, N).scatter_(1, n.topk(K, dim=-1).indices, 1.0)
    overlap = (mr * mn).sum(1) / K
    rr = r.argsort(-1).argsort(-1).float()
    rn = n.argsort(-1).argsort(-1).float()
    rr = rr - rr.mean(1, keepdim=True)
    rn = rn - rn.mean(1, keepdim=True)
    sp = (rr * rn).sum(1) / (rr.norm(dim=1) * rn.norm(dim=1)).clamp_min(1e-12)
    return {'n': P, 'overlap_sum': float(overlap.sum()), 'spearman_sum': float(sp.sum()), 'chance': K / N}


# ═══════════════════════════════════════════════════════════════════════════════
# Final-stage Grad-CAM (layer4 output; LD-EFDMix-GC itself uses stage 2)
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_gradcam_stage4(model, head, imgs, labels, device):
    """Same recipe as gradcam_ld._compute_gradcam_batch but at the layer4 output (B, L, 7, 7)."""
    B, L = imgs.shape[0], labels.shape[1]
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(imgs.to(device)))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    with torch.enable_grad():
        feat = x.detach().requires_grad_(True)
        logits = head(torch.flatten(model.avgpool(feat), 1))
        with torch.no_grad():
            pred = torch.sigmoid(logits.detach()) > 0.5
            gt = labels.to(device) > 0.5
            valid = (pred == gt) & gt
        Bt, Ct, Ht, Wt = feat.shape
        gcam = torch.zeros(B, L, Ht, Wt, device=device)
        for l in range(L):
            if (labels[:, l] > 0.5).any():
                g = torch.autograd.grad(logits[:, l].sum(), feat, retain_graph=True)[0].detach()
                alpha = g.mean(dim=[2, 3], keepdim=True)
                gcam[:, l] = F.relu((alpha * feat.detach()).sum(dim=1))
        del logits, feat
    flat = gcam.view(B, L, -1)
    flat = flat - flat.min(dim=-1, keepdim=True)[0]
    flat = flat / (flat.sum(dim=-1, keepdim=True) + _EPS)
    return flat.view(B, L, Ht, Wt).detach().cpu().float(), valid.cpu()


def _resize_renorm(A, size):
    """Bilinear resize + renormalise, exactly as gradcam_ld._lookup_attention does for a mismatched bank."""
    B, L = A.shape[:2]
    out = F.interpolate(A.reshape(B * L, 1, *A.shape[2:]), size=size, mode='bilinear', align_corners=False)
    out = out.reshape(B, L, -1)
    out = out / (out.sum(-1, keepdim=True) + _EPS)
    return out.view(B, L, *size)


# ═══════════════════════════════════════════════════════════════════════════════
# Flip handling
# ═══════════════════════════════════════════════════════════════════════════════

def decode_flips(sample_indices: torch.Tensor):
    """sample_indices = idx + FLIP_BASE * (2*h + v)  ->  (idx, h, v) as long / bool tensors."""
    si = sample_indices.long()
    code = si // FLIP_BASE
    return si % FLIP_BASE, (code // 2) % 2 == 1, code % 2 == 1


def apply_flips(A: torch.Tensor, h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Flip each (B, L, H, W) map along W where h, along H where v. An involution: apply twice = identity."""
    h = h.to(A.device).view(-1, 1, 1, 1)
    v = v.to(A.device).view(-1, 1, 1, 1)
    A = torch.where(h, A.flip(-1), A)
    return torch.where(v, A.flip(-2), A)


# ═══════════════════════════════════════════════════════════════════════════════
# Bank construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_perturbed_bank(model, loader, device, *, cam_stage=2, aligned=False, kind='none', level=0.0,
                         topk_ratio=0.5, gen=None, log_agreement=True):
    """Like gradcam_ld.build_gradcam_bank, plus (optional) flip alignment, perturbation and agreement statistics."""
    was_training = model.training
    model.eval()
    model.head.eval()
    bank = GradCAMBank()
    acc = {'n': 0, 'overlap_sum': 0.0, 'spearman_sum': 0.0, 'chance': None}
    n_zero = n_maps = n_samples = n_sparse = 0

    for imgs, labels, domain_ids, sample_indices in loader:
        if aligned:
            idx, fh, fv = decode_flips(sample_indices)
        else:
            idx = sample_indices.long()
        if cam_stage == 4:
            cam, valid = _compute_gradcam_stage4(model, model.head, imgs, labels, device)
        else:
            cam, valid = _compute_gradcam_batch(model, model.head, imgs, labels, device, 2)
        if aligned:
            cam = apply_flips(cam, fh, fv)          # back to canonical orientation (flips are involutions)
        present = labels > 0.5
        stored = valid.any(dim=1)                   # bank.update() keeps a sample iff any label is valid
        sel = present & stored.unsqueeze(1)

        ref = cam
        if cam_stage == 4 and log_agreement:        # compare with the stage-2 map LD-EFDMix-GC uses
            ref2, _ = _compute_gradcam_batch(model, model.head, imgs, labels, device, 2)
            if aligned:
                ref2 = apply_flips(ref2, fh, fv)
            ref = ref2
        out = perturb_maps(cam, present, kind, level, gen)
        if log_agreement:
            new_cmp = _resize_renorm(out, tuple(ref.shape[2:])) if cam_stage == 4 else out
            st = map_agreement(ref, new_cmp, sel, topk_ratio)
            if st is not None:
                acc['n'] += st['n']; acc['overlap_sum'] += st['overlap_sum']
                acc['spearman_sum'] += st['spearman_sum']; acc['chance'] = st['chance']
        flat_cam = cam.reshape(*cam.shape[:2], -1)
        K_ = max(1, int(flat_cam.shape[-1] * topk_ratio))
        n_zero += int(((flat_cam.sum(-1) < 1e-8) & sel).sum())
        # clean maps with fewer than K positive cells: their top-K contains zero-valued ties broken by index
        n_sparse += int((((flat_cam > 0).sum(-1) < K_) & sel).sum())
        n_maps += int(sel.sum())

        out_np, valid_np = out.numpy(), valid.numpy()
        dom_np, idx_np = domain_ids.cpu().numpy(), idx.numpy()
        for b in range(imgs.shape[0]):
            bank.update((int(dom_np[b]), int(idx_np[b])), out_np[b], valid_np[b])
        n_samples += imgs.shape[0]

    bank.finalize()
    if was_training:
        model.train()
        model.head.train()
    stats = {'n_maps': n_maps, 'n_zero_maps': n_zero, 'n_sparse_maps': n_sparse, 'n_bank': len(bank), 'n_seen': n_samples}
    if acc['n']:
        stats.update(topk_overlap=acc['overlap_sum'] / acc['n'], spearman=acc['spearman_sum'] / acc['n'],
                     chance_overlap=acc['chance'])
    return bank, stats


# ═══════════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════════

class LDEFDMixGCPerturb(LDEFDMixGCModel):
    METHOD = "ld_efdmix_gc_perturb"
    # train.py passes sample_indices only for methods named '*_gc' or models that set this flag; this name does not
    # end in '_gc', so without the flag every look-up would silently fall back to uniform maps (the Table VIII bug).
    needs_sample_indices = True
    # This class does its own flip handling (cfg gc_flip_aligned, default False) and overrides refresh/_get_attention, so
    # it must not inherit the base class's default-on flag: train.py would otherwise record flips the model never decodes.
    flip_aligned_bank = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.p_kind = cfg.get('attn_perturb', 'none')
        self.p_level = float(cfg.get('attn_perturb_level', 0.0))
        if self.p_kind not in PERTURBATIONS:
            raise ValueError(f"unknown attn_perturb '{self.p_kind}'")
        self.cam_stage = int(cfg.get('gc_cam_stage', 2))
        if self.cam_stage not in (2, 4):
            raise ValueError("gc_cam_stage must be 2 or 4")
        self.aligned = bool(cfg.get('gc_flip_aligned', False))
        self.log_agreement = bool(cfg.get('gc_log_agreement', True))
        # deterministic per run: train.py calls set_seed(seed) before the model is built
        base = int(np.random.randint(0, 2 ** 31 - 1))
        self._gen = torch.Generator().manual_seed(base)
        if cfg.get('seed_pairing', False):
            _ldm._PAIRING_RNG = np.random.default_rng(base ^ 0x5EED)
        self.attention_log = []
        self._calls = 0
        self._hits = 0
        self._lookup_log = []

    # -- schedule / bookkeeping -------------------------------------------------------------------------------------
    def update_schedule(self, epoch):
        super().update_schedule(epoch)
        self._lookup_log.append({'epoch': epoch, 'calls_so_far': self._calls, 'hits_so_far': self._hits})

    def refresh_gradcam(self, loader, device):
        print(f"  [GC-perturb] Refreshing bank (epoch {self._current_epoch}): stage={self.cam_stage} "
              f"aligned={self.aligned} perturb={self.p_kind}({self.p_level})")
        self.gradcam_bank.clear()
        self.gradcam_bank, stats = build_perturbed_bank(
            self, loader, device, cam_stage=self.cam_stage, aligned=self.aligned, kind=self.p_kind,
            level=self.p_level, topk_ratio=self.topk_ratio, gen=self._gen, log_agreement=self.log_agreement)
        stats['epoch'] = self._current_epoch
        self.attention_log.append(stats)
        if 'topk_overlap' in stats:
            print(f"  [GC-perturb] agreement with clean map: top-K overlap {stats['topk_overlap']:.3f} "
                  f"(chance {stats['chance_overlap']:.3f}), Spearman {stats['spearman']:.3f}")
        self._gc_ready = True
        self._last_refresh = self._current_epoch

    def extra_results(self):
        cfg = {'attn_perturb': self.p_kind, 'attn_perturb_level': self.p_level, 'gc_cam_stage': self.cam_stage,
               'gc_flip_aligned': self.aligned}
        return {'config': cfg, 'refresh_log': self.attention_log, 'lookup_log': self._lookup_log,
                'lookup_calls': self._calls, 'lookup_hits': self._hits}

    # -- look-up ----------------------------------------------------------------------------------------------------
    def _get_attention(self, feat, y, domain_ids, sample_indices):
        B, C, H, W = feat.shape
        if self._gc_ready and self.gradcam_bank.ready and sample_indices is not None:
            if self.aligned:
                idx, fh, fv = decode_flips(sample_indices)
            else:
                idx = sample_indices
            A, valid = _lookup_attention(self.gradcam_bank, domain_ids, idx, y, H, W, feat.device, self._nlabels)
            if self.aligned:
                A = apply_flips(A, fh, fv)          # canonical orientation -> this sample's training view
            dom = domain_ids.cpu().numpy()
            ii = idx.cpu().numpy()
            self._calls += B
            self._hits += sum(self.gradcam_bank.get((int(dom[b]), int(ii[b]))) is not None for b in range(B))
            return A, valid
        A = torch.ones(B, self._nlabels, H, W, device=feat.device) / (H * W)
        A = A * (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        return A, torch.ones(B, self._nlabels, dtype=torch.bool, device=feat.device)
