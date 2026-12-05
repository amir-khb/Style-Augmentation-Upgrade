"""
vis_utils.py — Shared utilities for visualization scripts.

Provides a ModelAdapter that gives uniform access to ResNet layers, heads,
LLAM modules, and GradCAM banks across all model architectures:
  - Old backbone-wrapping: BCEModel, LDMixStyleModel, MixStyleModel
  - New direct-attribute:  LDEFDMixModel, LDCSUModel, EFDMixModel, CSUModel
  - GradCAM-guided:        LDMixStyleGCModel, LDEFDMixGCModel, LDCSUGCModel
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

_EPS = 1e-8

# ── Method metadata ───────────────────────────────────────────────────────────

# Maps every method to its natural non-LD counterpart for comparison
COUNTERPART = {
    'ld_mixstyle':    'mixstyle',
    'ld_efdmix':      'efdmix',
    'ld_csu':         'csu',
    'ld_mixstyle_gc': 'mixstyle',
    'ld_efdmix_gc':   'efdmix',
    'ld_csu_gc':      'csu',
}

# Human-readable display names
DISPLAY_NAME = {
    'bce':            'BCE',
    'ld_mixstyle':    'LD-MixStyle',
    'ld_efdmix':      'LD-EFDMix',
    'ld_csu':         'LD-CSU',
    'ld_mixstyle_gc': 'LD-MixStyle-GC',
    'ld_efdmix_gc':   'LD-EFDMix-GC',
    'ld_csu_gc':      'LD-CSU-GC',
    'mixstyle':       'MixStyle',
    'efdmix':         'EFDMix',
    'csu':            'CSU',
}

ALL_LD_METHODS = [
    'ld_mixstyle', 'ld_efdmix', 'ld_csu',
    'ld_mixstyle_gc', 'ld_efdmix_gc', 'ld_csu_gc',
]


# ── Model Adapter ─────────────────────────────────────────────────────────────

class ModelAdapter:
    """
    Uniform interface to ResNet-50 layers and heads regardless of model type.

    Usage:
        adapter = ModelAdapter(model)
        feat = adapter.run_stem(x)        # conv1 → maxpool
        feat = adapter.run_layer(feat, 1)  # layer1
        feat = adapter.run_layer(feat, 2)  # layer2
        logits = adapter.run_from_layer(feat, 3)  # layer3 → layer4 → pool → head
        llam = adapter.get_llam(2)         # LLAM at layer 2 (or None)
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._type = self._detect_type(model)

    @staticmethod
    def _detect_type(model):
        if hasattr(model, 'backbone'):
            bb = model.backbone
            if hasattr(bb, 'features'):
                return 'plain_backbone'       # BCEModel
            else:
                return 'ldms_backbone'        # LDMixStyleModel, MixStyleModel
        elif hasattr(model, 'conv1') and hasattr(model, 'layer1'):
            return 'direct'                   # LD-EFDMix, LD-CSU, GC models, CSU, EFDMix
        else:
            raise TypeError(f"Cannot adapt model type: {type(model).__name__}")

    # ── Layer access ──────────────────────────────────────────────────────────

    def _get_attr(self, name):
        """Get a named attribute from the model or its backbone."""
        if self._type in ('ldms_backbone',):
            return getattr(self.model.backbone, name)
        elif self._type == 'plain_backbone':
            # ResNet50Plain stores everything in features Sequential
            # children order: conv1(0), bn1(1), relu(2), maxpool(3),
            # layer1(4), layer2(5), layer3(6), layer4(7), avgpool(8)
            idx_map = {'conv1': 0, 'bn1': 1, 'relu': 2, 'maxpool': 3,
                       'layer1': 4, 'layer2': 5, 'layer3': 6, 'layer4': 7,
                       'avgpool': 8}
            if name in idx_map:
                return list(self.model.backbone.features.children())[idx_map[name]]
            raise AttributeError(name)
        else:  # direct
            return getattr(self.model, name)

    @property
    def head(self):
        return self.model.head

    def run_stem(self, x):
        """conv1 → bn1 → relu → maxpool"""
        conv1   = self._get_attr('conv1')
        bn1     = self._get_attr('bn1')
        relu    = self._get_attr('relu')
        maxpool = self._get_attr('maxpool')
        return maxpool(relu(bn1(conv1(x))))

    def run_layer(self, feat, layer_idx):
        """Run a single ResNet layer (1-4)."""
        layer = self._get_attr(f'layer{layer_idx}')
        return layer(feat)

    def run_to_layer(self, x, layer_idx):
        """Run stem + layers 1..layer_idx."""
        feat = self.run_stem(x)
        for i in range(1, layer_idx + 1):
            feat = self.run_layer(feat, i)
        return feat

    def run_from_layer(self, feat, start_layer):
        """Run layers start_layer..4 → avgpool → flatten → head → logits."""
        x = feat
        for i in range(start_layer, 5):
            x = self.run_layer(x, i)
        avgpool = self._get_attr('avgpool')
        x = torch.flatten(avgpool(x), 1)
        return self.head(x)

    def run_pool_head(self, feat):
        """avgpool → flatten → head."""
        avgpool = self._get_attr('avgpool')
        return self.head(torch.flatten(avgpool(feat), 1))

    # ── LLAM access ───────────────────────────────────────────────────────────

    def get_llam(self, layer_idx):
        """Return LLAM module at layer_idx, or None if not available."""
        if self._type == 'ldms_backbone':
            bb = self.model.backbone
            # New-style backbone: mixers ModuleDict
            if hasattr(bb, 'mixers'):
                key = str(layer_idx)
                if key in bb.mixers:
                    mixer = bb.mixers[key]
                    if hasattr(mixer, 'llam') and mixer.llam is not None:
                        return mixer.llam
            # Legacy: ldms1, ldms2
            for attr_name in [f'ldms{layer_idx}', f'ldms_{layer_idx}']:
                if hasattr(bb, attr_name):
                    mod = getattr(bb, attr_name)
                    if hasattr(mod, 'llam') and mod.llam is not None:
                        return mod.llam
        elif self._type == 'direct' and hasattr(self.model, 'mixers'):
            key = str(layer_idx)
            if key in self.model.mixers:
                mixer = self.model.mixers[key]
                if hasattr(mixer, 'llam') and mixer.llam is not None:
                    return mixer.llam
        return None

    def has_llam(self):
        """True if the model has any LLAM modules."""
        return any(self.get_llam(i) is not None for i in range(1, 5))

    def has_gradcam_bank(self):
        """True if the model has a GradCAM bank (GC models)."""
        return hasattr(self.model, 'gradcam_bank')

    def get_gradcam_bank(self):
        if self.has_gradcam_bank():
            return self.model.gradcam_bank
        return None


# ── GradCAM computation ───────────────────────────────────────────────────────

def compute_gradcam(adapter: ModelAdapter, img_tensor: torch.Tensor,
                    label_vector: list, device: torch.device,
                    target_layer: int = 4):
    """
    Compute per-class GradCAM at the output of a specified ResNet layer.
    Works with any model through the ModelAdapter.

    Returns: (L, H, W) numpy float32, normalised to [0, 1] per label.
    """
    L = len(label_vector)

    with torch.no_grad():
        feat_d = adapter.run_to_layer(img_tensor.to(device), target_layer)

    with torch.enable_grad():
        feat = feat_d.detach().requires_grad_(True)
        x = feat
        for i in range(target_layer + 1, 5):
            x = adapter.run_layer(x, i)
        avgpool = adapter._get_attr('avgpool')
        x = torch.flatten(avgpool(x), 1)
        logits = adapter.head(x)

        B2, C2, H2, W2 = feat.shape
        gcam_maps = np.zeros((L, H2, W2), dtype=np.float32)
        for l in range(L):
            if label_vector[l] < 0.5:
                continue
            grad = torch.autograd.grad(
                logits[0, l], feat, retain_graph=True, create_graph=False
            )[0]
            weights = grad[0].mean(dim=[1, 2])
            cam = F.relu((weights.view(C2, 1, 1) * feat[0]).sum(dim=0))
            gcam_maps[l] = cam.detach().cpu().numpy()

    for l in range(L):
        mx = gcam_maps[l].max()
        if mx > _EPS:
            gcam_maps[l] /= mx
    return gcam_maps


# ── Per-label stats extraction ────────────────────────────────────────────────

def compute_per_label_stats_via_llam(adapter, feat, labels, layer_idx):
    """
    Compute attention-weighted per-label (mu, std) using LLAM.
    Returns: mu (B,L,C), std (B,L,C), or (None, None) if no LLAM.
    """
    llam = adapter.get_llam(layer_idx)
    if llam is None:
        print("failed to do llam per label")
        return None, None

    A = llam(feat, labels)
    B, L, H, W = A.shape
    C = feat.shape[1]
    A_flat    = A.view(B, L, -1)
    w_sum     = A_flat.sum(dim=2, keepdim=True) + _EPS
    feat_flat = feat.view(B, C, -1)

    mu   = torch.einsum('bln,bcn->blc', A_flat, feat_flat) / w_sum
    E_x2 = torch.einsum('bln,bcn->blc', A_flat, feat_flat.pow(2)) / w_sum
    var  = (E_x2 - mu.pow(2)).clamp(min=0.0)
    std  = (var + _EPS).sqrt()
    return mu, std


def compute_per_label_stats_via_gradcam(adapter, feat, labels, logits,
                                        layer_idx, device):
    """
    Compute GradCAM-based per-label (mu, std) at the given layer.
    Uses the classifier head's gradients (like GC models do at bank-build time).
    Returns: mu (B,L,C), std (B,L,C).
    """
    B, C, H, W = feat.shape
    L = labels.shape[1]

    with torch.enable_grad():
        feat_leaf = feat.detach().requires_grad_(True)
        # Re-run from this layer to get logits with gradient
        x = feat_leaf
        for i in range(layer_idx + 1, 5):
            x = adapter.run_layer(x, i)
        avgpool = adapter._get_attr('avgpool')
        x_flat  = torch.flatten(avgpool(x), 1)
        logits_g = adapter.head(x_flat)

        A = torch.zeros(B, L, H, W, device=device)
        for l in range(L):
            if (labels[:, l] > 0.5).any():
                g = torch.autograd.grad(
                    logits_g[:, l].sum(), feat_leaf,
                    retain_graph=True, create_graph=False
                )[0].detach()
                alpha = g.mean(dim=[2, 3], keepdim=True)
                A[:, l] = F.relu((alpha * feat_leaf.detach()).sum(dim=1))
        del logits_g, x, feat_leaf

    # Normalise to probability distribution
    A_flat = A.view(B, L, -1)
    A_flat = A_flat - A_flat.min(dim=-1, keepdim=True)[0]
    A_sum  = A_flat.sum(dim=-1, keepdim=True) + _EPS
    A_flat = A_flat / A_sum

    feat_flat = feat.view(B, C, -1)
    mu   = torch.einsum('bln,bcn->blc', A_flat, feat_flat) / (A_flat.sum(dim=2, keepdim=True) + _EPS)
    E_x2 = torch.einsum('bln,bcn->blc', A_flat, feat_flat.pow(2)) / (A_flat.sum(dim=2, keepdim=True) + _EPS)
    var  = (E_x2 - mu.pow(2)).clamp(min=0.0)
    std  = (var + _EPS).sqrt()
    return mu, std


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, method: str, device: torch.device):
    """Load any trained model from a checkpoint."""
    from src.models.models import build_model
    from src.utils.config_utils import load_config

    run_dir = '/'.join(checkpoint_path.split('/')[:-2])
    run_config = run_dir + '/config.yaml'

    import os
    if os.path.exists(run_config):
        cfg = load_config('configs/base_config.yaml', run_config)
    else:
        cfg = load_config('configs/base_config.yaml')

    model = build_model(method, cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, cfg


def resize_cam(cam, size=224):
    """Bilinear upsample a (H, W) numpy array to (size, size)."""
    t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)
    return t.squeeze().numpy()
