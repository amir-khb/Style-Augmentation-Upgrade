"""
Model zoo and factory (`build_model`) for the multi-label DG experiments. Every model is ResNet-50 (ImageNet).

Baselines:   bce (ERM), mixstyle, efdmix, csu, swad (plain model; weight averaging in train.py), oracle (within-domain)
Proposed, LLAM attention:     ld_mixstyle, ld_efdmix, ld_csu
Proposed, Grad-CAM attention: ld_mixstyle_gc, ld_efdmix_gc, ld_csu_gc            (gradcam_ld.py)
Table VIII ablations:         ld_efdmix_gc_a{2,3,4,5,7,8}_*  (gradcam_ld.py), a6_no_bank (LD-MixStyle without style bank)
Attention-quality study:      ld_efdmix_gc_perturb                                (gradcam_perturb.py)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .backbone import ResNet50LDMixStyle, ResNet50Plain
from .efdmix import EFDMixModule
from .ld_efdmix import LDEFDMix
from .ld_csu import LDCSU
from ..datasets.base_dataset import NUM_LABELS as _DEFAULT_NUM_LABELS
from .gradcam_ld import (LDMixStyleGCModel, LDEFDMixGCModel, LDCSUGCModel,
                         LDEFDMixGC_A2, LDEFDMixGC_A3, LDEFDMixGC_A4,
                         LDEFDMixGC_A5, LDEFDMixGC_A7, LDEFDMixGC_A8)
from .gradcam_perturb import LDEFDMixGCPerturb


def _nlabels(cfg: dict) -> int:
    return int(cfg.get('num_labels', _DEFAULT_NUM_LABELS))

def _parse_layers(val):
    """Helper to convert string '1,2' to tuple (1, 2)."""
    if isinstance(val, (tuple, list)): return tuple(val)
    return tuple(map(int, str(val).split(',')))


class MLCHead(nn.Module):
    def __init__(self, feat_dim: int, num_labels: int):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_labels)

    def forward(self, x):
        return self.fc(x)


class LDMixStyleModel(nn.Module):
    METHOD = "ld_mixstyle"

    def __init__(self, cfg):
        super().__init__()
        self.div_loss_weight = cfg.get('div_loss_weight', 0.1)
        self.backbone = ResNet50LDMixStyle(
            num_labels        = _nlabels(cfg),
            alpha             = cfg.get('alpha', 0.4),
            mix_prob          = cfg.get('mix_prob', 0.5),
            temperature       = cfg.get('llam_temperature', 2.0),
            bank_size         = cfg.get('bank_size', 128),
            use_llam          = True,
            label_matched     = True,
            per_label_lambda  = True,
            uniform_attention = False,
            warmup_epochs     = cfg.get('warmup_epochs', 15),
            pretrained        = cfg.get('pretrained', True),
            insert_after_layers=_parse_layers(cfg.get('resnet_insert_layers', '1,2'))
        )
        self.head = MLCHead(2048, _nlabels(cfg))

    def forward(self, x, y=None, domain_ids=None):
        if self.training and y is not None and self.div_loss_weight > 0:
            feats, div_loss = self.backbone(x, y, domain_ids,
                                            return_diversity_loss=True)
            return self.head(feats), div_loss
        feats = self.backbone(x, y, domain_ids)
        return self.head(feats)

    def update_schedule(self, epoch):
        self.backbone.update_mixstyle_schedule(epoch)

    def get_features(self, x):
        self.eval()
        with torch.no_grad():
            return self.backbone(x)


class A6NoStyleBank(nn.Module):
    METHOD = "a6_no_bank"

    def __init__(self, cfg):
        super().__init__()
        self.div_loss_weight = cfg.get('div_loss_weight', 0.1)
        self.backbone = ResNet50LDMixStyle(
            num_labels=_nlabels(cfg), alpha=cfg.get('alpha', 0.4),
            mix_prob=cfg.get('mix_prob', 0.5),
            temperature=cfg.get('llam_temperature', 2.0),
            use_llam=True, label_matched=True, per_label_lambda=True,
            uniform_attention=False, warmup_epochs=cfg.get('warmup_epochs', 15),
            use_style_bank=False, pretrained=cfg.get('pretrained', True),
            insert_after_layers=_parse_layers(cfg.get('resnet_insert_layers', '1,2'))
        )
        self.head = MLCHead(2048, _nlabels(cfg))

    def forward(self, x, y=None, domain_ids=None):
        if self.training and y is not None and self.div_loss_weight > 0:
            feats, div_loss = self.backbone(x, y, domain_ids, return_diversity_loss=True)
            return self.head(feats), div_loss
        return self.head(self.backbone(x, y, domain_ids))

    def update_schedule(self, epoch):
        self.backbone.update_mixstyle_schedule(epoch)


class BCEModel(nn.Module):
    METHOD = "bce"
    def __init__(self, cfg):
        super().__init__()
        self.backbone = ResNet50Plain(pretrained=cfg.get('pretrained', True))
        self.head = MLCHead(2048, _nlabels(cfg))
    def forward(self, x, y=None, domain_ids=None):
        return self.head(self.backbone(x))
    def update_schedule(self, epoch): pass


class MixStyleModel(nn.Module):
    METHOD = "mixstyle"
    def __init__(self, cfg):
        super().__init__()
        self.backbone = ResNet50LDMixStyle(
            num_labels=_nlabels(cfg), alpha=cfg.get('alpha', 0.4),
            mix_prob=cfg.get('mix_prob', 0.5), temperature=1.0,
            use_llam=False, label_matched=False, per_label_lambda=False,
            uniform_attention=False, warmup_epochs=0,
            use_style_bank=False, pretrained=cfg.get('pretrained', True),
            insert_after_layers=_parse_layers(cfg.get('resnet_insert_layers', '1,2')),
            method = "mixstyle"
        )
        for m in self.backbone._ld_modules:
            m.set_global_mode(True); m.set_mix_weight(0.0)
        self.head = MLCHead(2048, _nlabels(cfg))

    def forward(self, x, y=None, domain_ids=None):
        return self.head(self.backbone(x, y, domain_ids))

    def update_schedule(self, epoch):
        for m in self.backbone._ld_modules:
            m.set_global_mode(True); m.set_mix_weight(0.0)

class CSUModel(nn.Module):
    METHOD = "csu"
    _EPS   = 1e-6
    def __init__(self, cfg):
        super().__init__()
        self.beta     = cfg.get('csu_beta',  0.3)
        self.mix_prob = cfg.get('mix_prob',  0.5)
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 \
                  if cfg.get('pretrained', True) else None
        base          = tv_models.resnet50(weights=weights)
        self.conv1    = base.conv1
        self.bn1      = base.bn1
        self.relu     = base.relu
        self.maxpool  = base.maxpool
        self.layer1   = base.layer1
        self.layer2   = base.layer2
        self.layer3   = base.layer3
        self.layer4   = base.layer4
        self.avgpool  = base.avgpool
        self.head     = MLCHead(2048, _nlabels(cfg))

    def _perturb(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.mix_prob: return x
        B, C, H, W = x.shape
        mu  = x.mean(dim=[2, 3])                            
        std = (x.var(dim=[2, 3]) + self._EPS).sqrt()        
        eps_diag = torch.randn_like(mu) * std               
        eps_common = torch.randn(B, 1, device=x.device) * std.mean(dim=1, keepdim=True)
        mu_tilde  = mu  + self.beta * (eps_diag + eps_common)
        std_tilde = (std + self.beta * eps_diag.abs()).clamp(min=self._EPS)
        mu_tilde  = mu_tilde .view(B, C, 1, 1)
        std_tilde = std_tilde.view(B, C, 1, 1)
        mu_orig   = mu .view(B, C, 1, 1)
        std_orig  = std.view(B, C, 1, 1)
        return std_tilde * (x - mu_orig) / (std_orig + self._EPS) + mu_tilde

    def forward(self, x, y=None, domain_ids=None):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self._perturb(self.layer1(x))
        x = self._perturb(self.layer2(x))
        x = self.layer4(self.layer3(x))
        x = torch.flatten(self.avgpool(x), 1)
        return self.head(x)
    def update_schedule(self, epoch): pass

class EFDMixModel(nn.Module):
    METHOD = "efdmix"
    def __init__(self, cfg):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 \
                  if cfg.get('pretrained', True) else None
        base         = tv_models.resnet50(weights=weights)
        self.conv1   = base.conv1;    self.bn1     = base.bn1
        self.relu    = base.relu;     self.maxpool = base.maxpool
        self.layer1  = base.layer1;   self.layer2  = base.layer2
        self.layer3  = base.layer3;   self.layer4  = base.layer4
        self.avgpool = base.avgpool
        alpha    = cfg.get('alpha', 0.4)
        mix_prob = cfg.get('mix_prob', 0.5)
        self.efdmix1 = EFDMixModule(alpha=alpha, mix_prob=mix_prob)
        self.efdmix2 = EFDMixModule(alpha=alpha, mix_prob=mix_prob)
        self.head    = MLCHead(2048, _nlabels(cfg))
        # Stages that carry an EFDMix module. Default '1,2' = the EFDMix baseline of the paper.
        # Only layers 1 and 2 have a module; anything else is rejected rather than silently ignored.
        self.efdmix_layers = set(_parse_layers(cfg.get('resnet_insert_layers', '1,2')))
        if not self.efdmix_layers <= {1, 2}:
            raise ValueError(f"EFDMixModel supports resnet_insert_layers within {{1,2}}, got {sorted(self.efdmix_layers)}")

    def forward(self, x, y=None, domain_ids=None):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        if 1 in self.efdmix_layers:
            x = self.efdmix1(x)
        x = self.layer2(x)
        if 2 in self.efdmix_layers:
            x = self.efdmix2(x)
        x = self.layer4(self.layer3(x))
        x = torch.flatten(self.avgpool(x), 1)
        return self.head(x)
    def update_schedule(self, epoch): pass

class SWADModel(nn.Module):
    METHOD = "swad"
    def __init__(self, cfg):
        super().__init__()
        self.backbone = ResNet50Plain(pretrained=cfg.get('pretrained', True))
        self.head = MLCHead(2048, _nlabels(cfg))
    def forward(self, x, y=None, domain_ids=None):
        return self.head(self.backbone(x))
    def update_schedule(self, epoch): pass

class OracleModel(nn.Module):
    METHOD = "oracle"
    def __init__(self, cfg):
        super().__init__()
        self.backbone = ResNet50Plain(pretrained=cfg.get('pretrained', True))
        self.head = MLCHead(2048, _nlabels(cfg))
    def forward(self, x, y=None, domain_ids=None):
        return self.head(self.backbone(x))
    def update_schedule(self, epoch): pass


# ═══════════════════════════════════════════════════════════════════════════════
# LD-EFDMix: Label-Decoupled Exact Feature Distribution Mixing
# ═══════════════════════════════════════════════════════════════════════════════
class LDEFDMixModel(nn.Module):
    """
    Label-Decoupled EFDMix (proposed method variant).

    Combines per-label LLAM attention decomposition with EFDMix's
    sort-matching: for each label, the full feature eCDF is mixed
    with a cross-domain partner's eCDF via sorted interpolation.
    """
    METHOD = "ld_efdmix"

    def __init__(self, cfg):
        super().__init__()
        self.div_loss_weight = cfg.get('div_loss_weight', 0.1)
        self.warmup_epochs   = cfg.get('warmup_epochs', 15)

        nlabels = _nlabels(cfg)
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

        layers = _parse_layers(cfg.get('resnet_insert_layers', '1,2'))
        channels_map = {1: 256, 2: 512, 3: 1024, 4: 2048}
        kwargs = dict(
            num_labels       = nlabels,
            alpha            = cfg.get('alpha', 0.4),
            mix_prob         = cfg.get('mix_prob', 0.5),
            temperature      = cfg.get('llam_temperature', 2.0),
            use_llam         = True,
            label_matched    = True,
            per_label_lambda = True,
            uniform_attention = False,
            topk_ratio       = cfg.get('topk_ratio', 0.5),
        )
        self.mixers = nn.ModuleDict()
        for idx in sorted(set(layers)):
            self.mixers[str(idx)] = LDEFDMix(channels_map[idx], **kwargs)
        self._ld_modules = list(self.mixers.values())

        self.head = MLCHead(2048, nlabels)

    def update_schedule(self, epoch):
        W = self.warmup_epochs
        if W == 0:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)
        elif epoch < W:
            for m in self._ld_modules:
                m.set_global_mode(True); m.set_mix_weight(0.0)
        elif epoch < 2 * W:
            w = (epoch - W) / max(W, 1)
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(w)
        else:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)

    def _apply_mixer(self, mixer, x, y, domain_ids, return_div):
        div = x.new_zeros(1)
        if self.training and y is not None:
            from .ld_mixstyle import build_label_matched_perm
            perm, _ = build_label_matched_perm(y, domain_ids) \
                      if domain_ids is not None else (None, None)
            if perm is not None:
                perm = perm.to(x.device)
            if return_div:
                x, div = mixer(x, y, domain_ids, perm,
                               return_diversity_loss=True)
            else:
                x = mixer(x, y, domain_ids, perm)
        return x, div

    def forward(self, x, y=None, domain_ids=None):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        div_total = x.new_zeros(1)
        do_div = self.training and y is not None and self.div_loss_weight > 0

        x = self.layer1(x)
        if '1' in self.mixers:
            x, d = self._apply_mixer(self.mixers['1'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer2(x)
        if '2' in self.mixers:
            x, d = self._apply_mixer(self.mixers['2'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer3(x)
        if '3' in self.mixers:
            x, d = self._apply_mixer(self.mixers['3'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer4(x)
        if '4' in self.mixers:
            x, d = self._apply_mixer(self.mixers['4'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = torch.flatten(self.avgpool(x), 1)
        logits = self.head(x)

        if do_div:
            return logits, div_total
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
# LD-CSU: Label-Decoupled Correlated Style Uncertainty
# ═══════════════════════════════════════════════════════════════════════════════
class LDCSUModel(nn.Module):
    """
    Label-Decoupled CSU (proposed method variant).

    Combines per-label LLAM attention decomposition with CSU's
    correlated Gaussian perturbation: for each label, per-label
    (μ, σ) statistics are independently perturbed with correlated
    noise, preserving inter-channel structure.
    """
    METHOD = "ld_csu"

    def __init__(self, cfg):
        super().__init__()
        self.div_loss_weight = cfg.get('div_loss_weight', 0.1)
        self.warmup_epochs   = cfg.get('warmup_epochs', 15)

        nlabels = _nlabels(cfg)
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

        layers = _parse_layers(cfg.get('resnet_insert_layers', '1,2'))
        channels_map = {1: 256, 2: 512, 3: 1024, 4: 2048}
        kwargs = dict(
            num_labels        = nlabels,
            beta              = cfg.get('csu_beta', 0.3),
            mix_prob          = cfg.get('mix_prob', 0.5),
            temperature       = cfg.get('llam_temperature', 2.0),
            use_llam          = True,
            uniform_attention = False,
        )
        self.mixers = nn.ModuleDict()
        for idx in sorted(set(layers)):
            self.mixers[str(idx)] = LDCSU(channels_map[idx], **kwargs)
        self._ld_modules = list(self.mixers.values())

        self.head = MLCHead(2048, nlabels)

    def update_schedule(self, epoch):
        W = self.warmup_epochs
        if W == 0:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)
        elif epoch < W:
            for m in self._ld_modules:
                m.set_global_mode(True); m.set_mix_weight(0.0)
        elif epoch < 2 * W:
            w = (epoch - W) / max(W, 1)
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(w)
        else:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)

    def _apply_mixer(self, mixer, x, y, domain_ids, return_div):
        div = x.new_zeros(1)
        if self.training and y is not None:
            if return_div:
                x, div = mixer(x, y, domain_ids,
                               return_diversity_loss=True)
            else:
                x = mixer(x, y, domain_ids)
        return x, div

    def forward(self, x, y=None, domain_ids=None):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        div_total = x.new_zeros(1)
        do_div = self.training and y is not None and self.div_loss_weight > 0

        x = self.layer1(x)
        if '1' in self.mixers:
            x, d = self._apply_mixer(self.mixers['1'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer2(x)
        if '2' in self.mixers:
            x, d = self._apply_mixer(self.mixers['2'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer3(x)
        if '3' in self.mixers:
            x, d = self._apply_mixer(self.mixers['3'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = self.layer4(x)
        if '4' in self.mixers:
            x, d = self._apply_mixer(self.mixers['4'], x, y, domain_ids, do_div)
            div_total = div_total + d

        x = torch.flatten(self.avgpool(x), 1)
        logits = self.head(x)

        if do_div:
            return logits, div_total
        return logits

    def get_features(self, x):
        self.eval()
        with torch.no_grad():
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer4(self.layer3(x))
            return torch.flatten(self.avgpool(x), 1)


MODEL_REGISTRY = {
    # baselines
    'bce':               BCEModel,
    'mixstyle':          MixStyleModel,
    'efdmix':            EFDMixModel,
    'csu':               CSUModel,
    'swad':              SWADModel,
    'oracle':            OracleModel,
    # proposed, LLAM attention
    'ld_mixstyle':       LDMixStyleModel,
    'ld_efdmix':         LDEFDMixModel,
    'ld_csu':            LDCSUModel,
    # proposed, Grad-CAM attention
    'ld_mixstyle_gc':    LDMixStyleGCModel,
    'ld_efdmix_gc':      LDEFDMixGCModel,
    'ld_csu_gc':         LDCSUGCModel,
    # Table VIII ablations
    'ld_efdmix_gc_a2_no_matched':    LDEFDMixGC_A2,
    'ld_efdmix_gc_a3_shared_lambda': LDEFDMixGC_A3,
    'ld_efdmix_gc_a4_no_warmup':     LDEFDMixGC_A4,
    'ld_efdmix_gc_a5_uniform':       LDEFDMixGC_A5,
    'ld_efdmix_gc_a7_no_refresh':    LDEFDMixGC_A7,
    'ld_efdmix_gc_a8_no_topk':       LDEFDMixGC_A8,
    'a6_no_bank':        A6NoStyleBank,
    # attention-quality study: LD-EFDMix-GC with a perturbable Grad-CAM bank
    'ld_efdmix_gc_perturb': LDEFDMixGCPerturb,
}


def build_model(method: str, cfg: dict) -> nn.Module:
    if method not in MODEL_REGISTRY:
        raise ValueError(f"Unknown method '{method}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[method](cfg)
