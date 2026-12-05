"""
ResNet-50 backbones:
  - ResNet50LDMixStyle : LD-MixStyle dynamically inserted after selected layers
  - ResNet50Plain      : standard backbone for non-mixing baselines
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .ld_mixstyle import LDMixStyle, build_label_matched_perm
from ..datasets.base_dataset import NUM_LABELS


# ── LD-MixStyle backbone ──────────────────────────────────────────────────────

class ResNet50LDMixStyle(nn.Module):
    """ResNet-50 with dynamically placed LD-MixStyle modules."""

    def __init__(self, num_labels: int = NUM_LABELS,
                 alpha: float = 0.4,
                 mix_prob: float = 0.5,
                 temperature: float = 2.0,
                 use_llam: bool = True,
                 label_matched: bool = True,
                 per_label_lambda: bool = True,
                 uniform_attention: bool = False,
                 warmup_epochs: int = 15,
                 use_style_bank: bool = True,
                 bank_size: int = 128,
                 pretrained: bool = True,
                 insert_after_layers: tuple = (1, 2),
                 method: str = "LD"):
        super().__init__()
        self.num_labels    = num_labels
        self.warmup_epochs = warmup_epochs

        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        base    = tv_models.resnet50(weights=weights)

        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool
        self.feat_dim = 2048

        kwargs = dict(num_labels=num_labels, alpha=alpha, mix_prob=mix_prob,
                      temperature=temperature, use_llam=use_llam,
                      label_matched=label_matched, per_label_lambda=per_label_lambda,
                      uniform_attention=uniform_attention,
                      use_style_bank=use_style_bank, bank_size=bank_size, method=method)

        self.insert_after = set(insert_after_layers)
        channels_map = {1: 256, 2: 512, 3: 1024, 4: 2048}
        
        self.mixers = nn.ModuleDict()
        for layer_idx in sorted(self.insert_after):
            self.mixers[str(layer_idx)] = LDMixStyle(channels_map[layer_idx], **kwargs)
            
        self._ld_modules = list(self.mixers.values())

    def update_mixstyle_schedule(self, epoch: int):
        W = self.warmup_epochs
        if W == 0:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)
        elif epoch < W:
            for m in self._ld_modules:
                m.set_global_mode(True);  m.set_mix_weight(0.0)
        elif epoch < 2 * W:
            w = (epoch - W) / max(W, 1)
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(w)
        else:
            for m in self._ld_modules:
                m.set_global_mode(False); m.set_mix_weight(1.0)

    def set_alpha(self, alpha: float):
        for m in self._ld_modules: m.alpha = alpha

    def _apply_mixer(self, mixer, x, y, domain_ids, return_diversity_loss):
        div = x.new_zeros(1)
        if self.training and y is not None:
            perm = build_label_matched_perm(y, domain_ids)[0] \
                   if (mixer.label_matched and domain_ids is not None) else None
            if return_diversity_loss:
                x, div = mixer(x, y, domain_ids, perm, return_diversity_loss=True)
            else:
                x = mixer(x, y, domain_ids, perm)
        return x, div

    def forward(self, x, y=None, domain_ids=None,
                return_diversity_loss: bool = False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        div_total = x.new_zeros(1)

        x = self.layer1(x)
        if '1' in self.mixers:
            x, div = self._apply_mixer(self.mixers['1'], x, y, domain_ids, return_diversity_loss)
            div_total = div_total + div

        x = self.layer2(x)
        if '2' in self.mixers:
            x, div = self._apply_mixer(self.mixers['2'], x, y, domain_ids, return_diversity_loss)
            div_total = div_total + div

        x = self.layer3(x)
        if '3' in self.mixers:
            x, div = self._apply_mixer(self.mixers['3'], x, y, domain_ids, return_diversity_loss)
            div_total = div_total + div

        x = self.layer4(x)
        if '4' in self.mixers:
            x, div = self._apply_mixer(self.mixers['4'], x, y, domain_ids, return_diversity_loss)
            div_total = div_total + div

        x = torch.flatten(self.avgpool(x), 1)

        if return_diversity_loss:
            return x, div_total
        return x


# ── Plain backbone ────────────────────────────────────────────────────────────

class ResNet50Plain(nn.Module):
    """Standard ResNet-50 without any style mixing."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        base    = tv_models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.feat_dim = 2048

    def forward(self, x, y=None, domain_ids=None):
        return torch.flatten(self.features(x), 1)