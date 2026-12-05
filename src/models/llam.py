"""
Label-Localization Attention Module (LLAM).

Two 1x1 convolutions (reduction 4) map a feature map to one spatial attention map per label.
  - temperature τ: τ > 1 → spatial softmax of τ·logits (maps sum to 1); τ ≤ 1 → element-wise sigmoid.
  - Negative bias initialisation: maps start near zero (conservative)
    rather than near 0.5, so random LLAM has minimal impact before training.
  - compute_diversity_loss(): auxiliary loss pushing different-label attention
    maps to be spatially distinct; returned when return_diversity_loss=True.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LLAM(nn.Module):
    """
    Label-Localization Attention Module.

    Args:
        in_channels (int)  : input feature channels C
        num_labels  (int)  : number of semantic labels L
        reduction   (int)  : channel reduction ratio (default 4 → C//4)
        temperature (float): spatial-softmax sharpening τ ≥ 1
                             τ=1 → sigmoid (soft); τ=2 → sharper (recommended)
    """

    def __init__(self, in_channels: int, num_labels: int, reduction: int = 4,
                 temperature: float = 2.0):
        super().__init__()
        mid = max(in_channels // reduction, num_labels)
        self.conv1 = nn.Conv2d(in_channels, mid, kernel_size=1, bias=True)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid, num_labels, kernel_size=1, bias=True)
        self.temperature = max(float(temperature), 1.0)

        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.conv1.bias)
        # xavier_normal_: this layer feeds a sigmoid/softmax, not a ReLU.
        nn.init.xavier_normal_(self.conv2.weight)
        # Small negative bias: maps start near 0, so random LLAM at epoch 0
        # barely affects per-label statistics (conservative start).
        nn.init.constant_(self.conv2.bias, -1.0)

    def _spatial_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Per-label spatial softmax with temperature sharpening."""
        B, L, H, W = logits.shape
        flat = logits.view(B, L, -1)                        # (B, L, H*W)
        sm   = F.softmax(flat * self.temperature, dim=-1)   # (B, L, H*W)  sums to 1
        # Raw softmax probabilities (no rescaling): _compute_per_label_stats divides by the sum of the
        # attention weights anyway, and rescaling + clamping would clip peaked maps (zero gradient).
        return sm.view(B, L, H, W)

    def forward(self, feat: torch.Tensor, y: torch.Tensor,
                return_diversity_loss: bool = False):
        """
        Args:
            feat: (B, C, H', W')
            y:    (B, L) label vector in {0,1}
            return_diversity_loss: if True, second return value is div_loss

        Returns:
            A : (B, L, H', W') attention maps (zero for absent labels)
            [div_loss : scalar, only if return_diversity_loss=True]
        """
        raw = self.conv2(self.relu(self.conv1(feat)))  # (B, L, H', W')

        A_raw = self._spatial_softmax(raw) if self.temperature > 1.0 \
                else torch.sigmoid(raw)

        mask = (y > 0.5).float().unsqueeze(-1).unsqueeze(-1)
        A    = A_raw * mask

        if not return_diversity_loss:
            return A

        # ── Attention diversity loss ────────────────────────────────────────
        # Minimise cosine similarity between attention maps of different present
        # labels.  Vectorized: no Python loop over batch dimension.
        B, L, H, W = A.shape
        A_flat = A.view(B, L, -1)                               # (B, L, H*W)
        A_norm = F.normalize(A_flat + 1e-8, p=2, dim=-1)        # (B, L, H*W)
        cos_sim = torch.bmm(A_norm, A_norm.transpose(1, 2))     # (B, L, L)

        # Mask: upper-triangle of (present_i AND present_j) pairs
        present = (y > 0.5)                                      # (B, L)
        pair_mask = present.unsqueeze(2) & present.unsqueeze(1)  # (B, L, L)
        triu = torch.triu(torch.ones(L, L, device=A.device, dtype=torch.bool),
                          diagonal=1)
        pair_mask = pair_mask & triu.unsqueeze(0)                # (B, L, L)

        n_pairs = pair_mask.sum().item()
        if n_pairs > 0:
            div_loss = (cos_sim * pair_mask.float()).sum() / n_pairs
        else:
            div_loss = A.new_zeros(1)

        return A, div_loss