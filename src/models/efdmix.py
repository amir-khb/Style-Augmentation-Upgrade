"""
EFDMix — Exact Feature Distribution Mixing (Zhang et al., CVPR 2022).

Rather than mixing only the first two moments (mean, std) as MixStyle does,
EFDMix matches the full empirical CDF of each feature channel via sorted
histogram interpolation.  Concretely, for source channel x and partner channel
y (both of length N = H*W), it computes:

    x_sorted   ← sort(x)
    y_sorted   ← sort(y)
    x_mixed    ← λ · x_sorted + (1-λ) · y_sorted    (histogram interpolation)
    x_out      ← x_mixed reordered back into x's original rank order

This "sort-mix-reorder" operation exactly matches the eCDF of x toward a
convex mixture of x's and y's distributions—strictly more expressive than
AdaIN which only matches the first two moments.

Applied globally (image-level, not label-aware), EFDMix is the strongest
single-label MixStyle extension and serves as an important comparison point
for LD-MixStyle, which adds per-label LLAM-guided decomposition on top.

Reference:
    Zhang, Y., Li, M., Li, R., Jia, K., & Zhang, L. (2022).
    Exact Feature Distribution Matching for Arbitrary Style Transfer and
    Domain Generalization. CVPR 2022, pp. 8035–8045.
"""
import torch
import torch.nn as nn

_EPS = 1e-6

def efdmix(F: torch.Tensor, F_partner: torch.Tensor,
           lam: torch.Tensor, mix_prob: float = 0.5) -> torch.Tensor:
    """
    Apply EFDMix to a batch of feature maps using vectorized operations.

    Args:
        F         : (B, C, H, W) source features
        F_partner : (B, C, H, W) partner features (already permuted)
        lam       : (B, 1, 1) mixing coefficients
        mix_prob  : stochastic gate probability

    Returns:
        (B, C, H, W) mixed features
    """
    if not F.requires_grad and not F.is_leaf:
        return F   # eval-time no-op guard

    B, C, H, W = F.shape
    N = H * W

    # Vectorized stochastic gate: decide for each image in batch
    # Shape (B, 1, 1, 1) to allow broadcasting
    mask = (torch.rand(B, 1, 1, 1, device=F.device) < mix_prob).float()
    
    # If no samples are selected for mixing, return original features
    if mask.sum() == 0:
        return F

    # Flatten spatial dimensions for sorting: (B, C, N)
    F_flat = F.view(B, C, N)
    P_flat = F_partner.view(B, C, N)

    # 1. SORT: Sort all channels across the entire batch at once
    # x_indices stores the original spatial positions (ranks)
    x_sorted, x_indices = F_flat.sort(dim=-1)
    y_sorted, _ = P_flat.sort(dim=-1)

    # 2. MIX: Interpolate sorted values (histogram interpolation)
    # lam broadcasts from (B, 1, 1) to (B, C, N)
    mixed_sorted = lam * x_sorted + (1.0 - lam) * y_sorted

    # 3. REORDER: Use scatter to put mixed values back into original spatial order
    F_mixed_flat = torch.zeros_like(F_flat)
    F_mixed_flat.scatter_(dim=-1, index=x_indices, src=mixed_sorted)
    
    # Reshape back to 4D
    F_mixed = F_mixed_flat.view(B, C, H, W)

    # Apply the mask: only mix where the probability check passed
    return mask * F_mixed + (1 - mask) * F


class EFDMixModule(nn.Module):
    """
    Drop-in EFDMix layer (Zhang et al., CVPR 2022).
    Insert after ResNet layer1 (256-ch) and/or layer2 (512-ch).
    No learnable parameters; no-op at eval time.

    Optimized via vectorization: Sorting and scattering are performed 
    in parallel across all channels, removing Python loop overhead.
    """

    def __init__(self, alpha: float = 0.4, mix_prob: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.mix_prob = mix_prob

    def forward(self, F: torch.Tensor,
                perm: torch.Tensor = None) -> torch.Tensor:
        if not self.training:
            return F

        B = F.shape[0]
        if perm is None:
            perm = torch.randperm(B, device=F.device)

        # Generate mixing coefficients (B, 1, 1) for broadcasting
        dist = torch.distributions.Beta(self.alpha, self.alpha)
        lam = dist.sample((B, 1, 1)).to(F.device)

        return efdmix(F, F[perm], lam, self.mix_prob)