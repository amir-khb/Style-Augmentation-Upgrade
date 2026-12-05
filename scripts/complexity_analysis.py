"""
complexity_analysis.py — Computational overhead profiling for any set of methods.

Reports parameter counts, FLOPs (MACs), and wall-clock throughput.

Usage
-----
    # Default: BCE + all 6 LD methods + their non-LD counterparts
    python complexity_analysis.py

    # Specific methods
    python complexity_analysis.py --methods bce ld_efdmix efdmix ld_efdmix_gc

    # Custom batch sizes
    python complexity_analysis.py --methods bce ld_csu ld_csu_gc csu \
        --batch_sizes 1 16 32 --n_repeats 200
"""

import argparse, sys, os, time
import torch
import torch.nn as nn
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
from vis_utils import DISPLAY_NAME, ALL_LD_METHODS, COUNTERPART


# ── MAC counter ───────────────────────────────────────────────────────────────

class MACCounter:
    def __init__(self):
        self._macs = defaultdict(int)
        self._hooks = []

    def register(self, module):
        for name, m in module.named_modules():
            if isinstance(m, nn.Conv2d):
                self._hooks.append(m.register_forward_hook(self._conv2d(name)))
            elif isinstance(m, nn.Linear):
                self._hooks.append(m.register_forward_hook(self._linear(name)))
            elif isinstance(m, nn.LayerNorm):
                self._hooks.append(m.register_forward_hook(self._elem(name, 2)))

    def _conv2d(self, name):
        def hook(m, inp, out):
            B, Co, Ho, Wo = out.shape
            self._macs[name] += B * Co * Ho * Wo * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            if m.bias is not None: self._macs[name] += B * Co * Ho * Wo
        return hook

    def _linear(self, name):
        def hook(m, inp, out):
            B_flat = inp[0].shape[0] if inp[0].dim() == 2 else inp[0].reshape(-1, inp[0].shape[-1]).shape[0]
            self._macs[name] += B_flat * m.in_features * m.out_features
        return hook

    def _elem(self, name, ops):
        def hook(m, inp, out): self._macs[name] += out.numel() * ops
        return hook

    def remove(self):
        for h in self._hooks: h.remove()
        self._hooks.clear()

    def total(self): return sum(self._macs.values())
    def reset(self): self._macs.clear()


def count_params(m): return sum(p.numel() for p in m.parameters())
def count_trainable(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)


def measure_throughput(model, img_size, batch_size, device, n_repeats=100):
    model.eval()
    dummy = torch.randn(batch_size, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(10): model(dummy)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_repeats): model(dummy)
    if device.type == "cuda": torch.cuda.synchronize()
    return (batch_size * n_repeats) / (time.perf_counter() - t0)


# ── LLAM-specific breakdown ──────────────────────────────────────────────────

def llam_breakdown(model, method):
    """Return {layer_idx: n_params} for LLAM modules, or {} if none."""
    from vis_utils import ModelAdapter
    adapter = ModelAdapter(model)
    result = {}
    for i in range(1, 5):
        llam = adapter.get_llam(i)
        if llam is not None:
            result[i] = count_params(llam)
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    default_methods = ['bce'] + ALL_LD_METHODS
    # Add non-LD counterparts
    for m in ALL_LD_METHODS:
        cp = COUNTERPART.get(m)
        if cp and cp not in default_methods:
            default_methods.append(cp)

    parser = argparse.ArgumentParser(description="Complexity analysis for LD methods")
    parser.add_argument("--methods",     nargs="+", default=default_methods,
                        help="Methods to profile")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--img_size",    type=int, default=224)
    parser.add_argument("--n_repeats",   type=int, default=100)
    args = parser.parse_args()

    device_cpu = torch.device("cpu")
    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from src.models.models import build_model
    cfg_base = {"pretrained": False, "alpha": 0.4, "mix_prob": 0.5,
                "llam_temperature": 2.0, "warmup_epochs": 15,
                "div_loss_weight": 0.1, "csu_beta": 0.3, "topk_ratio": 0.5}

    models = {}
    for method in args.methods:
        try:
            models[method] = build_model(method, cfg_base)
        except Exception as e:
            print(f"[WARN] Skipping {method}: {e}")

    print("=" * 78)
    print("  COMPLEXITY ANALYSIS")
    print("=" * 78)

    # ── Parameter counts ──────────────────────────────────────────────────────
    print("\n[1] PARAMETER COUNTS\n")
    bce_total = count_params(models['bce']) if 'bce' in models else None

    print(f"  {'Method':<28} {'Display':<18} {'Total':>12} {'Trainable':>12} {'Overhead':>10}")
    print("  " + "-" * 82)
    for method, model in models.items():
        total = count_params(model)
        train = count_trainable(model)
        disp  = DISPLAY_NAME.get(method, method)
        if bce_total and bce_total > 0:
            pct = 100 * (total - bce_total) / bce_total
            overhead = f"+{pct:.2f}%" if pct > 0 else "\u2014"
        else:
            overhead = "\u2014"
        print(f"  {method:<28} {disp:<18} {total:>12,} {train:>12,} {overhead:>10}")

    # LLAM / mixer breakdowns
    print("\n  Attention module breakdowns:")
    for method, model in models.items():
        llam_info = llam_breakdown(model, method)
        if llam_info:
            total_llam = sum(llam_info.values())
            total_model = count_params(model)
            parts = ", ".join(f"layer{k}: {v:,}" for k, v in sorted(llam_info.items()))
            print(f"    {method:<26} LLAM: {total_llam:>10,} ({100*total_llam/total_model:.3f}%)  [{parts}]")
        elif hasattr(model, 'gradcam_bank'):
            print(f"    {method:<26} GradCAM (no extra params)")

    # ── FLOPs ─────────────────────────────────────────────────────────────────
    print(f"\n[2] FLOPs (MACs) AT BATCH SIZE 1\n")
    dummy = torch.randn(1, 3, args.img_size, args.img_size)
    bce_macs = None

    print(f"  {'Method':<28} {'Display':<18} {'MACs (G)':>10} {'Overhead':>10}")
    print("  " + "-" * 68)
    for method, model in models.items():
        model.eval()
        counter = MACCounter()
        counter.register(model)
        with torch.no_grad(): model(dummy)
        macs_G = counter.total() / 1e9
        counter.remove()
        disp = DISPLAY_NAME.get(method, method)
        if bce_macs is None: bce_macs = macs_G
        overhead = f"+{100*(macs_G - bce_macs)/bce_macs:.2f}%" if bce_macs > 0 and macs_G > bce_macs else "\u2014"
        print(f"  {method:<28} {disp:<18} {macs_G:>10.3f} {overhead:>10}")

    # ── Throughput ────────────────────────────────────────────────────────────
    for dev_name, dev in [("CPU", device_cpu), ("GPU", device_gpu)]:
        if dev_name == "GPU" and not torch.cuda.is_available():
            continue
        print(f"\n[3] THROUGHPUT ON {dev_name}\n")
        header = f"  {'Method':<28} {'Display':<18}" + \
                 "".join(f"  B={b:>3} img/s" for b in args.batch_sizes)
        print(header)
        print("  " + "-" * (48 + 14 * len(args.batch_sizes)))
        for method, model in models.items():
            model_dev = model.to(dev)
            disp = DISPLAY_NAME.get(method, method)
            row = f"  {method:<28} {disp:<18}"
            for bs in args.batch_sizes:
                tput = measure_throughput(model_dev, args.img_size, bs, dev, args.n_repeats)
                row += f"  {tput:>10.1f}"
            print(row)
            model_dev.cpu()

    print("\n" + "=" * 78)
    print("  Notes:")
    print("  - FLOPs counted as multiply-accumulate operations (MACs).")
    print("  - Throughput measured in eval mode (augmentation modules are no-op).")
    print("  - For GC methods, the GradCAM bank-build cost is not reflected here;")
    print("    it adds ~1 full forward-backward pass per refresh epoch.")
    print("  - LLAM overhead is negligible in params but adds two small 1x1 conv")
    print("    forward passes per training step (not visible in eval throughput).")
    print("=" * 78)


if __name__ == "__main__":
    main()
