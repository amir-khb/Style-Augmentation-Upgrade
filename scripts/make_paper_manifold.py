#!/usr/bin/env python3
"""
make_paper_manifold.py - t-SNE / PCA of global vs per-label style statistics (Fig. 6).

Extracts the channel-wise style statistics (mean, std) of the feature map after the last LD insertion stage, once
globally per image and once per present label (attention-weighted), from a trained checkpoint, and plots both
embeddings side by side, coloured by label and marked by domain (target domain highlighted).

Needs a checkpoint (train.py saves results/<run>/checkpoints/best_model.pth). Example, from the repo root:

    python scripts/make_paper_manifold.py \
        --ckpt results/ld_efdmix_gc_proto1_seed0/checkpoints/best_model.pth \
        --method ld_efdmix_gc --protocol 1 \
        --out paper/figures/fig_manifold.pdf

Figure style: serif fonts (matches the manuscript), vector output, 7.05 x 3.4 in, two panels ((a) global stats,
(b) per-label stats), colour-blind-safe label palette (Okabe-Ito), shared legend below the panels.
"""
import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
from vis_utils import (ModelAdapter, load_model, DISPLAY_NAME,             # noqa: E402
                       compute_per_label_stats_via_llam,
                       compute_per_label_stats_via_gradcam)

LABELS = ["building", "car", "tree", "water", "pavement", "ship"]
# Okabe-Ito colour-blind-safe palette (6 of 8 hues)
LABEL_COLORS = ["#D55E00", "#E69F00", "#009E73", "#0072B2", "#CC79A7",
                "#56B4E9"]
DOMAIN_MARKERS = ["o", "s", "^", "D", "v", "<", ">", "p", "*"]

plt.rcParams.update({
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        8.5,
    "axes.titlesize":   8.8,
    "axes.labelsize":   8.5,
    "axes.linewidth":   0.8,
    "pdf.fonttype":     42,
})


@torch.no_grad()
def extract_statistics(model, method, loader, device, max_samples=2000,
                       target_layer=2):
    """Identical to visualize_style_manifold.extract_statistics."""
    adapter = ModelAdapter(model)
    is_gc = '_gc' in method

    all_global_mu, all_global_sig, all_domain_ids = [], [], []
    all_label_mu = {l: [] for l in range(len(LABELS))}
    all_label_sig = {l: [] for l in range(len(LABELS))}
    all_label_doms = {l: [] for l in range(len(LABELS))}
    all_gt = []
    n_seen = 0

    for batch in loader:
        imgs, labels, domain_ids, *rest = batch
        if n_seen >= max_samples:
            break
        imgs = imgs.to(device)
        labels = labels.to(device)
        domain_ids = domain_ids.to(device)
        B = imgs.shape[0]

        feat = adapter.run_to_layer(imgs, target_layer)

        mu_g = feat.mean(dim=[2, 3])
        sig_g = feat.std(dim=[2, 3])
        all_global_mu.append(mu_g.cpu().numpy())
        all_global_sig.append(sig_g.cpu().numpy())
        all_domain_ids.append(domain_ids.cpu().numpy())

        if not is_gc:
            mu_l, std_l = compute_per_label_stats_via_llam(
                adapter, feat, labels, target_layer)
        else:
            with torch.enable_grad():
                mu_l, std_l = compute_per_label_stats_via_gradcam(
                    adapter, feat, labels, None, target_layer, device)

        if mu_l is not None:
            L = mu_l.shape[1]
            for l in range(L):
                present = labels[:, l] > 0.5
                if present.any():
                    all_label_mu[l].append(mu_l[present, l].cpu().numpy())
                    all_label_sig[l].append(std_l[present, l].cpu().numpy())
                    all_label_doms[l].append(domain_ids[present].cpu().numpy())

        all_gt.append(labels.cpu().numpy())
        n_seen += B

    global_mu = np.concatenate(all_global_mu, axis=0)[:max_samples]
    global_sig = np.concatenate(all_global_sig, axis=0)[:max_samples]
    global_doms = np.concatenate(all_domain_ids, axis=0)[:max_samples]
    gt_all = np.concatenate(all_gt, axis=0)[:max_samples]
    global_stats = np.concatenate([global_mu, global_sig], axis=1)

    label_stats, label_doms = {}, {}
    for l in range(len(LABELS)):
        if all_label_mu[l]:
            mu = np.concatenate(all_label_mu[l], axis=0)
            sig = np.concatenate(all_label_sig[l], axis=0)
            dom = np.concatenate(all_label_doms[l], axis=0)
            label_stats[l] = np.concatenate([mu, sig], axis=1)
            label_doms[l] = dom

    return global_stats, label_stats, gt_all, global_doms, label_doms


def project_2d(X, method="tsne", seed=42):
    X_scaled = StandardScaler().fit_transform(X)
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=seed).fit_transform(X_scaled)
    from sklearn.manifold import TSNE
    perplexity = min(30, max(5, X_scaled.shape[0] // 10))
    return TSNE(n_components=2, perplexity=perplexity, learning_rate="auto",
                init="pca", random_state=seed,
                max_iter=1000).fit_transform(X_scaled)


def _style_panel(ax, proj_upper):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"{proj_upper} dimension 1")
    ax.set_ylabel(f"{proj_upper} dimension 2")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_manifold_figure(global_stats, label_stats, gt_all, global_doms,
                         label_doms, proj_method, out_path, display_name,
                         target_id, domain_names):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.40))
    proj_upper = "$t$-SNE" if proj_method == "tsne" else "PCA"

    unique_domains = np.unique(global_doms)
    d2m = {d: DOMAIN_MARKERS[i % len(DOMAIN_MARKERS)]
           for i, d in enumerate(unique_domains)}

    def scatter(ax, P, lbl_of_pt, dom_of_pt):
        for l in range(len(LABELS)):
            for d in unique_domains:
                mask = (lbl_of_pt == l) & (dom_of_pt == d)
                if mask.any():
                    ax.scatter(P[mask, 0], P[mask, 1], c=LABEL_COLORS[l],
                               marker=d2m[d], s=20, alpha=0.75,
                               linewidths=0.25, edgecolors="white",
                               zorder=3)

    # (a) global statistics: colour by EACH present label (point repeated)
    ax = axes[0]
    ax.set_title("(a) Global statistics (one point per image)", pad=6)
    proj_g = project_2d(global_stats, method=proj_method)
    for l in range(len(LABELS)):
        for d in unique_domains:
            mask = (gt_all[:, l] > 0.5) & (global_doms == d)
            if mask.any():
                ax.scatter(proj_g[mask, 0], proj_g[mask, 1],
                           c=LABEL_COLORS[l], marker=d2m[d], s=20,
                           alpha=0.75, linewidths=0.25, edgecolors="white",
                           zorder=3)
    _style_panel(ax, proj_upper)

    # (b) per-label statistics
    ax = axes[1]
    ax.set_title("(b) Per-label statistics (one point per image--label)",
                 pad=6)
    all_vecs, all_lbls, all_ds = [], [], []
    for l in range(len(LABELS)):
        if l in label_stats and label_stats[l].shape[0] > 0:
            all_vecs.append(label_stats[l])
            all_lbls.extend([l] * label_stats[l].shape[0])
            all_ds.append(label_doms[l])
    if all_vecs:
        stacked = np.concatenate(all_vecs, axis=0)
        stacked_doms = np.concatenate(all_ds, axis=0)
        proj_l = project_2d(stacked, method=proj_method)
        scatter(ax, proj_l, np.array(all_lbls), stacked_doms)
    _style_panel(ax, proj_upper)

    # shared legend below the panels: labels (row 1) + domains (row 2)
    label_handles = [mlines.Line2D([], [], color=LABEL_COLORS[l], marker="o",
                                   linestyle="None", markersize=5,
                                   label=LABELS[l])
                     for l in range(len(LABELS))]
    domain_handles = []
    for d in unique_domains:
        base = domain_names.get(d, f"Domain {d}")
        suffix = " (target)" if d == target_id else " (source)"
        domain_handles.append(
            mlines.Line2D([], [], color="#666666", marker=d2m[d],
                          linestyle="None", markersize=5,
                          label=f"{base}{suffix}"))
    fig.legend(handles=label_handles, ncol=len(label_handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.055),
               frameon=False, fontsize=7.5, columnspacing=1.1,
               handletextpad=0.25)
    fig.legend(handles=domain_handles, ncol=len(domain_handles),
               loc="lower center", bbox_to_anchor=(0.5, -0.01),
               frameon=False, fontsize=7.5, columnspacing=1.4,
               handletextpad=0.25)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(out_path, bbox_inches="tight")
    print(f"[OK] saved -> {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Publication-quality t-SNE/PCA of global vs per-label "
                    "style statistics")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--method", required=True,
                        help="ld_mixstyle, ld_efdmix, ld_csu, "
                             "ld_mixstyle_gc, ld_efdmix_gc, ld_csu_gc")
    parser.add_argument("--protocol", type=int, default=1,
                        choices=[1, 2, 3])
    parser.add_argument("--proj", default="tsne", choices=["tsne", "pca"])
    parser.add_argument("--target_layer", type=int, default=None,
                        choices=[1, 2, 3, 4],
                        help="defaults to the last insertion layer of the "
                             "checkpoint's configuration")
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--out", default="paper/figures/fig_manifold.pdf")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    model, cfg = load_model(args.ckpt, args.method, device)
    target_layer = (args.target_layer if args.target_layer is not None else
                    int(cfg.get("resnet_insert_layers").split(",")[-1]))

    from src.datasets import build_protocol, MultiDomainDataset
    from torch.utils.data import DataLoader
    src_test, tgt_test = build_protocol(args.protocol, cfg, split="test",
                                        img_size=224, seed=42)
    all_test = src_test + [tgt_test]
    loader = DataLoader(MultiDomainDataset(all_test), batch_size=64,
                        shuffle=False, num_workers=4, pin_memory=False)

    from src.datasets.multi_domain import DOMAIN_NAMES, DOMAIN_IDS
    target_key = {1: 'ucm', 2: 'aid', 3: 'dfc15'}[args.protocol]
    target_id = DOMAIN_IDS[target_key]

    display_name = DISPLAY_NAME.get(args.method, args.method)
    print(f"[INFO] extracting statistics for {display_name} at "
          f"layer {target_layer} ...")
    global_stats, label_stats, gt_all, global_doms, label_doms = \
        extract_statistics(model, args.method, loader, device,
                           max_samples=args.max_samples,
                           target_layer=target_layer)
    print(f"[INFO] global stats: {global_stats.shape}")
    for l, arr in label_stats.items():
        print(f"  label {LABELS[l]:12s}: {arr.shape[0]} points")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    make_manifold_figure(global_stats, label_stats, gt_all, global_doms,
                         label_doms, proj_method=args.proj,
                         out_path=args.out, display_name=display_name,
                         target_id=target_id, domain_names=DOMAIN_NAMES)


if __name__ == "__main__":
    main()
