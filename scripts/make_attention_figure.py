#!/usr/bin/env python3
"""Attention-map figure, step 4: final figure from outputs/attention_figure/selection.yaml.

Reproducible from selection.yaml alone: it loads the checkpoint named there, rebuilds that seed's split and recomputes
each selected image's maps with the bank's own function (gradcam_ld._compute_gradcam_batch, layer2, 28x28). If
attention_figure_maps.py has already saved maps/, it checks that they match.

Layout (IEEE double column, 7.16 in): one row per selection entry, in YAML order. Columns: RGB, then building, car,
tree, water, pavement, ship. Absent label -> empty light-grey cell. Present label -> map bilinearly upsampled to 224
(display only), min-max normalised per map, inferno at alpha 0.5 over the RGB, no other processing. Gate failure
(present, sigmoid <= 0.5) -> white × in the top-right corner and a dashed border.

  python scripts/make_attention_figure.py
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts'))
os.chdir(REPO)

import numpy as np
import torch
import yaml

from attention_figure_maps import (CAM_LAYER, SHARED_LABELS, build_pools, load_run, map_path, rgb224, upsample)
from src.models.gradcam_ld import _compute_gradcam_batch

ROLE_SHORT = {'AID': 'AID (source)', 'DFC15': 'DFC15 (source)', 'UCM': 'UCM (target)'}
TEXT_W = 7.16          # IEEE double-column width, inches
ALPHA = 0.5
CMAP = 'inferno'
GREY = '#e9e9e9'
FAIL_COLOR = '#00c8ff'   # cyan: not in the inferno colormap


def compute_selected(model, pools, sel, device):
    out = []
    for e in sel:
        dom, iid = e['domain'], e['image_id']
        ds, used, _ = pools[dom]
        fmap = {os.path.splitext(str(f))[0]: i for i, f in enumerate(ds.filenames)}
        name = iid.split('/', 1)[1]
        if name not in fmap:
            raise SystemExit(f"{iid}: not in the {dom} pool of this split")
        idx = fmap[name]
        if idx not in set(used):
            raise SystemExit(f"{iid}: in the {dom} split but not drawn by the training sampler")
        img, lab, _, _ = ds[idx]
        imgs, labs = img[None], lab[None]
        with torch.no_grad():
            prob = torch.sigmoid(model(imgs.to(device))).float().cpu().numpy()[0]
        cam, valid = _compute_gradcam_batch(model, model.head, imgs, labs, device, CAM_LAYER)
        out.append(dict(entry=e, rgb=rgb224(ds, idx), present=lab.numpy() > 0.5, prob=prob,
                        gate=valid.numpy()[0], maps=cam.numpy()[0]))
    return out


def check_against_saved(rows, out_dir):
    for r in rows:
        p = map_path(out_dir, r['entry']['image_id'])
        if not os.path.exists(p):
            continue
        saved = np.load(p)
        pr = np.where(r['present'])[0]
        err = np.abs(saved[pr] - r['maps'][pr]).max() / max(saved[pr].max(), 1e-12)
        status = 'OK' if err < 1e-3 else 'MISMATCH'
        print(f"  {r['entry']['image_id']}: recomputed vs saved maps, max rel. diff {err:.1e} {status}")


def render(rows, path_stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    from matplotlib.patches import Rectangle
    import matplotlib.patheffects as pe

    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'TeX Gyre Termes', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42,      # embed TrueType: text stays vector and selectable
    })
    n, ncol = len(rows), 7
    left, right, top, bottom, gap = 0.50, 0.03, 0.20, 0.36, 0.035          # inches
    cell = (TEXT_W - left - right - gap * (ncol - 1)) / ncol
    H = top + bottom + n * cell + (n - 1) * gap
    fig = plt.figure(figsize=(TEXT_W, H))

    def ax_at(r, c):
        x = (left + c * (cell + gap)) / TEXT_W
        y = 1 - (top + (r + 1) * cell + r * gap) / H
        return fig.add_axes([x, y, cell / TEXT_W, cell / H])

    for r, row in enumerate(rows):
        e = row['entry']
        for c in range(ncol):
            ax = ax_at(r, c)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title((['RGB'] + SHARED_LABELS)[c], pad=3)
            if c == 0:
                ax.imshow(row['rgb'], interpolation='none')
                letter = chr(ord('a') + r)
                ax.set_ylabel(f"({letter}) {ROLE_SHORT[e['domain']]}\n{e['image_id'].split('/', 1)[1]}",
                              fontsize=7, labelpad=3)
                continue
            l = c - 1
            if not row['present'][l]:
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=GREY, edgecolor='none'))
                for s in ax.spines.values():
                    s.set_edgecolor('#c8c8c8')
                continue
            ax.imshow(row['rgb'], interpolation='none')
            ax.imshow(upsample(row['maps'][l]), cmap=CMAP, alpha=ALPHA, vmin=0, vmax=1, interpolation='none')
            if not row['gate'][l]:
                ax.text(0.94, 0.95, '×', transform=ax.transAxes, ha='right', va='top', fontsize=11,
                        color='white', fontweight='bold',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground='black')])
                for s in ax.spines.values():
                    s.set_linestyle((0, (3, 2))); s.set_linewidth(1.3); s.set_edgecolor(FAIL_COLOR)

    # colour bar for the per-map normalised attention
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    cw, cr = 1.5, 0.12          # colour-bar width; extra right margin so the 'high' tick label fits
    cax = fig.add_axes([(TEXT_W - right - cr - cw) / TEXT_W, 0.11 / H, cw / TEXT_W, 0.07 / H])
    cb = fig.colorbar(cm.ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([0, 1]); cb.set_ticklabels(['low', 'high']); cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=7, length=2, width=0.4, pad=1)
    fig.text((TEXT_W - right - cr - cw / 2) / TEXT_W, 0.20 / H, 'Grad-CAM (per-map min–max)', ha='center',
             va='bottom', fontsize=7)
    fig.text(left / TEXT_W, 0.145 / H, '× and dashed cyan border: label present but not predicted (fails the gate)   '
             '·   grey: label absent', ha='left', va='center', fontsize=7)

    fig.savefig(path_stem + '.pdf', dpi=300)
    fig.savefig(path_stem + '.png', dpi=200)
    plt.close(fig)
    print(f"  wrote {path_stem}.pdf / .png  ({TEXT_W:.2f} x {H:.2f} in)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selection', default='outputs/attention_figure/selection.yaml')
    ap.add_argument('--out', default='outputs/attention_figure/fig_attention_maps', help='path stem (.pdf and .png)')
    a = ap.parse_args()

    spec = yaml.safe_load(open(a.selection))
    sel = spec['selection']
    bad = [e for e in sel if not e.get('image_id') or e.get('domain') not in ROLE_SHORT
           or e.get('tag') not in ('good', 'small', 'ambiguous', 'failure')]
    if bad:
        raise SystemExit(f"selection.yaml: incomplete entries: {bad}")
    if not any(e['tag'] == 'failure' for e in sel):
        raise SystemExit("selection.yaml: at least one 'failure' row is required")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, info = load_run(spec['checkpoint'], device)
    assert info['seed'] == int(spec['seed']), (info['seed'], spec['seed'])
    pools = build_pools(cfg, info['seed'])
    rows = compute_selected(model, pools, sel, device)
    check_against_saved(rows, os.path.dirname(a.selection))
    render(rows, a.out)


if __name__ == '__main__':
    main()
