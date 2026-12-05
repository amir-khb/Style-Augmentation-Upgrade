#!/usr/bin/env python3
"""Qualitative Grad-CAM attention-map figure, steps 1-3 (inference only).

Step 1  checkpoint: an LD-EFDMix-GC Split-1 run with a saved best_model.pth. Default: seed 2 of the `aligned` arm of the
        attention-quality study (results_attn_perturb/ld_efdmix_gc_perturb_proto1_seed2_aligned, written by
        scripts/run_attn_perturb.py); pass --run_dir to use another run.
Step 2  per-label Grad-CAM maps with the bank's own function, gradcam_ld._compute_gradcam_batch (stage-2 / layer2
        output, 28x28, pre-sigmoid logit, ReLU, gate = present AND sigmoid > 0.5), deterministic eval preprocessing
        (resize 224, ImageNet norm, no flip / jitter). Source (AID, DFC15): the training images the training loader
        actually draws (LabelMatchedDomainBalancedSampler match, deterministic). Target (UCM): the test subset.
        -> outputs/attention_figure/maps/<DOMAIN>/<file>.npy  (6, 28, 28) float32, NaN for absent labels
        -> outputs/attention_figure/index.csv                 one row per (image, present label)
Step 3  candidate contact sheets (random draws with a fixed seed, except the deterministic high-overlap pool)
        -> outputs/attention_figure/candidates/<pool>_<DOMAIN>.{png,csv}
        -> outputs/attention_figure/selection.yaml (template, never overwritten)

Run from the repo root:
  python scripts/attention_figure_maps.py
  (--stage maps | sheets to run one half; sheets only needs index.csv + maps/)
Then fill in selection.yaml and run scripts/make_attention_figure.py (figure) and scripts/attention_figure_stats.py.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.datasets.base_dataset import SHARED_LABELS, NUM_LABELS, get_val_transform
from src.datasets.multi_domain import build_protocol, LabelMatchedDomainBalancedSampler
from src.models import build_model
from src.models.gradcam_ld import _compute_gradcam_batch

DEFAULT_RUN = 'results_attn_perturb/ld_efdmix_gc_perturb_proto1_seed2_aligned'
METHOD = 'ld_efdmix_gc_perturb'          # class the checkpoint was trained with (arm 'none' = unperturbed bank)
CAM_LAYER = 2                            # what the run's bank used (build_perturbed_bank cam_stage=2 -> layer2)
DOMAIN_NAMES = {0: 'UCM', 1: 'AID', 2: 'DFC15'}
ROLE = {'UCM': 'target (test subset)', 'AID': 'source (train subset)', 'DFC15': 'source (train subset)'}
TOP_FRAC = 0.10
AMBIG_SETS = [('ship', 'water', 'pavement'), ('building', 'pavement'), ('tree', 'building'), ('car', 'pavement')]
POOL_SEED = 2026                          # fixed seed for the random candidate draws

# Full FP32: with cuDNN TF32 convolutions (PyTorch's default, used in training) a map changes by up to ~6 % of its peak
# depending on what else is in the batch; with TF32 off, batch-of-32 and single-image maps agree to ~3e-5.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


# ─────────────────────────────────────────────────────────────────────────────
# helpers shared with make_attention_figure.py
# ─────────────────────────────────────────────────────────────────────────────

def load_run(run_dir, device):
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        run_cfg = yaml.safe_load(f)
    tm = json.load(open(os.path.join(run_dir, 'test_metrics.json')))
    ckpt = torch.load(os.path.join(run_dir, 'checkpoints', 'best_model.pth'), map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    model = build_model(METHOD, cfg)
    model.load_state_dict(ckpt['model_state'])           # strict
    model.to(device).eval()
    info = dict(run_dir=run_dir, seed=int(tm['seed']), protocol=int(tm['protocol']), method=tm['method'],
                target_mAP=float(tm['metrics']['mAP']), val_mAP=float(ckpt['val_mAP']), epoch=int(ckpt['epoch']),
                val_thresholds=[float(t) for t in ckpt['val_thresholds']])
    assert run_cfg.get('seed', info['seed']) == info['seed']
    return model, cfg, info


def build_pools(cfg, seed):
    """Return {domain: (dataset with eval transform, list of local indices)} for Split 1."""
    src_train, target_ds = build_protocol(1, cfg, 'train', 224, seed)
    sampler = LabelMatchedDomainBalancedSampler(src_train, cfg.get('batch_size', 32))
    out = {}
    for ds, al in zip(src_train, sampler.aligned_indices):
        ds.transform = get_val_transform(224)
        used = sorted(set(int(i) for i in al.tolist()))
        out[DOMAIN_NAMES[ds.domain_id]] = (ds, used, len(ds))
    target_ds.transform = get_val_transform(224)
    out['UCM'] = (target_ds, list(range(len(target_ds))), len(target_ds))
    return out


def image_id(domain, fname):
    return f"{domain}/{os.path.splitext(str(fname))[0]}"


def map_path(out_dir, iid):
    return os.path.join(out_dir, 'maps', iid + '.npy')


def rgb224(ds, idx):
    """The 224x224 RGB the network saw (same Resize as get_val_transform, no normalisation)."""
    fname = ds.filenames[idx]
    img = Image.open(os.path.join(ds.image_dir, str(fname) + ds.ext())).convert('RGB')
    return np.asarray(transforms.Resize((224, 224))(img))


def concentration(m):
    v = np.sort(m.ravel())[::-1]
    s = v.sum()
    k = int(round(TOP_FRAC * v.size))
    return float(v[:k].sum() / s) if s > 0 else float('nan')


def cosine(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float('nan')


def upsample(m):
    """Display only: bilinear 28 -> 224, then per-map min-max."""
    t = F.interpolate(torch.from_numpy(m)[None, None].float(), size=(224, 224), mode='bilinear', align_corners=False)
    u = t[0, 0].numpy()
    lo, hi = u.min(), u.max()
    return (u - lo) / (hi - lo) if hi > lo else np.zeros_like(u)


# ─────────────────────────────────────────────────────────────────────────────
# step 2
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _logits(model, imgs):
    return model(imgs)


def compute_maps(model, info, pools, out_dir, device, batch_size):
    rows = []
    thr = np.array(info['val_thresholds'])
    for dom in ['AID', 'DFC15', 'UCM']:
        ds, used, _ = pools[dom]
        os.makedirs(os.path.join(out_dir, 'maps', dom), exist_ok=True)
        loader = DataLoader(Subset(ds, used), batch_size=batch_size, shuffle=False, num_workers=6)
        n_mismatch = 0
        for imgs, labels, _dids, idx in loader:
            logits = _logits(model, imgs.to(device)).float().cpu()
            probs, logits = torch.sigmoid(logits).numpy(), logits.numpy()
            cams, valid = _compute_gradcam_batch(model, model.head, imgs, labels, device, CAM_LAYER)
            cams, valid, labels = cams.numpy(), valid.numpy(), labels.numpy() > 0.5
            # the bank's own gate must agree with sigmoid > 0.5 on the deployed network
            n_mismatch += int((((probs > 0.5) & labels) != valid).sum())
            for b in range(imgs.shape[0]):
                li = int(idx[b])
                fname = ds.filenames[li]
                iid = image_id(dom, fname)
                present = np.where(labels[b])[0]
                m = np.full((NUM_LABELS, 28, 28), np.nan, dtype=np.float32)
                m[present] = cams[b, present]
                np.save(map_path(out_dir, iid), m)
                in_bank = bool(valid[b].any())
                for l in present:
                    r = dict(image_id=iid, domain=dom, role=ROLE[dom], filename=str(fname), split_index=li,
                             label=SHARED_LABELS[l], label_idx=int(l), n_present=len(present),
                             present_labels='|'.join(SHARED_LABELS[k] for k in present),
                             logit=float(logits[b, l]), prob=float(probs[b, l]),
                             gate_pass=bool(valid[b, l]), val_threshold=float(thr[l]),
                             pred_at_val_threshold=bool(probs[b, l] > thr[l]),
                             sample_in_bank=in_bank if dom != 'UCM' else None,
                             zero_map=bool(np.nansum(m[l]) < 0.5),
                             concentration_top10=concentration(m[l]))
                    for k in range(NUM_LABELS):
                        r[f'cos_{SHARED_LABELS[k]}'] = cosine(m[l], m[k]) if (k != l and k in present) else np.nan
                    others = {SHARED_LABELS[k]: r[f'cos_{SHARED_LABELS[k]}'] for k in present if k != l}
                    others = {k: v for k, v in others.items() if not np.isnan(v)}
                    if others:
                        p = max(others, key=others.get)
                        r['max_cos'], r['max_cos_partner'] = others[p], p
                    else:
                        r['max_cos'], r['max_cos_partner'] = np.nan, ''
                    r['map_file'] = os.path.relpath(map_path(out_dir, iid), out_dir)
                    rows.append(r)
        print(f"  {dom}: {len(used)} images, gate mismatches vs sigmoid>0.5: {n_mismatch}")
        assert n_mismatch == 0
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'index.csv'), index=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# step 3
# ─────────────────────────────────────────────────────────────────────────────

def _images(df):
    g = df.groupby('image_id')
    img = pd.DataFrame({
        'domain': g['domain'].first(),
        'labels': g['label'].apply(set),
        'max_cos': g['max_cos'].max(),
        'n_fail': g['gate_pass'].apply(lambda s: int((~s.astype(bool)).sum())),
    })
    return img.sort_index()


def _draw(rng, ids, n):
    ids = sorted(ids)
    if len(ids) <= n:
        return ids
    return sorted(rng.choice(ids, size=n, replace=False).tolist())


def make_pools(df, n):
    img = _images(df)
    pools = {}
    for d_i, dom in enumerate(['AID', 'DFC15', 'UCM']):
        I = img[img.domain == dom]
        rng = lambda p: np.random.default_rng([POOL_SEED, p, d_i])
        # 1. small objects
        pools[('small', dom)] = _draw(rng(1), I.index[I.labels.apply(lambda s: bool(s & {'car', 'ship'}))], n)
        # 2. ambiguous co-occurrence: stratified over the four label sets so {building, pavement} does not swamp it
        r2, chosen = rng(2), []
        per = n // len(AMBIG_SETS)
        for S in AMBIG_SETS:
            cand = [i for i in I.index[I.labels.apply(lambda s: set(S) <= s)] if i not in chosen]
            chosen += _draw(r2, cand, per)
        union = [i for i in I.index[I.labels.apply(lambda s: any(set(S) <= s for S in AMBIG_SETS))] if i not in chosen]
        chosen += _draw(r2, union, n - len(chosen))
        pools[('ambiguous', dom)] = chosen
        # 3. high overlap: deterministic top-n by max pairwise cosine between co-occurring maps
        pools[('overlap', dom)] = I.max_cos.dropna().sort_values(ascending=False).index[:n].tolist()
        # 4. gate failures: >= 1 present label with sigmoid <= 0.5
        pools[('gatefail', dom)] = _draw(rng(4), I.index[I.n_fail > 0], n)
    return pools


def render_sheet(ids, df, datasets, out_dir, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    by = {k: g.set_index('label') for k, g in df.groupby('image_id')}
    n = len(ids)
    fig, axes = plt.subplots(n, 7, figsize=(7 * 1.55, n * 1.75 + 0.6), squeeze=False)
    for c, name in enumerate(['RGB'] + SHARED_LABELS):
        axes[0, c].set_title(name, fontsize=10, pad=14)
    for r, iid in enumerate(ids):
        g = by[iid]
        dom = iid.split('/')[0]
        ds, fmap = datasets[dom]
        rgb = rgb224(ds, fmap[g['filename'].iloc[0]])
        maps = np.load(map_path(out_dir, iid))
        mc = g['max_cos'].max()
        ax = axes[r, 0]
        ax.imshow(rgb)
        ax.set_ylabel(f"{iid}\n{ROLE[dom].split(' ')[0]}\nmax cos {'—' if np.isnan(mc) else f'{mc:.2f}'}",
                      fontsize=7, rotation=0, ha='right', va='center', labelpad=4)
        for c, lab in enumerate(SHARED_LABELS, start=1):
            ax = axes[r, c]
            if lab not in g.index:
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color='#e6e6e6'))
                ax.text(0.5, 0.5, 'absent', transform=ax.transAxes, ha='center', va='center', fontsize=7, color='#888')
            else:
                row = g.loc[lab]
                ax.imshow(rgb)
                ax.imshow(upsample(maps[SHARED_LABELS.index(lab)]), cmap='inferno', alpha=0.5, vmin=0, vmax=1)
                ok = bool(row['gate_pass'])
                ax.set_xlabel(f"p={row['prob']:.2f} {'pass' if ok else 'FAIL'}  conc={row['concentration_top10']:.2f}"
                              + ('  ZERO' if row['zero_map'] else ''), fontsize=6.5, labelpad=1,
                              color='black' if ok else 'crimson')
                if not ok:
                    ax.text(0.95, 0.95, '×', transform=ax.transAxes, ha='right', va='top', fontsize=12,
                            color='white', fontweight='bold')
                    for s in ax.spines.values():
                        s.set_edgecolor('crimson'); s.set_linestyle('--'); s.set_linewidth(1.5)
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
    fig.suptitle(title, fontsize=11, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / (n * 1.75 + 0.6)))
    fig.savefig(path, dpi=130)
    plt.close(fig)


POOL_DESC = {
    'small': 'images containing car or ship (random draw)',
    'ambiguous': 'co-occurring {ship,water,pavement} / {building,pavement} / {tree,building} / {car,pavement} '
                 '(random, stratified per set)',
    'overlap': 'highest max pairwise cosine between co-occurring maps (deterministic top-N)',
    'gatefail': '>=1 present label failing the gate, sigmoid <= 0.5 (random draw)',
}


def make_sheets(df, pools_ds, out_dir, n):
    cdir = os.path.join(out_dir, 'candidates')
    os.makedirs(cdir, exist_ok=True)
    datasets = {d: (ds, {str(f): i for i, f in enumerate(ds.filenames)}) for d, (ds, _, _) in pools_ds.items()}
    pools = make_pools(df, n)
    summary = []
    for (pool, dom), ids in pools.items():
        if not ids:
            print(f"  {pool}/{dom}: empty pool"); continue
        stem = os.path.join(cdir, f"{pool}_{dom}")
        pd.DataFrame({'image_id': ids}).to_csv(stem + '.csv', index=False)
        render_sheet(ids, df, datasets, out_dir,
                     f"{pool} — {dom} {ROLE[dom]} — {POOL_DESC[pool]} — n={len(ids)}", stem + '.png')
        summary.append((pool, dom, len(ids)))
        print(f"  {pool}/{dom}: {len(ids)} rows -> {stem}.png")
    return summary


SELECTION_TEMPLATE = """\
# Attention-map figure: final selection (fill in, then run scripts/make_attention_figure.py)
#
# Pick images from the contact sheets in outputs/attention_figure/candidates/ (each sheet has a .csv with its ids).
#   image_id : exactly as printed on the sheet, e.g. "AID/airport_12", "DFC15/1043", "UCM/denseresidential07"
#   domain   : AID | DFC15 (source, train subset) | UCM (target, test subset)
#   tag      : good | small | ambiguous | failure      (at least one 'failure' row is required)
#   source_sheet (optional): the sheet you took it from, for the audit trail, e.g. small_AID
# Rows are drawn top-to-bottom in the order listed. Suggested: 2 AID, 2 DFC15, 2 UCM.
checkpoint: {run_dir}
seed: {seed}
selection:
  - {{image_id: null, domain: AID,   tag: null, source_sheet: null}}
  - {{image_id: null, domain: AID,   tag: null, source_sheet: null}}
  - {{image_id: null, domain: DFC15, tag: null, source_sheet: null}}
  - {{image_id: null, domain: DFC15, tag: null, source_sheet: null}}
  - {{image_id: null, domain: UCM,   tag: null, source_sheet: null}}
  - {{image_id: null, domain: UCM,   tag: null, source_sheet: null}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', default=DEFAULT_RUN)
    ap.add_argument('--out_dir', default='outputs/attention_figure')
    ap.add_argument('--stage', choices=['all', 'maps', 'sheets'], default='all')
    ap.add_argument('--n_per_pool', type=int, default=24)
    ap.add_argument('--batch_size', type=int, default=32)
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(a.out_dir, exist_ok=True)
    model, cfg, info = load_run(a.run_dir, device)
    pools_ds = build_pools(cfg, info['seed'])
    info['pool_sizes'] = {d: {'used': len(u), 'subset_size': n} for d, (_, u, n) in pools_ds.items()}
    print(json.dumps(info, indent=1))

    if a.stage in ('all', 'maps'):
        torch.manual_seed(0)
        df = compute_maps(model, info, pools_ds, a.out_dir, device, a.batch_size)
        json.dump(info, open(os.path.join(a.out_dir, 'run_info.json'), 'w'), indent=1)
    else:
        df = pd.read_csv(os.path.join(a.out_dir, 'index.csv'))
    if a.stage in ('all', 'sheets'):
        make_sheets(df, pools_ds, a.out_dir, a.n_per_pool)
        sel = os.path.join(a.out_dir, 'selection.yaml')
        if not os.path.exists(sel):
            with open(sel, 'w') as f:
                f.write(SELECTION_TEMPLATE.format(run_dir=a.run_dir, seed=info['seed']))
        else:
            print(f"  {sel} exists, left untouched")


if __name__ == '__main__':
    main()
