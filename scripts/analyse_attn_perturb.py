#!/usr/bin/env python3
"""
Analysis of the attention-quality (Grad-CAM perturbation) study. Reads results_attn_perturb/*/test_metrics.json
written by scripts/run_attn_perturb.py.

    python scripts/analyse_attn_perturb.py
    python scripts/analyse_attn_perturb.py --csv outputs/attn_perturb/summary.csv

Per arm: target mAP mean +- std over seeds (population std, as in the paper tables), CF1, OF1, source-val mAP,
paired difference to the `aligned` arm (same seed) with a paired-bootstrap 95 % CI over seeds, achieved top-K overlap /
chance-corrected overlap / Spearman with the clean map (mean over refreshes), best epoch, epochs run.
Validity: a run is flagged INVALID if the model never hit the bank (lookup_hits == 0); runs whose best epoch is the
first attention epoch (W) are counted separately ("at W": selection was pinned to the edge of the active phase).
"""
import argparse, csv, glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ORDER = ['asbuilt', 'aligned', 'noise05', 'noise10', 'noise25', 'noise50', 'noise100', 'permute', 'shift2', 'shift8',
         'blur1', 'blur3', 'xsample', 'uniform', 'stage4', 'norefresh']
REF = 'aligned'
EXCLUDED = {'asbuilt'}      # flip alignment off (gc_flip_aligned: false); not part of the comparison, --all-arms shows it


def load(results_dir, seeds=None):
    runs = {}
    for p in glob.glob(os.path.join(results_dir, 'ld_efdmix_gc_perturb_proto1_seed*_*/test_metrics.json')):
        d = json.load(open(p))
        if seeds is not None and d['seed'] not in seeds:
            continue
        name = os.path.basename(os.path.dirname(p))
        arm = name.split('_seed')[1].split('_', 1)[1]
        runs.setdefault(arm, {})[d['seed']] = d
    return runs


def agree(d):
    ex = d.get('extra', {})
    log = [r for r in ex.get('refresh_log', []) if 'topk_overlap' in r]
    if not log:
        return None, None, None
    ov = np.mean([r['topk_overlap'] for r in log]); ch = log[0]['chance_overlap']
    return ov, (ov - ch) / (1 - ch), np.mean([r['spearman'] for r in log])


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='results_attn_perturb')
    ap.add_argument('--csv')
    ap.add_argument('--all-arms', action='store_true', help='also report arms in EXCLUDED')
    ap.add_argument('--seeds', type=int, nargs='+', help='restrict to these seeds (default: all on disk)')
    a = ap.parse_args()
    os.chdir(ROOT)
    runs = load(a.results_dir, a.seeds)
    if not runs:
        sys.exit(f'no results in {a.results_dir}')
    if not a.all_arms:
        runs = {k: v for k, v in runs.items() if k not in EXCLUDED}
    ref = runs.get(REF, {})
    arms = [x for x in ORDER if x in runs] + sorted(set(runs) - set(ORDER))
    hdr = f"{'arm':10s} {'n':>2s} {'mAP':>11s} {'CF1':>11s} {'OF1':>11s} {'val':>5s} {'d vs aligned [95% CI]':>24s} {'ovlp':>5s} {'ov*':>5s} {'rho':>5s} {'bestEp':>6s} {'ep':>4s} {'atW':>3s} {'hit%':>5s}"
    print(hdr); print('-' * len(hdr))
    rows, perlabel = [], []
    for arm in arms:
        R = runs[arm]; seeds = sorted(R)
        mp = np.array([R[s]['metrics']['mAP'] * 100 for s in seeds])
        cf = np.array([R[s]['metrics']['CF1'] * 100 for s in seeds])
        of = np.array([R[s]['metrics']['OF1'] * 100 for s in seeds])
        vm = np.mean([R[s]['val_mAP'] * 100 for s in seeds])
        common = [s for s in seeds if s in ref]
        if arm != REF and common:
            dd = np.array([R[s]['metrics']['mAP'] * 100 - ref[s]['metrics']['mAP'] * 100 for s in common])
            lo, hi = boot_ci(dd)
            dtxt = f'{dd.mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}] n={len(dd)}'
        else:
            dd, dtxt = None, '-'
        ags = [agree(R[s]) for s in seeds]
        ov = np.mean([g[0] for g in ags if g[0] is not None]) if any(g[0] is not None for g in ags) else np.nan
        ovc = np.mean([g[1] for g in ags if g[1] is not None]) if any(g[1] is not None for g in ags) else np.nan
        rho = np.mean([g[2] for g in ags if g[2] is not None]) if any(g[2] is not None for g in ags) else np.nan
        be = np.mean([R[s].get('best_epoch') or 0 for s in seeds])
        ep = np.mean([R[s].get('epochs_run', 0) for s in seeds])
        W = 9
        atw = sum((R[s].get('best_epoch') == W) for s in seeds)
        hits = [R[s].get('extra', {}) for s in seeds]
        hitp = np.mean([100 * e.get('lookup_hits', 0) / max(e.get('lookup_calls', 1), 1) for e in hits])
        bad = [s for s, e in zip(seeds, hits) if arm != 'uniform' and e.get('lookup_hits', 0) == 0]
        flag = f'  INVALID seeds {bad}' if bad else ''
        print(f"{arm:10s} {len(seeds):2d} {mp.mean():5.1f}+-{mp.std():4.1f} {cf.mean():5.1f}+-{cf.std():4.1f} {of.mean():5.1f}+-{of.std():4.1f} "
              f"{vm:5.1f} {dtxt:>24s} {ov:5.2f} {ovc:5.2f} {rho:5.2f} {be:6.1f} {ep:4.0f} {atw:3d} {hitp:5.1f}{flag}")
        apl = np.mean([R[s]['metrics']['per_label_AP'] for s in seeds], axis=0) * 100
        perlabel.append((arm, apl))
        rows.append({'arm': arm, 'n': len(seeds), 'mAP4_excl_ship_water': float(apl[[0, 1, 2, 4]].mean()), 'mAP': mp.mean(), 'mAP_std': mp.std(), 'CF1': cf.mean(), 'OF1': of.mean(),
                     'val_mAP': vm, 'delta_vs_aligned': None if dd is None else dd.mean(),
                     'delta_ci_lo': None if dd is None else lo, 'delta_ci_hi': None if dd is None else hi,
                     'topk_overlap': ov, 'overlap_chance_corrected': ovc, 'spearman': rho,
                     'best_epoch': be, 'epochs_run': ep, 'best_at_W': atw, 'bank_hit_pct': hitp,
                     'seeds': ' '.join(map(str, seeds))})
    print('\nov = top-K overlap with the clean map (chance .344); ov* = chance-corrected; rho = Spearman; '
          'atW = runs whose selected epoch is the first attention epoch (W=9); hit% = look-ups that found a bank entry')
    labels = ['building', 'car', 'tree', 'water', 'pavement', 'ship']
    print('\nper-label AP (mean over seeds) -- DIAGNOSTIC, added after seeing seed 0; primary metric stays all-label mAP')
    print(f"{'arm':10s} " + ' '.join(f'{l[:6]:>6s}' for l in labels) + '  mAP4(excl ship,water)')
    for arm, apl in perlabel:
        print(f"{arm:10s} " + ' '.join(f'{x:6.1f}' for x in apl) + f'  {apl[[0, 1, 2, 4]].mean():6.1f}')
    if a.csv:
        os.makedirs(os.path.dirname(a.csv) or '.', exist_ok=True)
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print('wrote', a.csv)


if __name__ == '__main__':
    main()
