#!/usr/bin/env python3
"""
Collect and analyse the insertion-stage study (scripts/run_insertion_stage.py). No training.

    python scripts/analyse_insertion_stage.py --protocol 1

Inputs: the study's runs in results_insertion_stage/ and, as the full-model / global-EFDMix references, the main-table runs
in results/ (folders as written by train.py; the paper's Split 2/3 LD-EFDMix-GC runs carry the suffix `_man_tuned`).
Arms without runs are skipped.
Decision rule: a single stage differs from the full model only if the per-seed difference has the same sign in >= 4 of 5
seeds AND a two-sided paired t-test gives p < 0.05, against BOTH the main-table runs and the control re-run.
Writes  results/insertion_stage[/split<P>]/<arm>/seed<s>.json  (mAP, CF1, OF1, 6 per-label AP, best epoch, resolved config)
        results/insertion_stage[/split<P>]/summary.csv         (one row per arm)
        results/insertion_stage[/split<P>]/paired.csv          (paired per-seed comparisons, rule applied)
        results/insertion_stage[/split<P>]/analysis.txt        (the printed tables)
"""
import argparse, csv, glob, json, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(ROOT)
import yaml
LABELS = ["building", "car", "tree", "water", "pavement", "ship"]
SEEDS = [0, 1, 2, 3, 4]
RAW = 'results_insertion_stage'

def configure(protocol):
    """Arms, reference and control for a split. Split 1: full model K={2}; Splits 2/3: full model K={1} (Table III)."""
    global ARMS, STAGE_ARMS, REF, CTRL, GLB, GLB_PUB, OUT, PROTOCOL, REF_K
    PROTOCOL = protocol
    OUT = 'results/insertion_stage' if protocol == 1 else f'results/insertion_stage/split{protocol}'
    P_ = protocol
    if protocol == 1:
        REF_K = 2
        ARMS = {
            'ldgc_k1':              ('LD-EFDMix-GC  K={1}',                      f'{RAW}/ld_efdmix_gc_proto1_seed{{s}}_ldgc_k1',         'new run'),
            'ldgc_k2':              ('LD-EFDMix-GC  K={2} (full model, Table IV)', 'results/ld_efdmix_gc_proto1_seed{s}',                  'reused Table IV run'),
            'ldgc_k3':              ('LD-EFDMix-GC  K={3}',                      f'{RAW}/ld_efdmix_gc_proto1_seed{{s}}_ldgc_k3',         'new run'),
            'ldgc_k4':              ('LD-EFDMix-GC  K={4}',                      f'{RAW}/ld_efdmix_gc_proto1_seed{{s}}_ldgc_k4',         'new run'),
            'ldgc_k2_control':      ('LD-EFDMix-GC  K={2} re-run (control)',     f'{RAW}/ld_efdmix_gc_proto1_seed{{s}}_ldgc_k2_control', 'new run'),
            'efdmix_k2':    ('Global EFDMix  K={2}',                     f'{RAW}/efdmix_proto1_seed{{s}}_efdmix_k2',             'new run'),
            'efdmix_k12_published': ('Global EFDMix  K={1,2} (baseline, Table IV)', 'results/efdmix_proto1_seed{s}',                     'reused Table IV run'),
        }
        STAGE_ARMS, REF, CTRL, GLB = ['ldgc_k1', 'ldgc_k3', 'ldgc_k4'], 'ldgc_k2', 'ldgc_k2_control', 'efdmix_k2'
    else:
        REF_K = 1
        tab = {2: 'V', 3: 'VI'}[protocol]
        ARMS = {
            'ldgc_k1':              (f'LD-EFDMix-GC  K={{1}} (full model, Table {tab})', f'results/ld_efdmix_gc_proto{P_}_seed{{s}}_man_tuned', f'reused Table {tab} run'),
            'ldgc_k2':              ('LD-EFDMix-GC  K={2}',                      f'{RAW}/ld_efdmix_gc_proto{P_}_seed{{s}}_ldgc_k2',      'new run'),
            'ldgc_k3':              ('LD-EFDMix-GC  K={3}',                      f'{RAW}/ld_efdmix_gc_proto{P_}_seed{{s}}_ldgc_k3',      'new run'),
            'ldgc_k4':              ('LD-EFDMix-GC  K={4}',                      f'{RAW}/ld_efdmix_gc_proto{P_}_seed{{s}}_ldgc_k4',      'new run'),
            'ldgc_k1_control':      ('LD-EFDMix-GC  K={1} re-run (control)',     f'{RAW}/ld_efdmix_gc_proto{P_}_seed{{s}}_ldgc_k1_control', 'new run'),
            'efdmix_k1':            ('Global EFDMix  K={1}',                     f'{RAW}/efdmix_proto{P_}_seed{{s}}_efdmix_k1',          'new run'),
            'efdmix_k12_published': (f'Global EFDMix  K={{1,2}} (baseline, Table {tab})', f'results/efdmix_proto{P_}_seed{{s}}',        f'reused Table {tab} run'),
        }
        STAGE_ARMS, REF, CTRL, GLB = ['ldgc_k2', 'ldgc_k3', 'ldgc_k4'], 'ldgc_k1', 'ldgc_k1_control', 'efdmix_k1'
    GLB_PUB = 'efdmix_k12_published'


def load_run(arm, s):
    d = ARMS[arm][1].format(s=s)
    f = os.path.join(d, 'test_metrics.json')
    if not os.path.isfile(f):
        return None
    r = json.load(open(f))
    m = r['metrics']
    hist = r['history']['val_mAP']
    best = r.get('best_epoch')
    if best is None:                       # older runs predate the field: first maximum of the validation curve (train.py logic)
        best = int(np.argmax(hist))
    return {'arm': arm, 'title': ARMS[arm][0], 'seed': s, 'source': ARMS[arm][2], 'run_dir': d,
            'mAP': 100 * m['mAP'], 'CF1': 100 * m['CF1'], 'OF1': 100 * m['OF1'],
            'per_label_AP': {l: 100 * a for l, a in zip(LABELS, m['per_label_AP'])},
            'best_epoch': best, 'epochs_run': r.get('epochs_run', len(hist)), 'val_mAP': 100 * r['val_mAP'],
            'resolved_config': yaml.safe_load(open(os.path.join(d, 'config.yaml')))}


def collect():
    runs = {}
    for arm in ARMS:
        for s in SEEDS:
            r = load_run(arm, s)
            if r:
                runs.setdefault(arm, {})[s] = r
                p = os.path.join(OUT, arm, f'seed{s}.json')
                os.makedirs(os.path.dirname(p), exist_ok=True)
                json.dump(r, open(p, 'w'), indent=2)
    return runs


def vec(runs, arm, key, seeds):
    return np.array([runs[arm][s][key] if key in ('mAP', 'CF1', 'OF1', 'best_epoch', 'epochs_run') else runs[arm][s]['per_label_AP'][key]
                     for s in seeds], float)


def paired(runs, a, b, key='mAP'):
    """a - b on the common seeds. Rule: same sign in >=4 of 5 seeds AND two-sided paired t p<0.05."""
    seeds = [s for s in SEEDS if s in runs.get(a, {}) and s in runs.get(b, {})]
    d = vec(runs, a, key, seeds) - vec(runs, b, key, seeds)
    n = len(d)
    out = {'a': a, 'b': b, 'n': n, 'mean_diff': d.mean() if n else np.nan, 'std_diff': d.std() if n else np.nan,
           'n_a_wins': int((d > 0).sum()), 'n_b_wins': int((d < 0).sum()), 'diffs': [round(float(x), 2) for x in d]}
    if n >= 3 and d.std(ddof=1) > 0:
        t, p = stats.ttest_1samp(d, 0.0)
        out.update(t=float(t), p=float(p))
    else:
        out.update(t=np.nan, p=np.nan)
    consistent = max(out['n_a_wins'], out['n_b_wins']) >= 4 and n == 5
    out['supported'] = bool(consistent and out['p'] < 0.05)
    out['direction'] = ('a>b' if d.mean() > 0 else 'a<b') if out['supported'] else 'no clear difference'
    return out


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--protocol', type=int, default=1, choices=[1, 2, 3])
    configure(ap.parse_args().protocol)
    RK = REF_K
    runs = collect()
    lines = []
    P = lambda s='': (print(s), lines.append(s))
    have = {a: sorted(runs.get(a, {})) for a in ARMS}
    P('Runs found per arm: ' + ', '.join(f'{a}:{len(v)}' for a, v in have.items()))

    # ---------------- summary.csv ----------------
    rows = []
    ref_mean = vec(runs, REF, 'mAP', SEEDS).mean() if len(have[REF]) == 5 else np.nan
    ctl_mean = vec(runs, CTRL, 'mAP', have[CTRL]).mean() if have[CTRL] else np.nan
    for arm in ARMS:
        if not have[arm]:
            continue
        sd = have[arm]
        row = {'arm': arm, 'title': ARMS[arm][0], 'source': ARMS[arm][2], 'n_seeds': len(sd)}
        for k in ('mAP', 'CF1', 'OF1'):
            v = vec(runs, arm, k, sd); row[f'{k}_mean'] = v.mean(); row[f'{k}_std'] = v.std()
        row['delta_mAP_vs_ref'] = row['mAP_mean'] - ref_mean
        row['delta_mAP_vs_control'] = row['mAP_mean'] - ctl_mean
        for l in LABELS:
            v = vec(runs, arm, l, sd); row[f'AP_{l}_mean'] = v.mean(); row[f'AP_{l}_std'] = v.std()
        row['mean_label_AP'] = float(np.mean([row[f'AP_{l}_mean'] for l in LABELS]))
        row['epochs_run_mean'] = vec(runs, arm, 'epochs_run', sd).mean()
        row['best_epoch_mean'] = vec(runs, arm, 'best_epoch', sd).mean()
        rows.append(row)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    P('\n=== Table: target-test metrics, mean ± std over seeds (population std, as in Table IV)')
    P(f'{"arm":50s} n   mAP          CF1          OF1          dmAP vs ref     dmAP vs ctrl  epochs  best_ep')
    for r in rows:
        P(f'{r["title"]:50s} {r["n_seeds"]}  {r["mAP_mean"]:5.1f}±{r["mAP_std"]:3.1f}   {r["CF1_mean"]:5.1f}±{r["CF1_std"]:3.1f}   '
          f'{r["OF1_mean"]:5.1f}±{r["OF1_std"]:3.1f}   {r["delta_mAP_vs_ref"]:+6.2f}          {r["delta_mAP_vs_control"]:+6.2f}'
          f'            {r["epochs_run_mean"]:5.1f}   {r["best_epoch_mean"]:5.1f}')
    P('\n=== Per-label AP (mean over seeds)')
    P(f'{"arm":50s} ' + ' '.join(f'{l:>9s}' for l in LABELS) + '   mean')
    for r in rows:
        P(f'{r["title"]:50s} ' + ' '.join(f'{r["AP_" + l + "_mean"]:9.1f}' for l in LABELS) + f'   {r["mean_label_AP"]:5.1f}')

    # ---------------- paired comparisons ----------------
    comps = []
    def add(a, b, name, key='mAP'):
        if have[a] and have[b]:
            c = paired(runs, a, b, key); c['name'] = name; c['metric'] = key; comps.append(c)
    for arm in STAGE_ARMS:
        add(arm, REF, f'{arm} - K{RK}(published runs)'); add(arm, CTRL, f'{arm} - K{RK}(control)')
    add(CTRL, REF, f'K{RK} control - K{RK}(published runs)  [code-version check]')
    add(REF, GLB, f'LD-GC K{RK}(published) - global EFDMix K{RK}'); add(CTRL, GLB, f'LD-GC K{RK}(control) - global EFDMix K{RK}')
    add(GLB, GLB_PUB, f'global EFDMix K{RK} - global EFDMix K12 (context)')
    add(REF, GLB_PUB, f'LD-GC K{RK}(published) - global EFDMix K12 (context)')
    for arm in STAGE_ARMS:                                         # also CF1 / OF1 for the stage comparisons (information only)
        add(arm, REF, f'{arm} - K{RK}(published runs)', 'CF1'); add(arm, REF, f'{arm} - K{RK}(published runs)', 'OF1')
    mains = [c for c in comps if c['metric'] == 'mAP' and c['a'] in STAGE_ARMS and c['b'] == REF]
    if len(mains) == 3:
        for c, ha in zip(mains, holm(np.array([c['p'] for c in mains]))):
            c['p_holm_info'] = float(ha)
    P('\n=== Paired per-seed differences (a - b), rule: same sign in >=4/5 seeds AND paired t-test p<0.05')
    P(f'{"comparison":58s} metric n  mean±std(diff)   a wins/b wins  t      p      Holm-p  per-seed diffs                 -> verdict')
    for c in comps:
        P(f'{c["name"]:58s} {c["metric"]:5s} {c["n"]}  {c["mean_diff"]:+5.2f}±{c["std_diff"]:4.2f}     {c["n_a_wins"]}/{c["n_b_wins"]}'
          f'           {c["t"]:+5.2f}  {c["p"]:.3f}  {c.get("p_holm_info", float("nan")):.3f}   {str(c["diffs"]):30s} -> {c["direction"]}')
    with open(os.path.join(OUT, 'paired.csv'), 'w', newline='') as f:
        keys = ['name', 'metric', 'a', 'b', 'n', 'mean_diff', 'std_diff', 'n_a_wins', 'n_b_wins', 't', 'p', 'p_holm_info', 'supported', 'direction', 'diffs']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(comps)

    # ---------------- outcome per decision rule ----------------
    if all(len(have[a]) == 5 for a in [REF, CTRL] + STAGE_ARMS):
        P(f'\n=== Outcome: a stage verdict counts only if it holds against BOTH K={{{RK}}} references (published runs and control)')
        verdicts = {}
        for arm in STAGE_ARMS:
            c1, c2 = paired(runs, arm, REF), paired(runs, arm, CTRL)
            if c1['supported'] and c2['supported'] and c1['mean_diff'] * c2['mean_diff'] > 0:
                verdicts[arm] = 'ref better' if c1['mean_diff'] < 0 else 'stage better'
            else:
                verdicts[arm] = 'no clear difference'
            P(f'  {arm}: vs Table IV -> {c1["direction"]} (p={c1["p"]:.3f}, {max(c1["n_a_wins"], c1["n_b_wins"])}/5 consistent); '
              f'vs control -> {c2["direction"]} (p={c2["p"]:.3f}, {max(c2["n_a_wins"], c2["n_b_wins"])}/5 consistent)  => {verdicts[arm]}')
        v = list(verdicts.values())
        if all(x == 'ref better' for x in v): out = f'A (K={{{RK}}} better than all other single stages)'
        elif any(x == 'stage better' for x in v): out = 'C (another stage better)' + ('  [mixed with ref-better verdicts]' if 'ref better' in v else '')
        elif any(x == 'ref better' for x in v): out = f'partial A (K={{{RK}}} supported over some stages only)'
        else: out = 'B (differences within noise)'
        P(f'  OUTCOME: {out}')
    else:
        P('\n(outcome not computed: not all arms have 5 seeds yet)')
    open(os.path.join(OUT, 'analysis.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
