#!/usr/bin/env python3
"""
Resumable training queue for the attention-quality (Grad-CAM perturbation) study: LD-EFDMix-GC on Split 1, seeds 0-4,
one arm per way of degrading the cached Grad-CAM maps (configs/attn_perturb/<arm>.yaml on top of common.yaml).
Results go to results_attn_perturb/ (never results/); logs to logs_attn_perturb/.

    python scripts/run_attn_perturb.py --jobs 3
    python scripts/run_attn_perturb.py --set extended   # the optional arms, after the core set is done
    python scripts/run_attn_perturb.py --dry            # print the queue and exit

Queue order is seed-major (all arms of seed 0, then seed 1, ...) so that stopping at any point leaves complete,
seed-paired blocks. A run is skipped when its test_metrics.json already exists; failed runs are retried once at the end.
Analyse with scripts/analyse_attn_perturb.py.
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
METHOD = 'ld_efdmix_gc_perturb'
# 'asbuilt' (Grad-CAM bank without flip alignment, configs/attn_perturb/asbuilt.yaml) is not queued by default; use --arms asbuilt
ARMS = {
    # reference arms, then the degradation sweep, then the "natural quality" arms
    'core': ['aligned', 'noise10', 'noise25', 'noise50', 'noise100', 'permute', 'shift8', 'blur3',
             'xsample', 'uniform', 'stage4', 'norefresh'],
    'extended': ['noise05', 'shift2', 'blur1'],
}


def run_name(arm, seed, protocol=1):
    return f'{METHOD}_proto{protocol}_seed{seed}_{arm}'


def cmd(arm, seed, out, smoke=False):
    cfgs = ['configs/attn_perturb/common.yaml', f'configs/attn_perturb/{arm}.yaml']
    if smoke:
        cfgs.append('configs/attn_perturb/smoke.yaml')
    c = [sys.executable, 'train.py', '--protocol', '1', '--method', METHOD, '--seed', str(seed),
         '--output_dir', out, '--run_name_suffix', arm, '--extra_config', *cfgs]
    return c + (['--epochs', '3'] if smoke else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=sorted(ARMS) + ['all'], default='core')
    ap.add_argument('--arms', nargs='+')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=2, help='concurrent training processes on the one GPU')
    ap.add_argument('--out', default='results_attn_perturb')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs('logs_attn_perturb', exist_ok=True)
    arms = a.arms or (ARMS['core'] + ARMS['extended'] if a.set == 'all' else ARMS[a.set])
    queue = [(arm, s) for s in a.seeds for arm in arms]
    done = lambda arm, s: os.path.isfile(os.path.join(a.out, run_name(arm, s), 'test_metrics.json'))
    todo = [q for q in queue if not done(*q)]
    print(f'{len(queue)} runs in the queue, {len(queue) - len(todo)} already done, {len(todo)} to run, jobs={a.jobs}', flush=True)
    if a.dry:
        for arm, s in todo:
            print(' '.join(cmd(arm, s, a.out)))
        return

    env = dict(os.environ)
    running, failed, attempts, t0 = [], [], {}, time.time()

    def launch(arm, s):
        name = run_name(arm, s)
        log = open(os.path.join('logs_attn_perturb', name + '.log'), 'a')
        attempts[(arm, s)] = attempts.get((arm, s), 0) + 1
        p = subprocess.Popen(cmd(arm, s, a.out), stdout=log, stderr=subprocess.STDOUT, env=env)
        running.append((p, arm, s, log, time.time()))
        print(f'[{time.strftime("%H:%M:%S")}] start  {name} (attempt {attempts[(arm, s)]})', flush=True)

    pending = list(todo)
    while pending or running:
        while pending and len(running) < a.jobs:
            launch(*pending.pop(0))
        time.sleep(5)
        for item in list(running):
            p, arm, s, log, st = item
            if p.poll() is None:
                continue
            running.remove(item)
            log.close()
            ok = p.returncode == 0 and done(arm, s)
            print(f'[{time.strftime("%H:%M:%S")}] {"done  " if ok else "FAILED"} {run_name(arm, s)} '
                  f'({(time.time() - st) / 60:.1f} min, rc={p.returncode})', flush=True)
            if not ok:
                if attempts[(arm, s)] < 2:
                    pending.append((arm, s))            # retry once, at the end of the queue
                else:
                    failed.append((arm, s))
    print(f'finished in {(time.time() - t0) / 3600:.2f} h; failed: {failed or "none"}', flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
