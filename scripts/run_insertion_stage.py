#!/usr/bin/env python3
"""
Resumable training queue for the insertion-stage study: LD-EFDMix-GC with the LD module after a SINGLE ResNet stage K,
seeds 0-4, full schedule. Everything except `resnet_insert_layers` comes from configs/tuned/proto<P>/.
Raw run folders -> results_insertion_stage/ (never results/); logs -> logs_insertion_stage/.

    python scripts/run_insertion_stage.py --protocol 1 --print-config   # resolved configs of every arm
    python scripts/run_insertion_stage.py --protocol 1 --dry            # queue only
    python scripts/run_insertion_stage.py --protocol 1 --jobs 3         # launch (resumable: finished runs are skipped)
    python scripts/run_insertion_stage.py --protocol 1 --smoke          # throwaway: W=0, R=1, 2 epochs, one seed

Arms, Split 1 (full model K={2}):
    ldgc_k1 / ldgc_k3 / ldgc_k4   LD-EFDMix-GC, single insertion stage
    efdmix_k2                     global EFDMix at stage {2} only (the baseline's fixed stages are {1,2})
    ldgc_k2_control               LD-EFDMix-GC K={2} re-run with the current code (control)
Arms, Splits 2 and 3 (full model K={1}): ldgc_k2 / ldgc_k3 / ldgc_k4, efdmix_k1, ldgc_k1_control.
The full-model reference is the main-table run of that split (results/ld_efdmix_gc_proto<P>_seed<S>), not re-run here.
Queue order is seed-major so that stopping early leaves complete seed blocks. Analyse with scripts/analyse_insertion_stage.py.
"""
import argparse, os, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

ARMS = {
    'ldgc_k1':         ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k1.yaml']),
    'ldgc_k3':         ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k3.yaml']),
    'ldgc_k4':         ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k4.yaml']),
    'efdmix_k2':       ('efdmix',       ['configs/insertion_stage/efdmix_k2.yaml']),
    'ldgc_k2_control': ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k2_control.yaml']),
}
ORDER = ['ldgc_k1', 'ldgc_k3', 'ldgc_k4', 'efdmix_k2', 'ldgc_k2_control']
# Splits 2 and 3: the full model (Table III S2/S3) is K={1}, so the stage arms are {2},{3},{4}; K={1} is re-run as the control and
# global EFDMix is moved to stage {1}. The K={1} reference = the Table V / VI runs.
ARMS.update({
    'ldgc_k2':         ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k2.yaml']),
    'ldgc_k1_control': ('ld_efdmix_gc', ['configs/insertion_stage/ldgc_k1.yaml']),
    'efdmix_k1':       ('efdmix',       ['configs/insertion_stage/efdmix_k1.yaml']),
})
ORDER_BY_PROTOCOL = {1: ORDER, 2: ['ldgc_k2', 'ldgc_k3', 'ldgc_k4', 'efdmix_k1', 'ldgc_k1_control']}
ORDER_BY_PROTOCOL[3] = ORDER_BY_PROTOCOL[2]
TABLE_IV_REF = {1: {'ld_efdmix_gc': 'results/ld_efdmix_gc_proto1_seed0/config.yaml'},
                2: {'ld_efdmix_gc': 'results/ld_efdmix_gc_proto2_seed0_man_tuned/config.yaml'},
                3: {'ld_efdmix_gc': 'results/ld_efdmix_gc_proto3_seed0_man_tuned/config.yaml'}}
for _p in (1, 2, 3):
    TABLE_IV_REF[_p]['efdmix'] = f'results/efdmix_proto{_p}_seed0/config.yaml'


def arm_configs(arm, smoke=False, protocol=1):
    """Extra configs of an arm. Splits 2/3: the Table V/VI LD-EFDMix-GC runs were launched with configs/tuned/manual_tuning.yaml
    as an extra config (it adds div_loss_weight, llam_temperature, bank_size, csu_beta, all inert for the GC model); it goes first so
    the resolved config matches the reference runs key for key, and the arm's own file then sets the insertion stage."""
    method, cfgs = ARMS[arm]
    pre = ['configs/tuned/manual_tuning.yaml'] if (protocol >= 2 and method == 'ld_efdmix_gc') else []
    return pre + cfgs + (['configs/insertion_stage/smoke.yaml'] if smoke else [])


def run_name(arm, seed, protocol=1):
    return f'{ARMS[arm][0]}_proto{protocol}_seed{seed}_{arm}'


def cmd(arm, seed, out, smoke=False, protocol=1):
    method = ARMS[arm][0]
    cfgs = arm_configs(arm, smoke, protocol)
    c = [sys.executable, 'train.py', '--protocol', str(protocol), '--method', method, '--seed', str(seed),
         '--output_dir', out, '--run_name_suffix', arm, '--extra_config', *cfgs]
    return c + (['--epochs', '2'] if smoke else [])


def resolved_config(arm, smoke=False, protocol=1):
    """Exactly what train.py will build for this arm (same loader, same override order)."""
    from train import METHOD_CONFIG_MAP
    from src.utils.config_utils import load_config, load_yaml
    method = ARMS[arm][0]
    extra = {}
    for p in arm_configs(arm, smoke, protocol):
        extra.update(load_yaml(p))
    return load_config(base_config_path='configs/base_config.yaml', method_config_path=METHOD_CONFIG_MAP.get(method),
                       tuned_dir=f'configs/tuned/proto{protocol}', method=method, extra_overrides={'debug': False, **extra})


def print_configs(arms, smoke=False, protocol=1):
    from src.utils.config_utils import load_yaml
    keys_hp = ['resnet_insert_layers', 'alpha', 'mix_prob', 'topk_ratio', 'warmup_epochs', 'gc_refresh_interval',
               'backbone_lr', 'head_lr', 'weight_decay', 'grad_clip', 'batch_size', 'num_epochs', 'early_stop_patience',
               'loss', 'gc_flip_aligned', 'select_after_warmup']
    for arm in arms:
        method = ARMS[arm][0]
        cfg = resolved_config(arm, smoke, protocol)
        ref_path = TABLE_IV_REF[protocol][method]
        ref = load_yaml(ref_path) if os.path.isfile(ref_path) else {}
        if not ref:
            print(f'\n(reference run config {ref_path} not found: printing the resolved config only)')
        print(f'\n=== {arm}  (method={method}, split {protocol})')
        for k in keys_hp:
            print(f'    {k:22s} {cfg.get(k, "-")!s:24s}' + ('' if not ref or cfg.get(k) == ref.get(k) else f'  <-- reference run: {ref.get(k, "-")}'))
        if ref:
            diff = sorted(k for k in set(cfg) | set(ref) if cfg.get(k) != ref.get(k))
            print(f'    keys differing from the reference run config: {diff}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', type=int, default=1, choices=[1, 2, 3], help='split (target = UCM / AID / DFC15)')
    ap.add_argument('--arms', nargs='+', default=None, choices=sorted(ARMS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--out', default='results_insertion_stage')
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--print-config', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.chdir(ROOT)
    a.arms = a.arms or ORDER_BY_PROTOCOL[a.protocol]
    if a.print_config:
        print_configs(a.arms, protocol=a.protocol)
        return
    if a.smoke:
        a.out, a.jobs = os.path.join(os.environ.get('INSERTION_STAGE_SMOKE_DIR', '/tmp/insertion_stage_smoke')), min(a.jobs, 3)
        a.seeds = a.seeds[:1]
        print_configs(a.arms, smoke=True, protocol=a.protocol)
    os.makedirs('logs_insertion_stage' if not a.smoke else a.out, exist_ok=True)
    logdir = 'logs_insertion_stage' if not a.smoke else a.out
    queue = [(arm, s) for s in a.seeds for arm in a.arms]
    done = lambda arm, s: os.path.isfile(os.path.join(a.out, run_name(arm, s, a.protocol), 'test_metrics.json'))
    todo = [q for q in queue if not done(*q)]
    print(f'{len(queue)} runs in the queue, {len(queue) - len(todo)} already done, {len(todo)} to run, jobs={a.jobs}', flush=True)
    if a.dry:
        for arm, s in todo:
            print(' '.join(cmd(arm, s, a.out, protocol=a.protocol)))
        return

    env = dict(os.environ)
    running, failed, attempts, pending = [], [], {}, list(todo)

    def launch(arm, s):
        name = run_name(arm, s, a.protocol)
        log = open(os.path.join(logdir, name + '.log'), 'a')
        attempts[(arm, s)] = attempts.get((arm, s), 0) + 1
        p = subprocess.Popen(cmd(arm, s, a.out, a.smoke, a.protocol), stdout=log, stderr=subprocess.STDOUT, env=env)
        running.append((p, arm, s, log, time.time()))
        print(f'[{time.strftime("%H:%M:%S")}] start  {name} (attempt {attempts[(arm, s)]})', flush=True)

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
            print(f'[{time.strftime("%H:%M:%S")}] {"done " if ok else "FAILED"} {run_name(arm, s, a.protocol)} '
                  f'({(time.time() - st) / 60:.1f} min, rc={p.returncode})', flush=True)
            if not ok:
                if attempts[(arm, s)] < 2:
                    pending.append((arm, s))      # retry once, at the end of the queue
                else:
                    failed.append((arm, s))
    print('ALL DONE' if not failed else f'FAILED RUNS: {failed}', flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
