#!/usr/bin/env python3
"""
train.py — train one method on one split with one seed, then evaluate it on the held-out target domain.

Usage (from the repository root):
    python train.py --protocol 1 --method ld_efdmix_gc --seed 0     # split 1 = target UCM (2 = AID, 3 = DFC15)
    python train.py --protocol 1 --method bce --seed 0              # ERM baseline
    python train.py --protocol 1 --method oracle --seed 0           # within-domain upper bound

Methods: see src/models/models.py (MODEL_REGISTRY). Hyper-parameters: configs/base_config.yaml, then the method's
defaults (METHOD_CONFIG_MAP below), then configs/tuned/proto<P>/{base,<method>}.yaml, then any --extra_config files.
Writes results/<method>_proto<P>_seed<S>[_<suffix>]/{config.yaml, test_metrics.json, checkpoints/best_model.pth}.
"""
# faulthandler first: a C-level crash (PIL, libjpeg, CUDA, BLAS) then prints a Python stack trace to stderr.
import faulthandler, sys, signal
faulthandler.enable(file=sys.stderr, all_threads=True)

# `kill -USR1 <pid>` dumps the stack of a hung run to stderr without stopping it.
try:
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True,
                          chain=False)
except (AttributeError, ValueError):
    # SIGUSR1 doesn't exist on Windows; ignore there.
    pass

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["GDAL_NUM_THREADS"] = "1"

import json, argparse, time, copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.multiprocessing as mp

# Force the cap-N=1 setting at the torch level too — env vars only catch
# libraries that read them at first import, which is not all of them.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# Batches travel between DataLoader workers and the main process through file descriptors, not /dev/shm files.
torch.multiprocessing.set_sharing_strategy('file_descriptor')

sys.path.insert(0, os.path.dirname(__file__))
from src.datasets import (build_protocol, build_dataset, MultiDomainDataset,
                           DomainBalancedSampler, SHARED_LABELS, NUM_LABELS,
                           LabelMatchedDomainBalancedSampler)
from src.models   import build_model, MODEL_REGISTRY
from src.losses   import build_loss
from src.training import compute_metrics
from src.training.metrics import find_optimal_thresholds
from src.utils    import load_config, save_yaml


# Method-specific default configs (merged before the tuned configs). Methods not listed have none.
METHOD_CONFIG_MAP = {
    'mixstyle':    'configs/baselines/mixstyle_config.yaml',
    'csu':         'configs/baselines/csu_config.yaml',
    'efdmix':      'configs/baselines/efdmix_config.yaml',
    'swad':        'configs/baselines/swad_config.yaml',
    'ld_mixstyle': 'configs/ld_mixstyle_config.yaml',
    'a6_no_bank':  'configs/ablations/a6_no_bank.yaml',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--protocol',        type=int, required=True,
                   choices=[1, 2, 3], help='split: target domain 1 = UCM, 2 = AID, 3 = DFC15')
    p.add_argument('--method',          type=str, required=True)
    p.add_argument('--seed',            type=int, default=42)
    p.add_argument('--output_dir',      type=str, default='results')
    p.add_argument('--config',          type=str,
                   default='configs/base_config.yaml')
    p.add_argument('--extra_config',    type=str, nargs='+', default=None,
                   help='Additional YAML config(s) merged (in order) on top of all others '
                        '(sensitivity runs, insertion-stage and attention-quality studies).')
    p.add_argument('--run_name_suffix', type=str, default='',
                   help='Optional suffix appended to the result folder name '
                        '(e.g. "tau_4p0") to distinguish sensitivity runs.')
    p.add_argument('--no_hpo',          action='store_true',
                   help='ignore configs/tuned/ (use base + method defaults only)')
    p.add_argument('--epochs',          type=int, default=None)
    p.add_argument('--within_domain',   action='store_true',
                   help='Within-domain mode: train & eval on target domain only.')
    p.add_argument('--debug',           action='store_true')
    return p.parse_args()


def set_seed(seed):
    import random; random.seed(seed)
    np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _protocol_meta(protocol: int, cfg: dict):
    """Return (target_key, n_source_domains, label_names) for a protocol (= split)."""
    target_map = {1: 'ucm', 2: 'aid', 3: 'dfc15'}
    return target_map[protocol], 2, SHARED_LABELS


def _worker_init_fn(worker_id: int) -> None:
    """
    Called inside each DataLoader worker right after it spawns.

    Three jobs:
      1. Re-seed the worker's RNGs so different workers don't produce
         identical augmentations (PyTorch already handles torch's RNG, but
         numpy and random need explicit handling).
      2. Re-pin the worker's BLAS/OMP thread count to 1 (spawned workers do
         not always inherit the env vars; many BLAS threads per worker cause
         contention).
      3. Register faulthandler inside the worker as well, so if the worker
         segfaults you get a stack trace from its own stderr (which is piped
         back to the parent log).
    """
    import faulthandler, sys, os, random, signal as _signal
    faulthandler.enable(file=sys.stderr, all_threads=True)
    try:
        faulthandler.register(_signal.SIGUSR1, file=sys.stderr,
                              all_threads=True, chain=False)
    except (AttributeError, ValueError):
        pass

    base_seed = torch.initial_seed() % (2**32)
    seed = (base_seed + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)

    # Belt-and-braces: re-set thread caps inside the worker.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


# ── Stall watchdog ───────────────────────────────────────────────────────────
# Optional background thread that watches for hung epochs: if no epoch starts for TRAIN_STALL_TIMEOUT seconds
# (env var; unset = disabled), it dumps the stack of all threads to stderr and exits with code 124.
_WATCHDOG_LAST_TICK = [0.0]      # mutable container so closure can mutate
_WATCHDOG_TIMEOUT_S = [0.0]
_WATCHDOG_STARTED   = [False]

def _watchdog_tick() -> None:
    """Call at the start of each epoch to reset the stall timer."""
    _WATCHDOG_LAST_TICK[0] = time.time()

def _start_watchdog_if_enabled() -> None:
    """Start the watchdog thread if TRAIN_STALL_TIMEOUT is set in the env."""
    import threading, os as _os
    if _WATCHDOG_STARTED[0]:
        return
    timeout_str = _os.environ.get("TRAIN_STALL_TIMEOUT", "")
    if not timeout_str:
        return
    try:
        timeout = float(timeout_str)
    except ValueError:
        print(f"[WATCHDOG] invalid TRAIN_STALL_TIMEOUT={timeout_str!r}; disabled",
              flush=True)
        return
    if timeout <= 0:
        return

    _WATCHDOG_TIMEOUT_S[0] = timeout
    _WATCHDOG_LAST_TICK[0] = time.time()

    def _loop():
        while True:
            time.sleep(min(_WATCHDOG_TIMEOUT_S[0] / 4.0, 30.0))
            elapsed = time.time() - _WATCHDOG_LAST_TICK[0]
            if elapsed > _WATCHDOG_TIMEOUT_S[0]:
                sys.stderr.write(
                    f"\n[WATCHDOG] no epoch tick for {elapsed:.0f}s "
                    f"(limit={_WATCHDOG_TIMEOUT_S[0]:.0f}s) — dumping traces "
                    f"and exiting.\n")
                sys.stderr.flush()
                try:
                    faulthandler.dump_traceback(file=sys.stderr,
                                                all_threads=True)
                except Exception:
                    pass
                sys.stderr.flush()
                os._exit(124)        # _exit: finalizers could hang too; 124 = timeout, by convention

    t = threading.Thread(target=_loop, name="stall-watchdog", daemon=True)
    t.start()
    _WATCHDOG_STARTED[0] = True
    print(f"[WATCHDOG] enabled, stall limit = {timeout:.0f}s", flush=True)


def build_dataloaders(protocol, cfg, seed, method, within_domain=False):
    img_size   = cfg.get('img_size', 224)
    batch_size = cfg.get('batch_size', 32)
    nw         = cfg.get('num_workers', 2)     # default 2; a config may raise it

    target_key, n_src_domains, label_names = _protocol_meta(protocol, cfg)

    # Ensure batch_size is divisible by n_src_domains
    if batch_size % n_src_domains != 0:
        batch_size = (batch_size // n_src_domains) * n_src_domains
        if batch_size == 0:
            batch_size = n_src_domains
        print(f"[INFO] batch_size adjusted to {batch_size} "
              f"(divisible by {n_src_domains} source domains)")
        cfg['batch_size'] = batch_size

    if within_domain or method == 'oracle':
        # Within-domain: train/val/test all on the target domain
        img_dir  = cfg[f'{target_key}_image_dir']
        csv_path = cfg[f'{target_key}_csv']

        train_ds = build_dataset(target_key, img_dir, csv_path,
                                 'train', img_size, seed)
        val_ds   = build_dataset(target_key, img_dir, csv_path,
                                 'val',   img_size, seed)
        test_ds  = build_dataset(target_key, img_dir, csv_path,
                                 'test',  img_size, seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=nw, pin_memory=False,
                                  persistent_workers=True, timeout=60,
                                  worker_init_fn=_worker_init_fn,
                                  prefetch_factor=2)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                                  shuffle=False, num_workers=nw, pin_memory=False,
                                  persistent_workers=True, timeout=60,
                                  worker_init_fn=_worker_init_fn,
                                  prefetch_factor=2)
        test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                                  shuffle=False, num_workers=0, pin_memory=False)
        return train_loader, val_loader, test_loader, [train_ds]

    src_train, target_ds = build_protocol(protocol, cfg, 'train', img_size, seed)
    src_val,   _         = build_protocol(protocol, cfg, 'val',   img_size, seed)

    _aligned = cfg.get('gc_flip_aligned')
    if _aligned is None:        # not set in the config: whatever the model class does (True for the ResNet *_gc models)
        _aligned = bool(getattr(MODEL_REGISTRY.get(method), 'flip_aligned_bank', False))
    if _aligned:
        # Flip-aligned Grad-CAM bank: the train datasets report which flips they applied (as part of sample_indices),
        # so cached maps can be stored un-flipped and re-flipped to the current view.
        from src.datasets.base_dataset import enable_flip_recording
        for _ds in src_train:
            enable_flip_recording(_ds)
    multi_train  = MultiDomainDataset(src_train)
    multi_val    = MultiDomainDataset(src_val)
    if "no_matched" in method:
        sampler      = DomainBalancedSampler(src_train, batch_size)
    else:
        sampler      = LabelMatchedDomainBalancedSampler(src_train, batch_size)
    train_loader = DataLoader(multi_train, batch_sampler=sampler,
                              num_workers=nw, pin_memory=False,
                              persistent_workers=True, timeout=60,
                              worker_init_fn=_worker_init_fn,
                              prefetch_factor=2)
    val_loader   = DataLoader(multi_val,   batch_size=batch_size,
                              shuffle=False, num_workers=nw, pin_memory=False,
                              persistent_workers=True, timeout=60,
                              worker_init_fn=_worker_init_fn,
                              prefetch_factor=2)
    test_loader  = DataLoader(target_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, val_loader, test_loader, src_train


def _amp_dtype(cfg, device):
    """cfg['amp'] in {'bf16','fp16'} -> torch dtype (CUDA only); anything else -> None (fp32, unchanged)."""
    if device.type != 'cuda':
        return None
    return {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(cfg.get('amp'))


def train_epoch(model, loader, optimizer, criterion, device, cfg, method,
                amp_dtype=None, scaler=None, iter_scheduler=None):
    model.train()
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        imgs, labels, domain_ids, sample_indices = batch
        imgs           = imgs.to(device)
        labels         = labels.to(device)
        domain_ids     = domain_ids.to(device)
        sample_indices = sample_indices.to(device)

        optimizer.zero_grad()

        # autocast is a no-op unless cfg['amp'] is set
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if method.startswith('ld_mixstyle') or method.startswith('ld_efdmix') \
                or method.startswith('ld_csu') or \
                method in ('a1_no_llam', 'a2_no_matched', 'a3_shared_lambda',
                                'a4_no_warmup', 'a5_uniform', 'a6_no_bank'):

                if method.endswith('_gc') or getattr(model, 'needs_sample_indices', False):
                    # GradCAM models need sample_indices for bank lookup
                    out = model(imgs, labels, domain_ids, sample_indices)
                else:
                    out = model(imgs, labels, domain_ids)
                if isinstance(out, tuple):
                    logits, div_loss = out
                    loss = criterion(logits, labels) + \
                           cfg.get('div_loss_weight', 0.1) * div_loss
                else:
                    loss = criterion(out, labels)
            else:
                logits = model(imgs, labels, domain_ids)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            continue

        if scaler is not None:                       # fp16 only
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
            optimizer.step()
        if iter_scheduler is not None:               # per-iteration LR schedule, if the optimizer setup provides one
            iter_scheduler.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device, thresholds=None, amp_dtype=None):
    model.eval()
    all_targets, all_probs = [], []
    for batch in loader:
        imgs, labels, _, _ = batch
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(imgs.to(device))
        if isinstance(out, tuple):
            out = out[0]
        out = out.float()
        probs = torch.sigmoid(out).cpu().numpy()
        probs = np.clip(probs, 0.0, 1.0)
        all_targets.append(labels.cpu().numpy())
        all_probs.append(probs)

    t_arr = np.concatenate(all_targets)
    p_arr = np.concatenate(all_probs)

    if thresholds is None:
        thresholds = find_optimal_thresholds(t_arr, p_arr)

    return compute_metrics(t_arr, p_arr, thresholds=thresholds), thresholds


# ── SWAD weight averaging helper ─────────────────────────────────────────────
class SWADAccumulator:
    """
    Dense stochastic weight averaging (Cha et al., NeurIPS 2021).
    Averages model weights across a window of epochs that spans the
    loss-valley region, producing flatter, more generalizable minima.
    """
    def __init__(self, model, start_frac=0.7, end_frac=0.9, freq=1):
        self.start_frac = start_frac
        self.end_frac   = end_frac
        self.freq       = freq
        self._swa_state = copy.deepcopy(model.state_dict())
        self._n         = 0

    def update(self, model, epoch, total_epochs):
        lo = int(self.start_frac * total_epochs)
        hi = int(self.end_frac   * total_epochs)
        if lo <= epoch < hi and (epoch - lo) % self.freq == 0:
            sd = model.state_dict()
            for k in self._swa_state:
                self._swa_state[k] = (self._swa_state[k] * self._n +
                                      sd[k].float()) / (self._n + 1)
            self._n += 1

    def averaged_state(self):
        return self._swa_state if self._n > 0 else None


def main():
    args = parse_args()
    set_seed(args.seed)

    method_cfg_path = METHOD_CONFIG_MAP.get(args.method)
    # Per-protocol tuned directory: configs/tuned/proto{P}/
    tuned_dir       = None if args.no_hpo else \
                      os.path.join('configs/tuned', f'proto{args.protocol}')

    # Extra configs are merged last, so they override everything
    extra_yaml: dict = {}
    for extra_path in (args.extra_config or []):
        if os.path.isfile(extra_path):
            from src.utils.config_utils import load_yaml
            extra_yaml.update(load_yaml(extra_path))
            print(f"[INFO] Loaded extra config: {extra_path}")
        else:
            print(f"[WARN] extra config not found, ignored: {extra_path}")

    cfg = load_config(
        base_config_path   = args.config,
        method_config_path = method_cfg_path,
        tuned_dir          = tuned_dir,
        method             = args.method,
        extra_overrides    = {
            'debug': args.debug,
            **(({'num_epochs': args.epochs} if args.epochs else {})),
            **extra_yaml,
        }
    )
    if args.debug:
        cfg['num_epochs'] = 3
        cfg['batch_size'] = max(cfg.get('num_labels', NUM_LABELS), 8)

    suffix   = '_within' if args.within_domain else ''
    name_sfx = f"_{args.run_name_suffix}" if args.run_name_suffix else ''
    run_name = f"{args.method}_proto{args.protocol}_seed{args.seed}{suffix}{name_sfx}"
    out_dir  = os.path.join(args.output_dir, run_name)
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    save_yaml(cfg, os.path.join(out_dir, 'config.yaml'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  Method   : {args.method}")
    print(f"  Protocol : {args.protocol}  (within={args.within_domain})")
    print(f"  Seed     : {args.seed}")
    print(f"  Device   : {device}")
    print(f"{'='*60}")

    train_loader, val_loader, test_loader, src_datasets = \
        build_dataloaders(args.protocol, cfg, args.seed, args.method,
                          args.within_domain)

    model     = build_model(args.method, cfg).to(device)
    criterion = build_loss(cfg.get('loss', 'bce'), cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_params:,}\n")

    num_epochs = cfg.get('num_epochs', 100)
    amp_dtype  = _amp_dtype(cfg, device)
    scaler     = torch.amp.GradScaler('cuda') if amp_dtype == torch.float16 else None
    iter_scheduler = None

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ['conv1','bn1','layer1','layer2','layer3','layer4']):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = [{'params': backbone_params, 'lr': cfg.get('backbone_lr', 1e-4)},
                    {'params': head_params,     'lr': cfg.get('head_lr', 1e-3)}]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.get('weight_decay', 1e-4))

    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6)

    # SWAD accumulator (only for method == 'swad')
    swad = SWADAccumulator(
        model,
        start_frac = cfg.get('swad_start', 0.7),
        end_frac   = cfg.get('swad_end',   0.9),
        freq       = cfg.get('swad_freq',  1),
    ) if args.method == 'swad' else None

    best_val_map, patience_cnt = 0.0, 0
    # select_after_warmup: pick the best-val checkpoint only among epochs where the LD/GC phase is active
    # (epoch >= warmup_epochs, source-val only). Off by default -> unchanged behaviour for every other run.
    select_from = cfg.get('warmup_epochs', 0) if cfg.get('select_after_warmup', False) else 0
    best_epoch  = None
    if select_from:
        print(f"  Checkpoint selection restricted to epochs >= {select_from} (after LD warm-up)")
    patience = cfg.get('early_stop_patience', 15)
    history  = {'train_loss': [], 'val_mAP': []}

    _start_watchdog_if_enabled()
    run_t0, epochs_run = time.time(), 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(num_epochs):
        _watchdog_tick()
        t0 = time.time()
        if hasattr(model, 'update_schedule'):
            model.update_schedule(epoch)

        # ── GradCAM refresh for GC models ──────────────────────────────────
        if hasattr(model, 'should_refresh') and model.should_refresh(epoch):
            model.refresh_gradcam(train_loader, device)

        train_loss              = train_epoch(model, train_loader, optimizer,
                                              criterion, device, cfg, args.method,
                                              amp_dtype, scaler, iter_scheduler)
        val_metrics, val_thresh = evaluate(model, val_loader, device, amp_dtype=amp_dtype)
        val_map                 = val_metrics['mAP']
        if scheduler is not None:
            scheduler.step()
        epochs_run += 1

        if swad is not None:
            swad.update(model, epoch, num_epochs)

        print(f"  Ep {epoch+1:3d}/{num_epochs} | loss={train_loss:.4f} | "
              f"val_mAP={val_map:.4f} | {time.time()-t0:.1f}s")

        history['train_loss'].append(train_loss)
        history['val_mAP'].append(val_map)

        if val_map > best_val_map and epoch >= select_from:
            best_val_map = val_map
            best_epoch   = epoch
            patience_cnt = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        **({'optimizer_state': optimizer.state_dict()}
                           if cfg.get('save_optimizer_state', True) else {}),
                        'val_mAP': val_map, 'cfg': cfg,
                        'val_thresholds': val_thresh.tolist()},
                       os.path.join(ckpt_dir, 'best_model.pth'))
        else:
            if epoch > cfg.get('warmup_epochs', 0):
                patience_cnt += 1
                if patience_cnt >= patience:
                    print(f"  Early stop at epoch {epoch+1}"); break

    if select_from and best_epoch is None:
        raise RuntimeError(f"select_after_warmup: training ended after {epochs_run} epochs, before the LD warm-up "
                           f"({select_from} epochs) was over, so no checkpoint was eligible (--epochs too small?)")
    train_time_s = time.time() - run_t0
    peak_mem_gb  = torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0.0

    # ── Test evaluation ──────────────────────────────────────────────────────
    ckpt = torch.load(os.path.join(ckpt_dir, 'best_model.pth'), map_location=device)

    # For SWAD: if averaging happened, load averaged weights
    if swad is not None and swad.averaged_state() is not None:
        print("  SWAD: loading averaged model weights.")
        model.load_state_dict(swad.averaged_state(), strict=False)
        # Re-evaluate on val to get thresholds for SWAD model
        _, val_thresh = evaluate(model, val_loader, device)
        saved_thresholds = val_thresh
    else:
        model.load_state_dict(ckpt['model_state'])
        n_labels = cfg.get('num_labels', NUM_LABELS)
        saved_thresholds = np.array(ckpt.get('val_thresholds',
                                              [0.5] * n_labels), dtype=np.float32)

    test_metrics, _ = evaluate(model, test_loader, device,
                                thresholds=saved_thresholds, amp_dtype=amp_dtype)

    active_labels = SHARED_LABELS

    print(f"\n{'='*60}")
    print(f"  TEST — {args.method} proto{args.protocol} seed{args.seed}{suffix}")
    print(f"  mAP={test_metrics['mAP']:.4f}  "
          f"CF1={test_metrics['CF1']:.4f}  OF1={test_metrics['OF1']:.4f}")
    for name, ap in zip(active_labels, test_metrics['per_label_AP']):
        print(f"    {name[:30]:30s}: {ap:.4f}")

    results = {'method': args.method, 'protocol': args.protocol,
               'seed': args.seed, 'within_domain': args.within_domain,
               'metrics': test_metrics, 'val_mAP': best_val_map,
               'history': history,
               # run metadata
               'backbone': cfg.get('backbone', 'resnet50'),
               'n_params': n_params, 'epochs_run': epochs_run, 'best_epoch': best_epoch,
               'train_time_s': round(train_time_s, 1),
               'sec_per_epoch': round(train_time_s / max(epochs_run, 1), 1),
               'gpu_hours': round(train_time_s / 3600, 4),
               'peak_gpu_mem_gb': round(peak_mem_gb, 2)}
    if hasattr(model, 'extra_results'):             # per-model diagnostics (e.g. the attention-quality log)
        results['extra'] = model.extra_results()
    with open(os.path.join(out_dir, 'test_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved → {out_dir}/test_metrics.json  "
          f"({epochs_run} epochs, {train_time_s/3600:.2f} GPU-h, peak {peak_mem_gb:.1f} GiB)")
    if cfg.get('delete_checkpoint_after_test', False):
        os.remove(os.path.join(ckpt_dir, 'best_model.pth'))
    return test_metrics


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
