#!/usr/bin/env python3
"""
tune.py — Per-protocol, generalization-aware hyper-parameter search (Optuna) for all methods.

KEY DESIGN DECISIONS
════════════════════

1. Per-protocol tuning
   ─────────────────────────────────────────────────────────────────────────
   Each protocol has different source domains, so the optimal HPs may
   differ. Tuned configs are saved to configs/tuned/proto{P}/ and loaded
   automatically when train.py runs with --protocol P.

   Protocol source domains:
       P1 → sources: AID, DFC15   (target: UCM)
       P2 → sources: UCM, DFC15   (target: AID)
       P3 → sources: UCM, AID     (target: DFC15)

2. Generalization-aware validation via Leave-One-Source-Out (LOSO)
   ─────────────────────────────────────────────────────────────────────────
   Problem with source-val HPO: training on all sources and evaluating on
   a held-out split of those same sources rewards fitting source-specific
   appearance — exactly what DG methods should avoid.

   Solution: LOSO proxy evaluation.
     - For each trial, rotate through all source domains, holding one out
       completely from training (it becomes the "pseudo-target").
     - Train only on the remaining source domain(s).
     - Evaluate on the held-out source's val split.
     - Score = average LOSO val mAP across all hold-out directions.

   With 2 source domains (our case), this means:
     direction A: train on src0, evaluate on src1 val
     direction B: train on src1, evaluate on src0 val
     LOSO score  = mean(score_A, score_B)

   This measures cross-domain generalization without ever touching the
   actual test (target) domain. The strategy is validated by DomainBed
   (Gulrajani & Lopez-Paz, ICLR 2021) for HPO in DG settings.

Usage
═════
    python tune.py --all                         # all groups, P1-P3
    python tune.py --protocol 1 --all_groups     # all groups for P1 only
    python tune.py --protocol 1 --group base     # one group, one protocol
    python tune.py --protocol 1 --group ld_mixstyle  # after base is done
    python tune.py --show                        # print all tuned configs
    python tune.py --show --protocol 2           # filter by protocol
"""

import faulthandler, sys, signal
faulthandler.enable(file=sys.stderr, all_threads=True)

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


import sys, json, argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("Optuna not found.  Run: pip install optuna")
    sys.exit(1)

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.multiprocessing as mp

from src.datasets import (build_dataset, MultiDomainDataset,
                           DomainBalancedSampler, AugmentedPseudoDomain)
from src.datasets.multi_domain import LabelMatchedDomainBalancedSampler
from src.models   import build_model
from src.losses   import build_loss
from src.training import compute_metrics
from src.utils    import load_config, save_yaml, load_yaml
import gc

# ── Protocol constants ────────────────────────────────────────────────────────

_ORIG_DOMAINS    = ['ucm', 'aid', 'dfc15']
_ORIG_TARGET_MAP = {1: 'ucm', 2: 'aid', 3: 'dfc15'}


def source_domains(protocol, cfg=None):
    return [d for d in _ORIG_DOMAINS if d != _ORIG_TARGET_MAP[protocol]]


def target_name(protocol, cfg=None):
    return _ORIG_TARGET_MAP[protocol].upper()


# ── Global tunables ───────────────────────────────────────────────────────────

TUNED_BASE   = 'configs/tuned'
SEED         = 42
TUNE_EPOCHS  = 100
PATIENCE     = 15

DEFAULT_TRIALS = {
    'base':                 40,
    'ld_mixstyle':          10,
    'ld_efdmix':            20,
    'ld_csu':               10,
    'ld_mixstyle_gc':       10,
    'ld_efdmix_gc':         20,
    'ld_csu_gc':            10,
    'mixstyle':             20,
    'csu':                  20,
    'efdmix':               20,
    'swad':                 20,
}

# ── Path helpers ──────────────────────────────────────────────────────────────

def tuned_dir(protocol):
    return os.path.join(TUNED_BASE, f'proto{protocol}')

def save_tuned(protocol, group, params):
    d = tuned_dir(protocol)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{group}.yaml')
    save_yaml(params, path)
    print(f"  Saved → {path}")

def save_history(protocol, group, study):
    d = tuned_dir(protocol)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{group}_history.json')
    with open(path, 'w') as f:
        json.dump([{'number': t.number, 'value': t.value,
                    'params': t.params, 'state': str(t.state)}
                   for t in study.trials], f, indent=2)

def load_base_cfg(config_path):
    return load_config(config_path)

def load_tuned_base_cfg(config_path, protocol):
    return load_config(config_path,
                       tuned_dir=tuned_dir(protocol),
                       method='base')

def set_seed(seed):
    import random; random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _make_study(name):
    return optuna.create_study(
        study_name=name, direction='maximize',
        sampler=TPESampler(seed=SEED, multivariate=True),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=8))


# ── Domain path resolution ────────────────────────────────────────────────────

def _domain_paths(domain_key, cfg):
    return cfg[f'{domain_key}_image_dir'], cfg[f'{domain_key}_csv']


# ── LOSO data loaders ─────────────────────────────────────────────────────────

def _build_loso_loaders(cfg, protocol, held_out):
    """
    Build LOSO train/val loaders for one hold-out direction.

      train = all source domains EXCEPT held_out
      val   = held_out domain val split  (unseen during this direction's training)

    Augmented pseudo-domain fallback
    ─────────────────────────────────────────────────────────────────────────
    With 2 source domains per protocol, holding one out leaves exactly 1
    training domain — which breaks all mixing methods (MixStyle, LD-MixStyle,
    EFDMix, CSU) that require >=2 domains to draw style partners from.

    When this happens we create an AugmentedPseudoDomain: a copy of the
    sole remaining domain whose transform is replaced with a heavily augmented
    pipeline (per-channel scale, random gamma, strong colour jitter,
    blur/sharpen, autocontrast) that simulates sensor appearance variation.
    This gives mixing methods a visually distinct second domain while keeping
    labels identical and all pairing logic valid.

    The pseudo-domain is not a realistic sensor simulation — it only needs to
    differ enough in appearance statistics for meaningful mixing. The eval
    is still on a real held-out domain, so the HPO signal remains a genuine
    measure of cross-sensor generalization.
    """
    srcs       = source_domains(protocol, cfg)
    train_keys = [d for d in srcs if d != held_out]
    img        = cfg.get('img_size', 224)
    bs         = cfg.get('batch_size', 32)

    train_datasets = []
    for d in train_keys:
        img_dir, csv_path = _domain_paths(d, cfg)
        ds = build_dataset(d, img_dir, csv_path,
                           split='train', img_size=img, seed=SEED)
        train_datasets.append(ds)

    held_img, held_csv = _domain_paths(held_out, cfg)
    val_dataset = build_dataset(held_out, held_img, held_csv,
                                split='val', img_size=img, seed=SEED)

    if len(train_datasets) == 1:
        # ── Augmented pseudo-domain fallback ──────────────────────────────────
        real_domain = train_datasets[0]
        aug_domain  = AugmentedPseudoDomain(real_domain, img_size=img)
        train_datasets = [real_domain, aug_domain]
        print(f"    [LOSO] 1-domain fallback: '{train_keys[0]}' + "
              f"augmented pseudo (held_out='{held_out}')")

    sampler      = LabelMatchedDomainBalancedSampler(train_datasets, bs)
    train_loader = DataLoader(MultiDomainDataset(train_datasets),
                              batch_sampler=sampler,
                              num_workers=2, pin_memory=False, persistent_workers=True, timeout=120)
    val_loader   = DataLoader(val_dataset, batch_size=bs,
                              shuffle=False, num_workers=2, pin_memory=False, persistent_workers=True, timeout=120)
    return train_loader, val_loader

# ── Core trial runner ─────────────────────────────────────────────────────────

def _run_loso_trial_inner(trial, cfg, method, protocol, n_epochs=TUNE_EPOCHS):
    """
    Run a full LOSO trial: one training run per hold-out direction.
    Returns the average val mAP across all LOSO directions.

    With 2 source domains this is 2 runs per trial. Each run trains on
    one source domain and evaluates on the other — measuring generalization
    across sensors without leaking the actual target domain.
    """
    
    
    srcs   = source_domains(protocol, cfg)
    scores = []

    for direction_idx, held_out in enumerate(srcs):
        set_seed(SEED + trial.number * 10 + direction_idx)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        train_loader, val_loader = _build_loso_loaders(cfg, protocol, held_out)
        model     = build_model(method, cfg).to(device)
        criterion = build_loss('bce', cfg).to(device)

        iter_sched = None
        amp_dtype  = torch.bfloat16 if (cfg.get('amp') == 'bf16' and device.type == 'cuda') else None
        backbone_params, head_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad: continue
            if any(k in name for k in ['conv1', 'bn1', 'layer',
                                        'stem', 'features', 'blocks',
                                        'conv_proj', 'encoder']):
                backbone_params.append(p)
            else:
                head_params.append(p)

        optimizer = torch.optim.AdamW(
            [{'params': backbone_params, 'lr': cfg.get('backbone_lr', 1e-4)},
             {'params': head_params,     'lr': cfg.get('head_lr',     1e-3)}],
            weight_decay=cfg.get('weight_decay', 1e-4))

        best_val, patience_cnt, diverged = 0.0, 0, False
        try:
            for epoch in range(n_epochs):
                t0 = time.time()
                if hasattr(model, 'update_schedule'):
                    model.update_schedule(epoch)
                model.train()

                for imgs, labels, domain_ids, _ in train_loader:
                    imgs       = imgs.to(device)
                    labels     = labels.to(device)
                    domain_ids = domain_ids.to(device)
                    optimizer.zero_grad()

                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        out = model(imgs, labels, domain_ids)
                        if isinstance(out, tuple):
                            logits, div_loss = out
                            loss = criterion(logits, labels) + \
                                cfg.get('div_loss_weight', 0.1) * div_loss
                        else:
                            loss = criterion(out, labels)

                    if not torch.isfinite(loss):
                        print(f"  [DEBUG] Loss diverged (NaN/Inf) at epoch {epoch}! Loss: {loss.item()}")
                        diverged = True; break

                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if iter_sched is not None:
                        iter_sched.step()


                if diverged: break

                model.eval()
                all_t, all_p = [], []
                with torch.no_grad():
                    for imgs, labels, _, _ in val_loader:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                            out = model(imgs.to(device))
                        if isinstance(out, tuple): out = out[0]
                        probs = torch.sigmoid(out.float()).cpu().numpy()
                        probs = np.clip(probs, 0.0, 1.0)
                        all_t.append(labels.numpy())
                        all_p.append(probs)

                all_p_cat = np.concatenate(all_p)
                if not np.isfinite(all_p_cat).all():
                    print(f"  [DEBUG] Validation predictions contained NaN/Inf at epoch {epoch}!")
                    diverged = True; break
                
                val_map = compute_metrics(np.concatenate(all_t), all_p_cat)['mAP']

                if np.isnan(val_map):
                    print(f"  [DEBUG] val_map returned NaN at epoch {epoch}!")
                    val_map = 0.0 # Force it to a number so it doesn't break logic

                # Use direction 0 for Optuna's intermediate pruning
                if direction_idx == 0:
                    if epoch > 2 * cfg.get("warmup_epochs", 0):
                        trial.report(val_map, epoch)
                        if trial.should_prune():
                            raise optuna.exceptions.TrialPruned()
                print(f"val_mAP: {val_map}, best_val: {best_val}, epoch: {epoch}, {time.time()-t0:.1f}s")
                if val_map > best_val:
                    best_val = val_map; patience_cnt = 0
                else:
                    if epoch > cfg.get("warmup_epochs", 0):
                        patience_cnt += 1
                        if patience_cnt >= PATIENCE: break

        finally:
            if hasattr(train_loader, '_iterator') and train_loader._iterator is not None:
                del train_loader._iterator
            if hasattr(val_loader, '_iterator') and val_loader._iterator is not None:
                del val_loader._iterator

            del train_loader, val_loader
            if 'model' in locals(): del model
            if 'iter_sched' in locals(): del iter_sched   # it references the optimizer -> model (leaks GPU memory)
            if 'optimizer' in locals(): del optimizer
            if 'criterion' in locals(): del criterion
            if 'imgs' in locals(): del imgs
            if 'labels' in locals(): del labels
            if 'logits' in locals(): del logits
            if 'div_loss' in locals(): del div_loss
            if 'out' in locals(): del out
            
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        scores.append(0.0 if diverged else best_val)
    
    return float(np.mean(scores))


def _run_loso_trial(trial, cfg, method, protocol, n_epochs=TUNE_EPOCHS):
    """
    Wrapper around the inner LOSO trial that automatically retries the trial 
    if a PyTorch DataLoader worker crashes, deadlocks, or segfaults.
    """
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            return _run_loso_trial_inner(trial, cfg, method, protocol, n_epochs)
            
        except RuntimeError as e:
            error_msg = str(e).lower()
            
            # List of target phrases that indicate a worker died or deadlocked
            crash_indicators = [
                "dataloader worker", 
                "exited unexpectedly", 
                "segmentation fault", 
                "timed out"
            ]
            
            if any(phrase in error_msg for phrase in crash_indicators):
                print(f"\n  [WARN] Worker crash or deadlock detected: {str(e).splitlines()[0]}")
                
                if attempt < max_retries - 1:
                    print(f"         Retrying trial {trial.number} (Attempt {attempt + 2}/{max_retries})...")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    time.sleep(3) # Give the OS time to clean up orphaned IPC queues
                    continue
                else:
                    print(f"  [ERROR] Trial {trial.number} failed {max_retries} times. Aborting.")
                    raise e
            else:
                # If it's a legitimate RuntimeError (like out of memory or a tensor size mismatch), crash normally
                raise e

# ── Fail callback ───────────────────────────────────────────────────────
def failure_checker_callback(study: optuna.study.Study, trial):
    failed_trials = len(study.get_trials(states=[optuna.trial.TrialState.FAIL]))
    if failed_trials >= 10:
        print("Too many failed trials for a meaningfull optimization, exiting optimization with 1")
        sys.exit(1)

# ── Per-group functions ───────────────────────────────────────────────────────

def tune_base(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['base']
    base_cfg = load_base_cfg(config_path)

    def objective(trial):
        cfg = dict(base_cfg)
        cfg['backbone_lr']  = trial.suggest_float('backbone_lr',  1e-6, 5e-4, log=True)
        cfg['head_lr']      = trial.suggest_float('head_lr',      1e-5, 5e-2, log=True)
        cfg['weight_decay'] = trial.suggest_float('weight_decay', 1e-6, 5e-1, log=True)
        print("running a trial")
        return _run_loso_trial(trial, cfg, 'bce', protocol)

    study = _make_study(f'base_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    if study.best_value == 0.0:
        print("  WARNING: all trials diverged — keeping defaults.")
        return {}
    tgt = target_name(protocol, base_cfg)
    print(f"\n  Best base HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'base', study.best_params)
    save_history(protocol, 'base', study)
    return study.best_params


def tune_ld_mixstyle(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_mixstyle']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['alpha']                = trial.suggest_float('alpha',           0.1,  5.0)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['div_loss_weight']      = trial.suggest_float('div_loss_weight', 0.01, 10.0,  log=True)
        cfg['bank_size']            = trial.suggest_categorical('bank_size', [64, 128, 256, 512])
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['llam_temperature']     = trial.suggest_float('llam_temperature', 1.0 , 100.0, log=True)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers', ["1", "2", "3", "4" , 
                                                                                         "1,2", "2,3", "1,3", "3,4",
                                                                                         "1,2,3", "2,3,4", "1,2,3,4"])
        
        return _run_loso_trial(trial, cfg, 'ld_mixstyle', protocol)

    study = _make_study(f'ld_mixstyle_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-MixStyle HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_mixstyle', study.best_params)
    save_history(protocol, 'ld_mixstyle', study)
    return study.best_params


def tune_mixstyle(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['mixstyle']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['alpha']    = trial.suggest_float('alpha',    0.1, 5.0)
        cfg['mix_prob'] = trial.suggest_float('mix_prob', 0.2, 0.8)
        return _run_loso_trial(trial, cfg, 'mixstyle', protocol)

    study = _make_study(f'mixstyle_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best MixStyle HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'mixstyle', study.best_params)
    save_history(protocol, 'mixstyle', study)
    return study.best_params


def tune_csu(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['csu']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['csu_beta'] = trial.suggest_float('csu_beta', 0.1, 1.0)
        cfg['mix_prob'] = trial.suggest_float('mix_prob', 0.2,  0.8)
        return _run_loso_trial(trial, cfg, 'csu', protocol)

    study = _make_study(f'csu_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best CSU HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'csu', study.best_params)
    save_history(protocol, 'csu', study)
    return study.best_params


def tune_efdmix(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['efdmix']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['alpha']    = trial.suggest_float('alpha',    0.1, 5.0)
        cfg['mix_prob'] = trial.suggest_float('mix_prob', 0.2, 0.8)
        return _run_loso_trial(trial, cfg, 'efdmix', protocol)

    study = _make_study(f'efdmix_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best EFDMix HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'efdmix', study.best_params)
    save_history(protocol, 'efdmix', study)
    return study.best_params


def tune_swad(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['swad']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['swad_start'] = trial.suggest_float('swad_start', 0.5, 0.8)
        cfg['swad_end']   = trial.suggest_float('swad_end',   0.8, 0.98)
        if cfg['swad_start'] >= cfg['swad_end']:
            raise optuna.exceptions.TrialPruned()
        return _run_loso_trial(trial, cfg, 'swad', protocol)

    study = _make_study(f'swad_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best SWAD HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'swad', study.best_params)
    save_history(protocol, 'swad', study)
    return study.best_params


# ── Show ──────────────────────────────────────────────────────────────────────

def show_tuned(protocol=None, config_path='configs/base_config.yaml'):
    protocols = [protocol] if protocol is not None else [1, 2, 3]

    groups = list(DEFAULT_TRIALS)

    try:
        cfg = load_base_cfg(config_path)
    except Exception:
        cfg = {}

    for p in protocols:
        srcs = source_domains(p, cfg)
        tgt  = target_name(p, cfg)
        print(f"\n{'='*58}\n"
              f"Protocol {p}  target={tgt}  "
              f"sources={[s.upper() for s in srcs]}\n"
              f"{'='*58}")
        for g in groups:
            path = os.path.join(tuned_dir(p), f'{g}.yaml')
            if os.path.isfile(path):
                d = load_yaml(path)
                print(f"\n  [{g}]")
                for k, v in d.items():
                    print(f"    {k}: {v}")
            else:
                print(f"\n  [{g}]  — not yet tuned")


# ── LD-EFDMix tuning ─────────────────────────────────────────────────────────

def tune_ld_efdmix(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_efdmix']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['div_loss_weight']      = trial.suggest_float('div_loss_weight', 0.01, 10.0,  log=True)
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['alpha']                = trial.suggest_float('alpha',           0.1,  5.0)
        cfg['llam_temperature']     = trial.suggest_float('llam_temperature', 0.001, 100.0, log=True)
        cfg['topk_ratio']           = trial.suggest_float('topk_ratio',     0.01,  1.0)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers',
                                        ["1", "2", "3", "4", "1,2", "2,3", "1,3", "3,4",
                                         "1,2,3", "2,3,4", "1,2,3,4"])
        return _run_loso_trial(trial, cfg, 'ld_efdmix', protocol)

    study = _make_study(f'ld_efdmix_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-EFDMix HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_efdmix', study.best_params)
    save_history(protocol, 'ld_efdmix', study)
    return study.best_params


def tune_ld_csu(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_csu']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['div_loss_weight']      = trial.suggest_float('div_loss_weight', 0.01, 10.0,  log=True)
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['csu_beta']             = trial.suggest_float('csu_beta',       0.1, 1.0)
        cfg['llam_temperature']     = trial.suggest_float('llam_temperature', 1.0, 100.0, log=True)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers',
                                        ["1", "2", "3", "4", "1,2", "2,3", "1,3", "3,4",
                                         "1,2,3", "2,3,4", "1,2,3,4"])
        return _run_loso_trial(trial, cfg, 'ld_csu', protocol)

    study = _make_study(f'ld_csu_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-CSU HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_csu', study.best_params)
    save_history(protocol, 'ld_csu', study)
    return study.best_params


def tune_ld_mixstyle_gc(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_mixstyle_gc']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['alpha']                = trial.suggest_float('alpha',           0.1,  5.0)
        cfg['gc_refresh_interval']  = trial.suggest_int(  'gc_refresh_interval', 1, 15)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers',
                                        ["1", "2", "3", "4", "1,2", "2,3", "1,3", "3,4",
                                         "1,2,3", "2,3,4", "1,2,3,4"])
        return _run_loso_trial(trial, cfg, 'ld_mixstyle_gc', protocol)

    study = _make_study(f'ld_mixstyle_gc_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-MixStyle-GC HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_mixstyle_gc', study.best_params)
    save_history(protocol, 'ld_mixstyle_gc', study)
    return study.best_params


def tune_ld_efdmix_gc(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_efdmix_gc']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['alpha']                = trial.suggest_float('alpha',           0.1,  5.0)
        cfg['topk_ratio']           = trial.suggest_float('topk_ratio',     0.01,  1.0)
        cfg['gc_refresh_interval']  = trial.suggest_int(  'gc_refresh_interval', 1, 15)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers',
                                        ["1", "2", "3", "4", "1,2", "2,3", "1,3", "3,4",
                                         "1,2,3", "2,3,4", "1,2,3,4"])
        return _run_loso_trial(trial, cfg, 'ld_efdmix_gc', protocol)

    study = _make_study(f'ld_efdmix_gc_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-EFDMix-GC HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_efdmix_gc', study.best_params)
    save_history(protocol, 'ld_efdmix_gc', study)
    return study.best_params


def tune_ld_csu_gc(args, config_path, protocol):
    n        = args.n_trials or DEFAULT_TRIALS['ld_csu_gc']
    cfg_base = load_tuned_base_cfg(config_path, protocol)

    def objective(trial):
        cfg = dict(cfg_base)
        cfg['warmup_epochs']        = trial.suggest_int(  'warmup_epochs',   0,    10)
        cfg['mix_prob']             = trial.suggest_float('mix_prob',        0.2,  0.8)
        cfg['csu_beta']             = trial.suggest_float('csu_beta',       0.1, 1.0)
        cfg['gc_refresh_interval']  = trial.suggest_int(  'gc_refresh_interval', 1, 15)
        cfg['resnet_insert_layers'] = trial.suggest_categorical('resnet_insert_layers',
                                        ["1", "2", "3", "4", "1,2", "2,3", "1,3", "3,4",
                                         "1,2,3", "2,3,4", "1,2,3,4"])
        return _run_loso_trial(trial, cfg, 'ld_csu_gc', protocol)

    study = _make_study(f'ld_csu_gc_p{protocol}')
    study.optimize(objective, n_trials=n, show_progress_bar=True, gc_after_trial=True, callbacks=[failure_checker_callback],
                   catch=(ValueError, RuntimeError))
    tgt = target_name(protocol, cfg_base)
    print(f"\n  Best LD-CSU-GC HPs P{protocol} (target={tgt}, "
          f"LOSO mAP={study.best_value:.4f}): {study.best_params}")
    save_tuned(protocol, 'ld_csu_gc', study.best_params)
    save_history(protocol, 'ld_csu_gc', study)
    return study.best_params


# ── Dispatch ──────────────────────────────────────────────────────────────────

DISPATCH = {
    'base':                 tune_base,
    'ld_mixstyle':          tune_ld_mixstyle,
    'ld_efdmix':            tune_ld_efdmix,
    'ld_csu':               tune_ld_csu,
    'ld_mixstyle_gc':       tune_ld_mixstyle_gc,
    'ld_efdmix_gc':         tune_ld_efdmix_gc,
    'ld_csu_gc':            tune_ld_csu_gc,
    'mixstyle':             tune_mixstyle,
    'csu':                  tune_csu,
    'efdmix':               tune_efdmix,
    'swad':                 tune_swad,
}


def _tune_all_groups(args, config_path, protocol):
    n   = len(DISPATCH)
    cfg = load_base_cfg(config_path)

    srcs         = source_domains(protocol, cfg)
    tgt          = target_name(protocol, cfg)
    n_directions = len(srcs)

    print(f"\n{'='*60}")
    print(f"Protocol {protocol}  target={tgt}  "
          f"LOSO sources={[s.upper() for s in srcs]}  "
          f"({n_directions} LOSO directions per trial)")
    print(f"{'='*60}")

    print(f"\n[1/{n}] Tuning base HPs (proxy: BCE) ...")
    tune_base(args, config_path, protocol)
    for i, (g, fn) in enumerate(list(DISPATCH.items())[1:], 2):
        print(f"\n[{i}/{n}] Tuning {g} ...")
        fn(args, config_path, protocol)
    show_tuned(protocol, config_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--protocol',     type=int, choices=[1, 2, 3],
                   help="Protocol to tune (required unless --all).")
    p.add_argument('--group',        type=str, choices=list(DEFAULT_TRIALS))
    p.add_argument('--all_groups', action='store_true',
                   help="Tune all groups for --protocol.")
    p.add_argument('--all',        action='store_true',
                   help="Tune all groups for first 3 protocols sequentially.")
    p.add_argument('--n_trials',   type=int, default=None)
    p.add_argument('--show',       action='store_true')
    p.add_argument('--config',     default='configs/base_config.yaml')
    return p.parse_args()


def main():
    args = parse_args()

    if args.show:
        show_tuned(args.protocol, args.config)
        return

    # --all: protocols 1-3
    if args.all:
        for p in [1, 2, 3]:
            _tune_all_groups(args, args.config, p)
        print("\n" + "="*60 + "\nAll HPO complete.")
        show_tuned(config_path=args.config)
        return

    if args.protocol is None and args.group is None:
        print("ERROR: --protocol {1,2,3} is required unless using --all.")
        print("  python tune.py --all")
        print("  python tune.py --protocol 1 --all_groups")
        print("  python tune.py --protocol 1 --group base")
        sys.exit(1)
    if args.all_groups:
        _tune_all_groups(args, args.config, args.protocol); return

    if args.group:
        if not (args.protocol is None):
            DISPATCH[args.group](args, args.config, args.protocol); return
        else:
            for p in [1, 2, 3]:
                print("\n" + "="*60 + f"\nStarting HPO for {args.group} proto {p}.")
                DISPATCH[args.group](args, args.config, p)
                print("\n" + "="*60 + f"\nFinished HPO for {args.group} proto {p}.")
            print("\n" + "="*60 + f"\nAll HPO complete for {args.group}.")
        return
        
    print("Specify --all, --all_groups, --group <n>, or --show.")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
