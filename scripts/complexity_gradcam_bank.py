"""
complexity_gradcam_bank.py — Training-time cost of maintaining the Grad-CAM bank (GC variants).

Profiles LD-EFDMix-GC with the per-split configs of the paper runs (Table III).

Part "flops" (CPU only, exact, hardware independent; torch flop formulas, forward + backward):
  per image: inference forward, one LD-EFDMix-GC training step (per-label mode), one Grad-CAM refresh
  step as implemented (maps on the stage-2 output, one input-gradient pass through stages 3-4 per label
  present in the batch) and the final-stage alternative of Eq. (6); sampler statistics (images per
  epoch = images per refresh, labels per batch) and the size of the bank in host memory.
Part "gpu" (real data pipeline): wall-clock of a global-mode epoch, a per-label epoch, a refresh sweep
  and a validation pass; compute-only per-batch times on preloaded batches; bank lookup latency; peak
  GPU memory.  Run it on an otherwise idle GPU.

Usage (repo root):
    python scripts/complexity_gradcam_bank.py --part flops
    python scripts/complexity_gradcam_bank.py --part gpu
Outputs: outputs/complexity/gradcam_bank_{flops,gpu}.json
"""
import argparse, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
import torch.nn.functional as F                                       # noqa: E402
import yaml                                                           # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode            # noqa: E402
from torch.utils.flop_counter import flop_registry                    # noqa: E402

from src.datasets import build_protocol, MultiDomainDataset           # noqa: E402
from src.datasets.multi_domain import LabelMatchedDomainBalancedSampler  # noqa: E402
from src.models import build_model                                    # noqa: E402
from src.models.gradcam_ld import (GradCAMBank, _compute_gradcam_batch,  # noqa: E402
                                   _lookup_attention)

METHOD = 'ld_efdmix_gc'
RUNS = {1: 'results/ld_efdmix_gc_proto1_seed0',               # saved configs of the Table IV-VI runs, if present
        2: 'results/ld_efdmix_gc_proto2_seed0_man_tuned',
        3: 'results/ld_efdmix_gc_proto3_seed0_man_tuned'}
OUT_DIR = os.path.join(ROOT, 'outputs', 'complexity')
IMG = 224


def load_cfg(p):
    """Saved config of the main-table run if it exists, else the same config resolved from configs/ as train.py does."""
    path = os.path.join(RUNS[p], 'config.yaml')
    if os.path.isfile(path):
        with open(path) as f:
            return yaml.safe_load(f)
    from src.utils.config_utils import load_config
    return load_config('configs/base_config.yaml', None, f'configs/tuned/proto{p}', METHOD, {'debug': False})


class _FlopCount(TorchDispatchMode):
    """FlopCounterMode's formulas without its module tracker (whose hooks break autograd.grad on a leaf)."""
    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if func._overloadpacket in flop_registry:
            self.total += flop_registry[func._overloadpacket](*args, **kwargs, out_val=out)
        return out


def flops(fn):
    with _FlopCount() as fc:
        fn()
    return fc.total


def fill_bank(model, keys, L, hw):
    """Bank with one valid uniform map per key (stands in for a refreshed bank)."""
    bank = GradCAMBank()
    for k in keys:
        bank.update(k, np.full((L, hw, hw), 1.0 / (hw * hw), np.float32), np.ones(L, bool))
    bank.finalize()
    model.gradcam_bank, model._gc_ready = bank, True


def gradcam_final_stage(model, imgs, L):
    """Eq. (6) as written: Grad-CAM on the final-stage (7x7) map; per-label gradients stop at the head."""
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(imgs))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    with torch.enable_grad():
        f = x.detach().requires_grad_(True)
        logits = model.head(torch.flatten(model.avgpool(f), 1))
        for l in range(L):
            g = torch.autograd.grad(logits[:, l].sum(), f, retain_graph=True)[0]
            F.relu((g.mean(dim=(2, 3), keepdim=True) * f).sum(dim=1))


def sampler_stats(p, cfg, seed=0):
    """One epoch of the training sampler: images per epoch (= per refresh) and labels per batch."""
    src_train, _ = build_protocol(p, cfg, 'train', IMG, seed)
    src_val, _ = build_protocol(p, cfg, 'val', IMG, seed)
    multi = MultiDomainDataset(src_train)
    labels = np.concatenate([np.asarray(d.labels) for d in src_train]) > 0.5
    sampler = LabelMatchedDomainBalancedSampler(src_train, cfg['batch_size'])
    n_lab = [int(labels[b].any(axis=0).sum()) for b in sampler]
    return dict(src_train_sizes=[len(d) for d in src_train], src_val_images=len(MultiDomainDataset(src_val)),
                batches_per_epoch=len(sampler), images_per_epoch=len(sampler) * cfg['batch_size'],
                images_never_sampled=len(multi) - len(sampler) * cfg['batch_size'],
                labels_per_batch_mean=float(np.mean(n_lab)), labels_per_batch_min=int(np.min(n_lab)))


def flop_part(protocols):
    torch.manual_seed(0)
    out = {}
    for p in protocols:
        cfg = load_cfg(p)
        L, B = cfg['num_labels'], 2
        model = build_model(METHOD, cfg)
        x = torch.randn(B, 3, IMG, IMG)
        y = torch.ones(B, L)
        dom, idx = torch.tensor([0, 1]), torch.arange(B)

        model.eval()

        def infer():
            with torch.no_grad():
                model(x)
        f_inf = flops(infer) / B
        f_ref_all = flops(lambda: _compute_gradcam_batch(model, model.head, x, y, 'cpu',
                                                         model._gc_target_layer)) / B
        f_ref_final_all = flops(lambda: gradcam_final_stage(model, x, L)) / B

        with torch.no_grad():                                          # stage-2 map size actually cached
            hw = model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x[:1])))))).shape[-1]
        fill_bank(model, [(int(d), int(i)) for d, i in zip(dom, idx)], L, hw)
        model.train()
        model.mix_prob = 1.0
        model.update_schedule(cfg['warmup_epochs'])

        def train_step():
            out_ = model(x, y, dom, idx)
            out_ = out_[0] if isinstance(out_, tuple) else out_
            F.binary_cross_entropy_with_logits(out_, y).backward()
        f_train = flops(train_step) / B

        s = sampler_stats(p, cfg)
        f_lab = (f_ref_all - f_inf) / L                                # one input-gradient pass, stages 3-4
        f_ref = f_inf + s['labels_per_batch_mean'] * f_lab             # expected refresh step per image
        n = s['images_per_epoch']
        bank_bytes = n * L * hw * hw * 2 + n * L                       # fp16 maps + bool valid masks (upper bound)
        out[p] = dict(
            config=dict(K=cfg['resnet_insert_layers'], W=cfg['warmup_epochs'], R=cfg['gc_refresh_interval'],
                        p=cfg['mix_prob'], rho=cfg['topk_ratio']),
            gflops_per_image=dict(inference=f_inf / 1e9, train_step=f_train / 1e9,
                                  refresh_per_label_grad=f_lab / 1e9, refresh_expected=f_ref / 1e9,
                                  refresh_all_labels=f_ref_all / 1e9,
                                  refresh_final_stage_all_labels=f_ref_final_all / 1e9),
            refresh_over_train_epoch=f_ref / f_train,
            refresh_final_stage_over_train_epoch=f_ref_final_all / f_train,
            sampler=s,
            tflops=dict(train_epoch=n * f_train / 1e12, refresh=n * f_ref / 1e12,
                        val_pass=s['src_val_images'] * f_inf / 1e12),
            bank=dict(map_hw=hw, entries_max=n, bytes_per_entry=L * hw * hw * 2, mb=bank_bytes / 2**20,
                      mb_if_final_stage_7x7=(n * L * 49 * 2 + n * L) / 2**20))
        r = out[p]
        print(f"[P{p}] GFLOPs/img: infer {f_inf/1e9:.2f} | train {f_train/1e9:.2f} | refresh {f_ref/1e9:.2f} "
              f"(fwd + {s['labels_per_batch_mean']:.2f} x {f_lab/1e9:.2f}) | final-stage {f_ref_final_all/1e9:.2f}"
              f" | refresh/train-epoch {r['refresh_over_train_epoch']:.2f} | imgs/epoch {n}"
              f" | bank {r['bank']['mb']:.1f} MB ({hw}x{hw})")
    return out


# ── GPU part ──────────────────────────────────────────────────────────────────

def timed(fn, dev):
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize(dev)
    return time.perf_counter() - t, torch.cuda.max_memory_allocated(dev) / 2**30


def summarise(runs):
    ts, ms = zip(*runs)
    return dict(sec_median=statistics.median(ts), sec_all=[round(t, 4) for t in ts], peak_gb=max(ms))


def other_gpu_procs():
    """PIDs of other compute processes on the GPU (timings are only clean if this stays empty)."""
    q = os.popen('nvidia-smi --query-compute-apps=pid --format=csv,noheader').read().split()
    return sorted(int(x) for x in q if x.isdigit() and int(x) != os.getpid())


def gpu_part(protocols, reps, n_pre, smoke=False):
    from train import build_dataloaders, train_epoch, evaluate            # noqa: E402
    from src.losses import build_loss                                     # noqa: E402
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = False
    out = {'gpu': torch.cuda.get_device_name(dev), 'torch': torch.__version__}
    for p in protocols:
        torch.manual_seed(0)
        cfg = load_cfg(p)
        L = cfg['num_labels']
        tl, vl, _, _ = build_dataloaders(p, cfg, 0, METHOD, False)
        if smoke:
            tl.batch_sampler.n_batches = 3
        model = build_model(METHOD, cfg).to(dev)
        crit = build_loss(cfg.get('loss', 'bce'), cfg).to(dev)
        bb = [q for n, q in model.named_parameters()
              if any(k in n for k in ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4'])]
        hd = [q for n, q in model.named_parameters()
              if not any(k in n for k in ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4'])]
        opt = torch.optim.AdamW([{'params': bb, 'lr': cfg['backbone_lr']}, {'params': hd, 'lr': cfg['head_lr']}],
                                weight_decay=cfg['weight_decay'])
        epoch = lambda: train_epoch(model, tl, opt, crit, dev, cfg, METHOD)  # noqa: E731
        r = {'other_gpu_procs_start': other_gpu_procs()}

        model.update_schedule(0)                                       # warm-up phase = global EFDMix
        r['train_epoch_global'] = summarise([timed(epoch, dev) for _ in range(reps + 1)][1:])
        r['val_pass'] = summarise([timed(lambda: evaluate(model, vl, dev), dev) for _ in range(reps)])

        model.update_schedule(cfg['warmup_epochs'])
        r['refresh_sweep'] = summarise([timed(lambda: model.refresh_gradcam(tl, dev), dev) for _ in range(reps)])
        bank = model.gradcam_bank
        r['bank'] = dict(entries=len(bank), valid_pairs=int(sum(v.sum() for v in bank._valid.values())),
                         mb=sum(m.nbytes + bank._valid[k].nbytes for k, m in bank._maps.items()) / 2**20,
                         map_hw=list(bank.spatial_hw))
        r['train_epoch_per_label'] = summarise([timed(epoch, dev) for _ in range(reps)])

        # compute only: preloaded batches, no data loading
        pre = []
        for b in tl:
            pre.append([t.to(dev) for t in b])
            if len(pre) == n_pre:
                break

        def steps():
            model.train()
            for imgs, lab, dom, idx in pre:
                opt.zero_grad()
                out_ = model(imgs, lab, dom, idx)
                out_ = out_[0] if isinstance(out_, tuple) else out_
                crit(out_, lab).backward()
                opt.step()

        def refresh_steps():
            model.eval()
            for imgs, lab, _, _ in pre:
                _compute_gradcam_batch(model, model.head, imgs, lab, dev, model._gc_target_layer)
            model.train()

        def lookups():
            for imgs, lab, dom, idx in pre:
                for _ in range(2):                                     # source + partner per firing
                    _lookup_attention(bank, dom, idx, lab, hw_ins, hw_ins, dev, L)

        hw_ins = 56 if '1' in cfg['resnet_insert_layers'] else 28        # insertion resolution at 224 px
        timed(steps, dev)                                            # warm-up
        model.mix_prob, mp = 1.0, model.mix_prob
        r['batch_ms_train_per_label_fired'] = summarise([timed(steps, dev) for _ in range(reps)])
        model.update_schedule(0)
        r['batch_ms_train_global_fired'] = summarise([timed(steps, dev) for _ in range(reps)])
        model.mix_prob = 0.0
        r['batch_ms_train_no_aug'] = summarise([timed(steps, dev) for _ in range(reps)])
        model.mix_prob = mp
        model.update_schedule(cfg['warmup_epochs'])
        r['batch_ms_refresh'] = summarise([timed(refresh_steps, dev) for _ in range(reps)])
        r['batch_ms_lookup_src_and_partner'] = summarise([timed(lookups, dev) for _ in range(reps)])
        for k in [k for k in r if k.startswith('batch_ms_')]:          # per batch, in ms
            r[k]['sec_median'] = r[k]['sec_median'] / n_pre * 1e3
            r[k]['sec_all'] = [round(t / n_pre * 1e3, 2) for t in r[k]['sec_all']]
        r['batches_per_epoch'] = len(tl)
        r['other_gpu_procs_end'] = other_gpu_procs()
        out[p] = r
        print(f"[P{p}] epoch global {r['train_epoch_global']['sec_median']:.1f}s | per-label "
              f"{r['train_epoch_per_label']['sec_median']:.1f}s | refresh {r['refresh_sweep']['sec_median']:.1f}s"
              f" | val {r['val_pass']['sec_median']:.1f}s | bank {r['bank']['entries']} entries "
              f"{r['bank']['mb']:.1f} MB | peak GB train {r['train_epoch_per_label']['peak_gb']:.2f} "
              f"refresh {r['refresh_sweep']['peak_gb']:.2f}")
        del model, opt, tl, vl, pre
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['flops', 'gpu'], required=True)
    ap.add_argument('--protocols', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n_preload', type=int, default=20)
    ap.add_argument('--smoke', action='store_true', help='3-batch epochs, to test the GPU path')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    res = flop_part(args.protocols) if args.part == 'flops' else gpu_part(args.protocols, args.reps, args.n_preload, args.smoke)
    path = os.path.join(OUT_DIR, f"gradcam_bank_{args.part}{'_smoke' if args.smoke else ''}.json")
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    print('wrote', path)


if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()
