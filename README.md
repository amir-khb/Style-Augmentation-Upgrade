# Domain Generalized Multi-Label Remote Sensing Scene Classification

Code for the IEEE Transactions on Geoscience and Remote Sensing paper *Domain Generalized Multi-Label Remote Sensing Scene Classification*.

The paper studies multi-label scene classification under domain shift: a ResNet-50 is trained on two of three aerial datasets (UCM, AID, DFC15) and tested on the third, unseen one.
It proposes **label-decoupled (LD) style augmentation**. Feature-style augmentations such as MixStyle, EFDMix and CSU normally act on the statistics of the whole feature map. The LD versions split the feature map into per-label regions with a spatial attention map, augment the style of each present label separately, pair each image with a partner from another domain that shares at least one label, and recompose the feature map.
Two attention sources are provided:

* **LLAM**: a small learned label-localization attention module (LD-MixStyle, LD-EFDMix, LD-CSU);
* **Grad-CAM (GC)**: class-activation maps of the classifier itself, cached in a bank that is refreshed periodically (LD-MixStyle-GC, **LD-EFDMix-GC**, LD-CSU-GC).

The augmentation runs only during training; at inference the network is a plain ResNet-50.

## Repository layout

```
train.py            train + evaluate one (method, split, seed)
tune.py             leave-one-source-out hyper-parameter search (Optuna)
prepare_data.py     dataset check and label statistics
src/
  datasets/         UCM / AID / DFC15 loaders, splits, domain-balanced label-matched sampler
  models/           LD modules (ld_mixstyle.py, ld_efdmix.py, ld_csu.py), LLAM (llam.py),
                    Grad-CAM bank models (gradcam_ld.py), baselines and the model registry (models.py)
  losses/  training/  utils/
configs/
  base_config.yaml  shared defaults and data paths
  baselines/        MixStyle / EFDMix / CSU / SWAD defaults
  tuned/proto{1,2,3}/   tuned hyper-parameters per split (loaded automatically by train.py)
  ablations/  sensitivity/  insertion_stage/  attn_perturb/   configs of the additional experiments
scripts/            result tables, complexity, figures that need a checkpoint, additional studies
paper/scripts/      figure and LaTeX-table generators for the manuscript
data/annotations/   multi-label annotation CSVs of the three datasets
data/label_maps/    mapping of each dataset's labels to the six shared labels
```

## Installation

Python 3.10 and a CUDA GPU are assumed (the code also runs on CPU, slowly).

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every command from the repository root: configs and data paths are resolved relative to it.

## Data

The annotation CSVs are in `data/annotations/`. Download the images of the three datasets and put them in flat folders (one file per image, named as in the first column of the CSV):

| Folder        | Images                       | Source of the multi-label annotations |
|---------------|------------------------------|---------------------------------------|
| `data/ucm/`   | 2,100 `<name>.tif` (≈256×256) | UC Merced Land Use images with the multi-label annotations of Chaudhuri et al., *IEEE TGRS* 2018 |
| `data/aid/`   | 3,000 `<name>.jpg` (600×600) | AID multi-label dataset, Hua et al., *IEEE TGRS* 2020 — https://github.com/Hua-YS/AID-Multilabel-Dataset |
| `data/dfc15/` | 3,342 `<name>.png` (600×600) | DFC15 multi-label dataset, Hua et al., *ISPRS J. Photogramm. Remote Sens.* 2019 — https://github.com/Hua-YS/DFC15-Multilabel-Dataset |

Other locations can be set with `*_image_dir` in `configs/base_config.yaml`. Check the setup with:

```bash
python prepare_data.py --stats
```

The three label sets are harmonised to six shared labels: **building, car, tree, water, pavement, ship** (DFC15 *impervious* → pavement, *boat* → ship; see `src/datasets/domain_datasets.py`).

**Splits.** `--protocol 1 / 2 / 3` = Split 1 / 2 / 3, with UCM / AID / DFC15 as the unseen target domain and the other two as sources.
Each dataset is divided 80/10/10 (train/val/test) with the run's seed. Training, model selection and the per-label decision thresholds use only the source train and val parts. The reported numbers are on the test part of the target domain.

## Training and evaluation

```bash
python train.py --protocol 1 --method ld_efdmix_gc --seed 0
```

This writes `results/<method>_proto<P>_seed<S>/` with the resolved `config.yaml`, `test_metrics.json` (target mAP, CF1, OF1, per-label AP, training curves) and `checkpoints/best_model.pth`.
Hyper-parameters are merged in this order: `configs/base_config.yaml`, the method's default config, `configs/tuned/proto<P>/base.yaml` and `<method>.yaml`, then any `--extra_config` files. The tuned files are the values used for the paper (Table III for LD-EFDMix-GC).

| Paper name               | `--method`        |
|--------------------------|-------------------|
| ERM (BCE)                | `bce`             |
| MixStyle / EFDMix / CSU  | `mixstyle` / `efdmix` / `csu` |
| SWAD                     | `swad`            |
| LD-MixStyle / LD-EFDMix / LD-CSU (LLAM) | `ld_mixstyle` / `ld_efdmix` / `ld_csu` |
| LD-MixStyle-GC / LD-EFDMix-GC / LD-CSU-GC | `ld_mixstyle_gc` / `ld_efdmix_gc` / `ld_csu_gc` |
| Oracle (within-domain)   | `oracle`          |

### Reproducing the tables

Main results (Tables IV–VI per split, Table VII averages): every method, splits 1–3, seeds 0–4.

```bash
for p in 1 2 3; do for s in 0 1 2 3 4; do for m in bce mixstyle efdmix csu swad ld_mixstyle ld_efdmix ld_csu \
    ld_mixstyle_gc ld_efdmix_gc ld_csu_gc oracle; do
  python train.py --protocol $p --method $m --seed $s
done; done; done

python paper/scripts/gen_tables.py results         # LaTeX table bodies (Tables IV–VIII), mean ± population std over seeds
python scripts/analyse_results.py                  # the same numbers as console tables, with deltas to ERM
```

Ablations (Table VIII, Split 1, seeds 0–4): `--method ld_efdmix_gc_a5_uniform` (w/o attention), `_a7_no_refresh`, `_a8_no_topk`, `_a3_shared_lambda`, `_a2_no_matched`, `_a4_no_warmup` (all prefixed `ld_efdmix_gc`), and `a6_no_bank` (LD-MixStyle without the style bank).

Sensitivity (Fig. 5, Split 1, seed 42): one run per file in `configs/sensitivity/`, e.g.

```bash
python train.py --protocol 1 --method ld_efdmix_gc --seed 42 \
    --run_name_suffix ld_efdmix_gc_topk_sensitivity1 --extra_config configs/sensitivity/ld_efdmix_gc_topk_sensitivity1.yaml
```

(the `ld_efdmix_llamtemp_*` files go with `--method ld_efdmix`, the `ld_mixstyle_bank_*` files with `--method ld_mixstyle`).

Complexity (Table IX): `python scripts/complexity_analysis.py` (parameters, MACs, throughput).

On one GPU a run takes roughly 15–20 minutes and less than 5 GB of GPU memory (batch 32, 224×224 inputs, early stopping on source-validation mAP).
The in-batch partner choice of the LD modules is not seeded, so repeated runs with the same seed can differ slightly.

### Hyper-parameter search

```bash
python tune.py --protocol 1 --group base           # learning rates / weight decay (ERM proxy)
python tune.py --protocol 1 --group ld_efdmix_gc   # method-specific search, after base
python tune.py --show
```

The objective is the leave-one-source-out score: train on one source domain (plus a strongly augmented copy of it as a pseudo-domain) and evaluate on the other source domain, so the target domain is never used. `tune.py` overwrites `configs/tuned/proto<P>/<group>.yaml`.

## Additional experiments

| Experiment | Run | Analyse |
|---|---|---|
| Insertion stage: LD-EFDMix-GC with the LD module after a single ResNet stage | `scripts/run_insertion_stage.py --protocol {1,2,3}` | `scripts/analyse_insertion_stage.py --protocol {1,2,3}` |
| Attention quality: LD-EFDMix-GC with degraded Grad-CAM maps (noise, permutation, shift, blur, …) | `scripts/run_attn_perturb.py` | `scripts/analyse_attn_perturb.py` |
| Training cost of the Grad-CAM bank (FLOPs, GPU time, memory) | `scripts/complexity_gradcam_bank.py --part {flops,gpu}` | `paper/scripts/make_table_gc_cost.py` |
| Qualitative Grad-CAM attention maps | `scripts/attention_figure_maps.py` (needs a checkpoint) | `scripts/make_attention_figure.py`, `scripts/attention_figure_stats.py` |

Each script describes its inputs and outputs in its header.

## Figures

`paper/scripts/` regenerates the manuscript figures into `paper/figures/`: `make_fig_pipeline.py`, `make_fig_operators.py`, `make_fig_domain_samples.py`, `figure_domain_shift.py` (needs the images), `make_fig_sensitivity.py` / `make_fig_sensitivity_subs.py`.
The t-SNE figure of style statistics needs a trained checkpoint:

```bash
python scripts/make_paper_manifold.py --ckpt results/ld_efdmix_gc_proto1_seed0/checkpoints/best_model.pth \
    --method ld_efdmix_gc --protocol 1
```

## Citation

```bibtex
@article{khoshbakht2026domain,
  title   = {Domain Generalized Multi-Label Remote Sensing Scene Classification},
  author  = {Khoshbakht, Amirreza and Almouradi, Alaa and Aptoula, Erchan},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```

Please also cite the datasets (above) and, for the baselines, MixStyle (Zhou et al., ICLR 2021), EFDMix (Zhang et al., CVPR 2022), CSU (Zhang et al., WACV 2024) and SWAD (Cha et al., NeurIPS 2021).
