#!/usr/bin/env python3
"""
prepare_data.py — Validate datasets and print label statistics.

Usage:
    python prepare_data.py --config configs/base_config.yaml
    python prepare_data.py --stats
"""
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from src.datasets import (build_dataset, SHARED_LABELS, NUM_LABELS)
from src.utils import load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/base_config.yaml')
    p.add_argument('--stats',  action='store_true')
    return p.parse_args()


def check_images(image_dir, filenames):
    missing = []
    for fn in filenames[:10]:  # spot check first 10
        path = os.path.join(image_dir, fn)
        if not os.path.isfile(path):
            missing.append(fn)
    return missing


def print_label_stats(ds, name):
    labels = ds.labels
    N = len(labels)
    print(f"\n  {name}  ({N} samples, split subset):")
    print(f"  {'Label':15s}  {'#Positive':>10}  {'%Positive':>10}  {'Avg/image':>10}")
    print(f"  {'-'*50}")
    for i, lbl in enumerate(SHARED_LABELS):
        pos = labels[:, i].sum()
        print(f"  {lbl:15s}  {int(pos):>10}  {100*pos/N:>9.1f}%  {pos/N:>10.3f}")
    avg_labels_per_img = labels.sum(axis=1).mean()
    print(f"\n  Avg labels per image: {avg_labels_per_img:.2f}")


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    domains = ['ucm', 'aid', 'dfc15']
    print("\n" + "="*65)
    print("DATASET VALIDATION & STATISTICS")
    print("="*65)

    ok = True
    for dom in domains:
        img_dir = cfg.get(f'{dom}_image_dir', '')
        csv     = cfg.get(f'{dom}_csv', '')
        print(f"\n[{dom.upper()}]")
        print(f"  Image dir : {img_dir}")
        print(f"  CSV       : {csv}")

        if not os.path.isdir(img_dir):
            print(f"  !! Image directory NOT found.")
            ok = False
        else:
            n_imgs = len([f for f in os.listdir(img_dir)
                          if f.lower().endswith(('.jpg','.jpeg','.png','.tif','.tiff'))])
            print(f"  Images    : {n_imgs} found")

        if not os.path.isfile(csv):
            print(f"  !! CSV file NOT found.")
            ok = False
        else:
            df = pd.read_csv(csv)
            print(f"  CSV rows  : {len(df)}")
            print(f"  CSV cols  : {list(df.columns)}")

        if args.stats and os.path.isdir(img_dir) and os.path.isfile(csv):
            ds = build_dataset(dom, img_dir, csv, 'train', seed=42)
            print_label_stats(ds, dom.upper())

    # Co-occurrence statistics across all domains
    if args.stats:
        print(f"\n{'='*65}")
        print("CO-OCCURRENCE STATISTICS (per domain)")
        for dom in domains:
            img_dir = cfg.get(f'{dom}_image_dir', '')
            csv     = cfg.get(f'{dom}_csv', '')
            if not (os.path.isdir(img_dir) and os.path.isfile(csv)):
                continue
            ds = build_dataset(dom, img_dir, csv, 'train', seed=42)
            labels = ds.labels
            N = len(labels)
            print(f"\n  {dom.upper()} co-occurrence matrix (conditional P(j|i)):")
            co = labels.T @ labels
            diag = co.diagonal()
            with np.errstate(divide='ignore', invalid='ignore'):
                cond = np.where(diag[:, None] > 0, co / diag[:, None], 0)
            header = f"  {'':12s} " + "  ".join(f"{l[:4]:>6}" for l in SHARED_LABELS)
            print(header)
            for i, li in enumerate(SHARED_LABELS):
                row = f"  {li:12s} " + "  ".join(f"{cond[i,j]:>6.2f}" for j in range(NUM_LABELS))
                print(row)

    if ok:
        print(f"\n{'='*65}")
        print("All dataset paths validated successfully. Ready to train.")
    else:
        print(f"\n{'='*65}")
        print("Some paths are missing. Please check your config.")
        sys.exit(1)


if __name__ == '__main__':
    main()
